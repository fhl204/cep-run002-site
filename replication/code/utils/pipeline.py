"""Orchestration helpers called by run_experiment.ipynb (kept here so notebook cells stay short and readable)."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import reporting as R
from .common import hash_obj, now_iso, read_json, read_jsonl, sha256_file, sha256_text, write_json
from .extraction import (EXTRACTION_VERSION, RETRIEVAL_MAP, RETRIEVAL_MAP_VERSION, build_template_set, extract_cached,
                         mark_template)
from .model_runner import PER_PRIORITY, build_packets, plan_units
from .prompts import (METHODS, PROMPT_VERSION, RC_PROMPT_VERSION, SCORE_BANDS, build_messages, frozen_prompt_spec,
                      output_schema, rubric_block_detailed, rubric_block_original, schema_json)
from .rubric import ELEMENTS, SCOPE_MAP_VERSION, scope_map
from .validation import VALIDATION_VERSION

OUTPUT_DIRS = ["manifests", "extracted_content", "prompts", "checkpoints", "raw_responses", "evaluation_results",
               "reassessment_logs", "validation", "statistics", "visualizations", "reports/wave_01_4_models",
               "reports/wave_02_7_models", "reports/wave_03_10_models", "reports/latest", "execution_logs", "pilot"]
WAVE_DIRS = {1: "wave_01_4_models", 2: "wave_02_7_models", 3: "wave_03_10_models"}


def make_dirs(root: Path) -> dict:
    out = root / "outputs"
    for d in OUTPUT_DIRS:
        (out / d).mkdir(parents=True, exist_ok=True)
    for d in ("config", "samples", "tests"):
        (root / d).mkdir(exist_ok=True)
    return {"root": root, "out": out, "config": root / "config", "samples": root / "samples", "reports": out / "reports",
            **{d.split("/")[-1]: out / d for d in OUTPUT_DIRS}}


# ------------------------------------------------------------------------------------------ environment
def environment_report(packages: list[str], ollama_url: str) -> dict:
    import psutil
    import requests

    vers = {}
    for p in packages:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    try:
        ov = requests.get(ollama_url + "/api/version", timeout=5).json().get("version")
    except Exception:
        ov = None
    chip = None
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    du = shutil.disk_usage(Path.home())
    return {"checked_at": now_iso(), "python": sys.version.split()[0], "executable": sys.executable,
            "platform": platform.platform(), "machine": platform.machine(), "chip": chip,
            "cpu_count": psutil.cpu_count(), "memory_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "disk_free_gb": round(du.free / 1e9, 1), "packages": vers,
            "missing_packages": [p for p, v in vers.items() if v is None],
            "ollama_cli": shutil.which("ollama"), "ollama_server_version": ov}


# ------------------------------------------------------------------------------------------ corpus + sampling
def corpus_signature(raw_dir: Path) -> str:
    files = sorted((p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in raw_dir.iterdir()
                   if p.suffix.lower() == ".pdf" and not p.name.startswith("."))
    return hash_obj(files, 16)


def load_or_inventory(raw_dir: Path, cache_csv: Path, inventory_fn, log) -> pd.DataFrame:
    sig = corpus_signature(raw_dir)
    meta = cache_csv.with_suffix(".meta.json")
    if cache_csv.exists() and (read_json(meta, {}) or {}).get("signature") == sig:
        log(f"corpus inventory reused (file list, sizes and mtimes unchanged; signature {sig})")
        return pd.read_csv(cache_csv, dtype={"dbn": str, "file_code": str})
    t0 = time.time()
    inv = inventory_fn(raw_dir)
    inv.to_csv(cache_csv, index=False)
    write_json(meta, {"signature": sig, "raw_dir": str(raw_dir), "created_at": now_iso(), "n_files": len(inv),
                      "seconds": round(time.time() - t0, 1)})
    log(f"corpus inventory built: {len(inv)} PDFs in {time.time() - t0:.0f}s (read-only)")
    return inv


# ------------------------------------------------------------------------------------------ extraction
def extract_sample(manifest: pd.DataFrame, extracted_dir: Path, workers: int = 6) -> tuple[dict, dict, pd.DataFrame]:
    from concurrent.futures import ProcessPoolExecutor

    rows = manifest.sort_values("selection_order").to_dict("records")
    # separate processes: PyMuPDF is not thread-safe; each worker extracts whole documents into the shared cache
    with ProcessPoolExecutor(workers) as ex:
        docs = list(ex.map(extract_cached, [r["original_path"] for r in rows], [extracted_dir] * len(rows),
                           [r["dbn"] for r in rows]))
    template = build_template_set(docs)
    write_json(extracted_dir / "template_set.json", template)
    out = {}
    q = []
    for d in docs:
        mark_template(d, template)
        out[d["dbn"]] = d
        pr = d["priorities"]
        q.append({"dbn": d["dbn"], "school_name": d.get("school_name"), "pages": d["page_count"],
                  "accountability_status": d.get("accountability_status"), "grades_served": d.get("grades_served"),
                  "priorities_present": sum(i["status"] == "PRESENT" for i in pr.values()),
                  "priorities_missing": ",".join(k for k, i in pr.items() if i["status"] != "PRESENT"),
                  "has_sig_section": any(i.get("has_sig") for i in pr.values()),
                  "section5_pages": d["quality"].get("section5_pages"),
                  "section5_school_chars": d["quality"].get("section5_school_chars"),
                  "blank_section5_pages": len(d["quality"].get("blank_section5_pages") or []),
                  "possible_scanned_section5_pages": len(d["quality"].get("possible_scanned_section5_pages") or [])})
    return out, template, pd.DataFrame(q)


def units_for(docs: dict) -> tuple[dict, pd.DataFrame]:
    units = {dbn: plan_units(d) for dbn, d in docs.items()}
    return units, pd.DataFrame([u for us in units.values() for u in us])


# ------------------------------------------------------------------------------------------ protocol
def calibration_text(orig, det, docs, units) -> str:
    """A fixed, representative calibration prompt (instructions + detailed rubric + real plan evidence)."""
    dbn = sorted(docs)[0]
    u = next(x for x in units[dbn] if x["element_id"] == "E05" and x["applicability"] == "APPLICABLE")
    from .extraction import pack_evidence

    pk = pack_evidence(docs[dbn], "E05", u["priority_id"], 9000)
    msgs, _, _ = build_messages("M3", "B", orig=orig, det=det, dbn=dbn, element_id="E05", priority_id=u["priority_id"],
                                source_label=u.get("source_label"), evidence_text=pk["text"])
    return "\n\n".join(m["content"] for m in msgs)


def build_protocol(cfg: dict, orig: dict, det: dict, template: dict, cpt: dict, manifest: pd.DataFrame) -> dict:
    cpt_vals = [v["chars_per_token"] for v in cpt.values()]
    worst = round(min(cpt_vals) * cfg["CPT_SAFETY"], 4) if cpt_vals else cfg["CPT_FALLBACK"]
    inference = {"backend": "ollama", "options": {"temperature": cfg["TEMPERATURE"], "top_k": cfg["TOP_K"],
                                                  "repeat_penalty": 1.0, "num_ctx": cfg["NUM_CTX"]},
                 "num_predict_initial": cfg["NUM_PREDICT"], "min_reassess_predict": cfg["MIN_REASSESS_PREDICT"],
                 "seed_rule": "int(eval_id[:8], 16) % 2**31", "structured_output": "JSON Schema via Ollama `format`",
                 "determinism_note": "temperature 0 + top_k 1; not guaranteed bit-identical under concurrent batching"}
    budget = {"prompt_token_target": cfg["PROMPT_TOKEN_TARGET"], "template_overhead_tokens": cfg["TEMPLATE_OVERHEAD_TOKENS"],
              "chars_per_token_worst": worst, "chars_per_token_by_model": cpt,
              "rule": "evidence chars = (target - overhead - longest method prompt/cpt) * cpt; identical for all models, "
                      "methods and sequences of a unit; whole pieces only, primary sources first"}
    spec = frozen_prompt_spec()
    analysis_plan = {
        "primary_contrasts": [c[0] for c in A.PRIMARY_CONTRASTS], "matching": "exact unit (dbn, element, priority) within model/sequence or model/method",
        "agreement": ["exact", "adjacent", "quadratic weighted kappa", "Krippendorff alpha (ordinal) across models"],
        "uncertainty": f"school-clustered percentile bootstrap, B={cfg['BOOTSTRAP_B']}, seed={cfg['BOOTSTRAP_SEED']}",
        "overall_elements": "E04 and E12 analysed directly; school aggregates exclude them (sensitivity includes them)",
        "unresolved_confidence": "included as valid scores in primary analysis; sensitivity excludes them",
        "no_score_policy": "a score is missing only for a response that is still invalid after one format-repair request "
                           "(or a technical error); models may not abstain; missing scores are never zero-filled",
        "school_aggregate": "mean of applicable unit scores within element, then mean across elements (Overall excluded)",
        "exploratory": "per-model, per-element and per-priority breakdowns are exploratory (no multiplicity correction)"}
    core = {"experiment_version": cfg["EXPERIMENT_VERSION"], "seed": cfg["SEED"], "sample_sizes": cfg["SAMPLE_SIZES"],
            "sample_dbns": list(manifest.sort_values("selection_order")["dbn"]),
            "rubrics": {"original_sha256": orig["sha256"], "detailed_sha256": det["sha256"]},
            "scope_map_version": SCOPE_MAP_VERSION, "scope_map": scope_map(), "prompt_spec": spec,
            "validation_version": VALIDATION_VERSION, "confidence_thresholds": cfg["CONFIDENCE_THRESHOLDS"],
            "max_reassessments": cfg["MAX_REASSESSMENTS"], "score_bands": SCORE_BANDS, "inference": inference,
            "max_format_repairs": cfg.get("MAX_FORMAT_REPAIRS", 0),
            "analysis_plan": analysis_plan}
    evidence_cfg = {"extraction_version": EXTRACTION_VERSION, "retrieval_map_version": RETRIEVAL_MAP_VERSION,
                    "retrieval_map": RETRIEVAL_MAP, "template_set_sha": hash_obj(template["texts"], 16),
                    "budget_policy": {k: v for k, v in budget.items() if k != "chars_per_token_by_model"}}
    rc_spec = {"rc_prompt_version": RC_PROMPT_VERSION, "rc_checks": spec["rc_checks"], "rc_statuses": spec["rc_statuses"]}
    return {"frozen_at": now_iso(), "methodology_hash": hash_obj(core, 16), "evidence_config_hash": hash_obj(evidence_cfg, 16),
            "rc_spec_hash": hash_obj(rc_spec, 16), "inference": inference, "budget_policy": budget, "core": core,
            "evidence_config": evidence_cfg, "rc_spec": rc_spec}


def freeze_or_check(protocol: dict, path: Path, log) -> dict:
    """First call writes the frozen protocol; later calls must reproduce the same hashes (else stop)."""
    if path.exists():
        old = read_json(path)
        same = all(old[k] == protocol[k] for k in ("methodology_hash", "evidence_config_hash", "rc_spec_hash"))
        if not same:
            raise RuntimeError("The current methodology differs from the frozen protocol "
                               f"({path}). Assign a new EXPERIMENT_VERSION for a methodological change instead of mixing "
                               "results. Differences: " + ", ".join(k for k in ("methodology_hash", "evidence_config_hash",
                                                                                 "rc_spec_hash") if old[k] != protocol[k]))
        log(f"frozen protocol verified ({old['methodology_hash']}, frozen {old['frozen_at']})")
        return old
    write_json(path, protocol)
    log(f"protocol frozen: methodology {protocol['methodology_hash']}, evidence {protocol['evidence_config_hash']}")
    return protocol


def save_prompt_examples(prompts_dir: Path, orig, det, docs, units, packets) -> pd.DataFrame:
    dbn = sorted(docs)[0]
    rows = []
    for e in ("E02", "E05", "E12"):
        u = next(x for x in units[dbn] if x["element_id"] == e and x["applicability"] == "APPLICABLE")
        for m in METHODS:
            for s in ("A", "B"):
                msgs, ids, comp = build_messages(m, s, orig=orig, det=det, dbn=dbn, element_id=e, priority_id=u["priority_id"],
                                                 source_label=u.get("source_label"),
                                                 evidence_text=packets[dbn][u["unit_id"]]["text"])
                name = f"example_{e}_{u['priority_id'] or 'PLAN'}_{m}{s}"
                (prompts_dir / f"{name}.txt").write_text("\n\n".join(f"### {x['role'].upper()}\n{x['content']}" for x in msgs),
                                                          encoding="utf-8")
                (prompts_dir / f"{name}.schema.json").write_text(schema_json(output_schema(m, s, ids)), encoding="utf-8")
                rows.append({"example": name, "method": m, "sequence": s, "element_id": e, "n_criteria": len(ids),
                             "prompt_chars": sum(len(x["content"]) for x in msgs), "messages_sha": comp["messages_sha"],
                             "rubric_block_sha": comp["rubric_block_sha"]})
    write_json(prompts_dir / "frozen_prompt_spec.json", frozen_prompt_spec())
    return pd.DataFrame(rows)


def all_packets(docs, units, orig, det, policy, out_jsonl: Path) -> tuple[dict, pd.DataFrame]:
    packets, rows = {}, []
    for dbn in docs:
        packets[dbn] = build_packets(docs[dbn], units[dbn], orig, det, policy)
        for uid, pk in packets[dbn].items():
            rows.append({"unit_id": uid, "dbn": dbn, "packet_id": pk["packet_id"], **{k: pk["meta"][k] for k in (
                "element_id", "priority_id", "char_budget", "chars_used", "n_pieces", "primary_coverage",
                "truncated_primary", "no_primary_evidence")}, "pages": ",".join(map(str, pk["meta"]["pages"]))})
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for dbn in packets:
            for uid, pk in packets[dbn].items():
                f.write(json.dumps({"unit_id": uid, "packet_id": pk["packet_id"], "text": pk["text"], "meta": pk["meta"]},
                                   ensure_ascii=False) + "\n")
    return packets, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ workload / pilot
def workload(units_df: pd.DataFrame, manifest: pd.DataFrame, models: list[dict], n_methods: int, n_seqs: int,
             sizes=(25, 50, 100)) -> pd.DataFrame:
    appl = units_df[units_df["applicability"] == "APPLICABLE"]
    rows = []
    for w in sorted({m["wave"] for m in models}):
        new = [m for m in models if m["wave"] == w]
        cum = [m for m in models if m["wave"] <= w]
        for s in sizes:
            dbns = set(manifest.loc[manifest[f"in_sample_{s:03d}"], "dbn"])
            u = int(appl["dbn"].isin(dbns).sum())
            e2 = int(((appl["element_id"] == "E02") & appl["dbn"].isin(dbns)).sum())
            rows.append({"wave": w, "sample": s, "new_models": len(new), "cumulative_models": len(cum),
                         "cumulative_conditions": len(cum) * n_methods * n_seqs, "applicable_units": u,
                         "new_evaluation_keys": len(new) * n_methods * n_seqs * u,
                         "cumulative_evaluation_keys": len(cum) * n_methods * n_seqs * u,
                         "new_root_cause_keys": len(new) * e2,
                         "reference_reporting_slots_cumulative": len(cum) * n_methods * n_seqs * 12 * s})
    return pd.DataFrame(rows)


PILOT_ELEMENTS = {"P1": ["E01", "E02", "E04", "E05", "E06", "E08"], "ATT": ["E07", "E10"], "SWD": ["E03", "E11"],
                  None: ["E12"]}


def pilot_docs(manifest: pd.DataFrame, docs: dict, n: int) -> list[str]:
    """First SIG-eligible plan (if any) plus the earliest other plans in selection order."""
    order = list(manifest.sort_values("selection_order")["dbn"])
    sig = [d for d in order if (docs[d].get("accountability_status") or "").upper() in ("TSI", "ATSI", "CSI")]
    picks = sig[:1] + [d for d in order if d not in sig[:1]]
    return picks[:n]


def pilot_filter(u: dict) -> bool:
    if u["element_id"] == "E09":
        return True
    return u["element_id"] in PILOT_ELEMENTS.get(u["priority_id"], [])


# ------------------------------------------------------------------------------------------ concurrency benchmark
def benchmark_concurrency(make_study, tasks: list[dict], configs: list[dict], log) -> pd.DataFrame:
    """Run the same task list under different (workers, slots) settings in separate throwaway stores."""
    rows = []
    for c in configs:
        st = make_study(c["label"])
        ts = [t for t in tasks if t["model_id"] in c["models"]]
        t0 = time.time()
        res = st.run_tasks(ts, c["models"], max_workers=c["workers"], slots=c["slots"], progress_every=10 ** 6)
        el = time.time() - t0
        st.close()
        ov = A.overlap_stats(st.store / "raw_responses")
        rows.append({"config": c["label"], "models": len(c["models"]), "workers": c["workers"], "slots_per_model": c["slots"],
                     "tasks": len(ts), "elapsed_s": round(el, 1), "tasks_per_min": round(len(ts) / el * 60, 2),
                     "max_inflight_observed": res["max_inflight_observed"], **ov})
        log(f"benchmark {c['label']}: {len(ts)} tasks in {el:.0f}s ({len(ts) / el * 60:.1f}/min), overlap {ov}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ reporting bundle
DATA_DICTIONARY = {
    "eval_id": "Stable evaluation key: hash of experiment version, methodology hash, document SHA-256, exact model identity "
               "(tag, digest, inference settings), method, sequence, element, priority, rubric hash, prompt version, evidence "
               "configuration. Excludes wave, sample size and registry.",
    "dbn": "NYC school District-Borough-Number.", "model_id": "Study model identifier (registry).",
    "model_wave": "Execution wave in which the model was introduced (provenance only).",
    "method": "M1 original rubric; M2 detailed rubric; M3 detailed + confidence, threshold 75; M4 threshold 90.",
    "sequence": "A score-first; B explanation-first (field order enforced by JSON schema).",
    "condition": "model|method|sequence.", "element_id": "Rubric element E01-E12.",
    "priority_id": "P1-P5, ATT, SWD; PLAN for the whole-plan element E12.",
    "unit": "dbn|element|priority - the direct evaluation unit.",
    "status": "COMPLETED_VALID, UNRESOLVED_LOW_CONFIDENCE (valid score, confidence below threshold after max reassessments), "
              "ABSTAINED_INSUFFICIENT_EVIDENCE (valid response with null level and score: excerpts too fragmentary to assess; "
              "prompt-v2 onward), INVALID_RESPONSE (schema/parse failure), TECHNICAL_ERROR (no response after technical retries).",
    "scored": "True when a structurally valid final level/score exists (COMPLETED_VALID or UNRESOLVED_LOW_CONFIDENCE).",
    "not_scored": "Final evaluations without a score: invalid (failed validation) + abstained + technical error. Never zero-filled.",
    "invalid_reason": "Primary deterministic reason a response failed validation: output token limit (JSON cut off), unparseable "
                      "JSON, or a schema failure (missing field/criterion, invalid criterion status or level, out-of-range value).",
    "abstained": "ABSTAINED_INSUFFICIENT_EVIDENCE: reserved status for an evaluation that could not be assessed because of an "
                 "extraction or context limitation. Not scored, not zero. Model abstention is disabled in run002-v2.",
    "any_unverified_quote": "At least one quotation in the final attempt could not be verified verbatim against the plan "
                            "(unmatched, near/partial match or placeholder). Reported, not a reason by itself to remove a score.",
    "scored_below_threshold": "Scored under M3/M4 but final self-reported confidence stayed below the threshold (75/90) after "
                              "the maximum reassessments (status UNRESOLVED_LOW_CONFIDENCE).",
    "summary": "Plain-language account of the group's unscored evaluations, generated from the same counts.",
    "n_format_repairs": "Format-repair requests made for this evaluation (0 or 1): sent when a response was invalid; separate "
                        "from technical retries and from confidence reassessment.",
    "format_repaired": "True when the first response was invalid and the format-repair response was valid (then scored).",
    "repaired": "Number of evaluations in the group that were invalid at first and scored after a format-repair request.",
    "initial_level / final_level": "Integer 1-4 from the first / selected final attempt (M1, M2: identical).",
    "initial_score / final_score": "0-100 study-convention score; bands L1 0-24, L2 25-49, L3 50-74, L4 75-100.",
    "initial_confidence / final_confidence": "Self-reported 0-100 (M3/M4 only); not a calibrated probability.",
    "threshold_met": "Final confidence >= method threshold (M3/M4).",
    "n_reassessments": "Substantive confidence-driven reassessment calls (max 2).",
    "n_technical_retries": "Repeated calls after technical errors (timeouts, empty output); distinct from reassessment.",
    "n_quotes / n_verified": "Substantive quotations offered / found verbatim (normalised) in the plan.",
    "quote_verified_rate": "n_verified / substantive quotations (null when none offered).",
    "page_correct_rate": "Verified quotations whose cited PDF page contains the text / n_verified.",
    "band_ok": "Score lies inside the band of the assigned level.", "order_ok": "Emitted field order matches the sequence.",
    "evidence_truncated": "Primary evidence for the unit exceeded the budget; some pieces excluded (recorded).",
    "deterministic_flags": "Rule-based checks (schema, order, band, quotation, page, priority section).",
    "heuristic_flags": "Screening flags (score-explanation inconsistency, unsupported scoring, excessive confidence); not adjudicated.",
    "process_flags": "Reassessment context limit / invalid reassessment / output length.",
    "applicability": "APPLICABLE, NOT_APPLICABLE, APPLICABILITY_UNKNOWN, EXPECTED_SECTION_MISSING, EXTRACTION_FAILURE (units table).",
    "aggregate_pct": "School-level derived percentage: mean of unit scores within element, then mean across elements "
                     "(Overall E04/E12 excluded in primary view). Not an official rating; N/A and failures never count as 0.",
}


def report_bundle(*, store: Path, out_dir: Path, label: str, wave: int, models: list[dict], cfg: dict, protocol: dict,
                  units_df: pd.DataFrame, manifest: pd.DataFrame, orig: dict, det: dict, packets: dict, exec_runs: list,
                  docs_quality: pd.DataFrame, extra_sheets: dict | None = None, html: bool = True, B: int | None = None,
                  workbook: bool = True, log=print, fixtures: pd.DataFrame | None = None, basis: str | None = None) -> dict:
    """Compute all tables and write figures, statistics CSVs, the cumulative workbook and the HTML evidence report."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir, stats_dir = out_dir / "figures", out_dir / "statistics"
    stats_dir.mkdir(exist_ok=True)
    ev, rc = A.load_records(store)
    df = A.evals_table(ev)
    wave_models = [m for m in models if m["wave"] <= wave]
    if not df.empty:
        df = df[df["model_id"].isin({m["model_id"] for m in wave_models})]
    keep_ids = set(df["eval_id"]) if not df.empty else set()
    ev = [r for r in ev if r["eval_id"] in keep_ids]
    rct = A.rc_table([r for r in rc if r["model_id"] in {m["model_id"] for m in wave_models}])
    crit, quotes = A.criteria_tables(ev)
    Bv = B or cfg["BOOTSTRAP_B"]
    empty = df.empty
    cov = A.coverage_table(units_df, df if not empty else pd.DataFrame(columns=["model_id", "method", "sequence", "dbn", "status",
                                                                              "scored"]),
                           wave_models, cfg["METHODS"], cfg["SEQUENCES"], manifest, cfg["SAMPLE_SIZES"])
    q = A.quality_by_condition(df) if not empty else pd.DataFrame()
    contr = A.contrasts(df, B=Bv) if not empty else pd.DataFrame()
    contr_unres = A.contrasts(df, B=0, exclude_unresolved=True) if not empty else pd.DataFrame()
    contr_noov = A.contrasts(df, B=0, include_overall=False) if not empty else pd.DataFrame()
    reas = A.reassessment_contrast(df, B=Bv) if not empty else pd.DataFrame()
    agr = A.model_agreement(df) if not empty else pd.DataFrame()
    ft = A.failure_table(df) if not empty else pd.DataFrame()
    comp = A.compute_table(df, store / "raw_responses")
    ov = A.overlap_stats(store / "raw_responses")
    partial = bool((~cov["complete"]).any()) if not cov.empty else True
    tables = {"coverage": cov, "quality_by_condition": q, "contrasts": contr, "contrasts_excl_unresolved": contr_unres,
              "contrasts_excl_overall": contr_noov, "reassessment": reas, "model_agreement": agr, "failure_flags": ft,
              "compute": comp, "evaluations": df, "criteria": crit, "quotes": quotes, "root_cause": rct}
    for k, t in tables.items():
        if t is not None and not t.empty:
            t.to_csv(stats_dir / f"{k}.csv", index=False)
    write_json(stats_dir / "overlap.json", ov)
    # ---- figures
    reg = []
    if not cov.empty:
        for s in cfg["SAMPLE_SIZES"]:
            R.fig_progress(cov, figs_dir, partial, reg, s)
    if not empty:
        R.fig_validity(q, figs_dir, partial, reg)
        R.fig_level_distribution(df, figs_dir, partial, reg)
        R.fig_score_box(df, figs_dir, partial, reg)
        R.fig_confidence(df, figs_dir, partial, reg)
        R.fig_failures(ft, df, figs_dir, partial, reg)
        R.fig_evidence_vs_cost(q, figs_dir, partial, reg)
        R.fig_element_priority(df, figs_dir, partial, reg)
        R.fig_rc(rct, figs_dir, partial, reg)
        tag = R._status_tag(partial)
        for nm, L, Rr, within, ttl in (("transition_M1_vs_M2", {"method": "M1"}, {"method": "M2"}, ["model_id", "sequence"],
                                        "Level transitions: M1 (rows) to M2 (columns)"),
                                       ("transition_A_vs_B", {"sequence": "A"}, {"sequence": "B"}, ["model_id", "method"],
                                        "Level transitions: Sequence A (rows) to B (columns)")):
            t = A.transition_matrix(df, L, Rr, within)
            if t.values.sum():
                R.fig_heatmap(t, figs_dir, nm, ttl + tag, f"Counts of matched units (n={int(t.values.sum())}), pooled over "
                              "models and the other factor. Diagonal = same level.", reg, vmin=0, vmax=float(t.values.max()),
                              fmt="{:.0f}", xlabel="level (second condition)", ylabel="level (first condition)")
        for seq in cfg["SEQUENCES"]:
            k = A.pairwise_condition_kappa(df, seq)
            if k.shape[0] > 1:
                R.fig_heatmap(k.round(2), figs_dir, f"kappa_conditions_seq{seq}", f"Weighted kappa between conditions, "
                              f"Sequence {seq}" + tag, "Quadratic-weighted Cohen's kappa on matched units (blank: <5 pairs "
                              "or undefined). Agreement is not accuracy.", reg, vmin=-0.2, vmax=1, fmt="{:.2f}")
    write_json(figs_dir / "figure_registry.json", reg)
    figs = {r["figure"]: r["png"] for r in reg}
    # ---- workbook
    planned_conditions = [f"{m['model_id']}|{me}|{s}" for m in wave_models for me in cfg["METHODS"] for s in cfg["SEQUENCES"]]
    ctx = {"preliminary": partial, "coverage": cov, "evals": df, "quality": q, "contrasts": contr, "reassess": reas,
           "agreement": agr, "failures": ft, "rc": rct, "compute": comp, "overlap": ov, "models": wave_models,
           "n_sampled": len(manifest), "corpus_n": cfg.get("_corpus_n"), "eligible_n": cfg.get("_eligible_n"),
           "seed": cfg["SEED"], "figures": figs,
           "units_per_plan": float((units_df["applicability"] == "APPLICABLE").sum() / max(1, units_df["dbn"].nunique())), "planned_conditions": planned_conditions, "label": label, "wave": wave,
           "basis": basis or "production",
           "fixtures": fixtures[fixtures["model_id"].isin([m["model_id"] for m in wave_models])]
           if fixtures is not None and not fixtures.empty else None}
    from .deliverables import key_facts

    kf = key_facts(ctx)
    ctx["key_facts"] = kf
    xl = None
    if workbook:
        sheets = workbook_sheets(ctx, df, ev, crit, quotes, rct, units_df, manifest, cfg, protocol, exec_runs, docs_quality,
                                 contr_unres, contr_noov, extra_sheets)
        xl = out_dir / f"cep_results_{label}.xlsx"
        notes = {"School_Wide": f"One row per DBN; {len(planned_conditions)} planned condition columns per measure "
                                "(pct = derived school aggregate %, nunits = scored units). Blank = not (yet) scored, never zero.",
                 "Executive_Summary": ("PRELIMINARY - partial coverage. " if partial else "") +
                                      "Research use only; not official NYCPS ratings. Agreement between models is not accuracy."}
        write_json(out_dir / "workbook_coverage.json", R.write_workbook(xl, sheets, notes))
    # ---- HTML evidence report
    html_path = None
    if html and ev:
        rub = {}
        for e in ELEMENTS:
            rub[f"orig|{e}"] = rubric_block_original(orig, e)
            prs = [None] if e == "E12" else list(units_df["priority_id"].dropna().unique())
            for p in prs:
                try:
                    rub[f"det|{e}|{p or 'PLAN'}"] = rubric_block_detailed(det, e, p)
                except Exception:
                    pass
        names = dict(zip(manifest["dbn"], manifest["school_name"].fillna("")))
        banner = (f"<b>{'PRELIMINARY - partial coverage. ' if partial else ''}</b>{len(df):,} direct evaluations from "
                  f"{df['model_id'].nunique()} models on {df['dbn'].nunique()} plans. Research use only: not official NYCPS "
                  f"ratings. Quotation checks are exact-text matches against the PDF; a verified quote shows the text exists, "
                  f"not that it supports the level.")
        html_path = R.write_html_report(out_dir / "evidence_report", f"CEP AI evaluation evidence report - {label}",
                                        f"Run 002 | methodology {protocol['methodology_hash']} | generated {now_iso()[:16]}",
                                        banner, ev, packets, rub, names)
    write_json(out_dir / "report_status.json", {"label": label, "wave": wave, "generated_at": now_iso(), "preliminary": partial,
                                                "n_evaluations": len(df), "n_root_cause": len(rct), "figures": len(reg),
                                                "workbook": str(xl) if xl else None, "html": str(html_path) if html_path else None,
                                                "seconds": round(time.time() - t0, 1)})
    log(f"report bundle '{label}' written to {out_dir} in {time.time() - t0:.0f}s ({len(df):,} evaluations, {len(reg)} figures)")
    ctx.update(workbook=str(xl) if xl else None, html=str(html_path) if html_path else None, out_dir=str(out_dir), figure_registry=reg)
    return ctx


def workbook_sheets(ctx, df, ev, crit, quotes, rct, units_df, manifest, cfg, protocol, exec_runs, docs_quality, contr_unres,
                    contr_noov, extra) -> dict:
    kf = ctx["key_facts"]
    cov = ctx["coverage"]
    summ = [("Status", "PRELIMINARY - partial coverage" if ctx["preliminary"] else "All planned keys finalised", ""),
            ("Evidence basis", ctx.get("basis", "production"),
             f"{kf.get('finalised_basis')} of {kf.get('planned_basis')} keys planned for the units with results are final"),
            ("Wave snapshot", ctx["label"], f"models with wave <= {ctx['wave']}"),
            ("Models in snapshot", len(ctx["models"]), ", ".join(m["model_id"] for m in ctx["models"])),
            ("Planned conditions (model x method x sequence)", len(ctx["planned_conditions"]), ""),
            ("Sampled plans", ctx["n_sampled"], f"seed {cfg['SEED']}; nested 25/50/100"),
            ("Final evaluations recorded", len(df), "canonical store, latest record per key"),
            ("Scored (valid) evaluations", kf["n_scored"], "COMPLETED_VALID + UNRESOLVED_LOW_CONFIDENCE"),
            ("Valid rate", kf["valid_rate"], "denominator: final evaluations"),
            ("Verified quotation rate", kf.get("quote_verified_rate"), "denominator: substantive quotations"),
            ("Correct page rate (verified quotes)", kf.get("page_correct_rate"), "denominator: verified quotations"),
            ("Planned keys, 100-plan sample", kf["planned_100"], "applicable units x conditions"),
            ("Finalised keys, 100-plan sample", kf["finalised_100"], "valid + unresolved + invalid")]
    for c in ("M1_vs_M2", "A_vs_B", "M2_vs_M3final", "M2_vs_M4final", "M3_vs_M4final"):
        d = kf.get(c) or {}
        summ.append((f"{c}: exact agreement (pooled)", d.get("exact_agreement"), f"pairs={d.get('n_pairs')}, schools={d.get('n_schools')}"))
        summ.append((f"{c}: weighted kappa (pooled)", d.get("weighted_kappa"), f"95% CI {d.get('weighted_kappa_ci95')}"))
    runs = pd.DataFrame(exec_runs) if exec_runs else pd.DataFrame()
    wave_tbl = pd.DataFrame([{k: m.get(k) for k in ("wave", "model_id", "display_name", "ollama_tag", "digest", "parameter_size",
                                                    "quantization", "native_context_length", "available", "blocker")}
                             for m in ctx["models"]])
    sc = df[df["scored"]] if not df.empty else df
    pr_lvl = sc.groupby(["dbn", "priority_id", "condition"]).agg(mean_score=("final_score", "mean"), n_units=("unit", "size"),
                                                               mean_level=("final_level", "mean")).reset_index() if not sc.empty else pd.DataFrame()
    el_lvl = sc.groupby(["dbn", "element_id", "condition"]).agg(mean_score=("final_score", "mean"), n_units=("unit", "size"),
                                                              mean_level=("final_level", "mean")).reset_index() if not sc.empty else pd.DataFrame()
    reas_hist = []
    for r in ev:
        if r["method"] in ("M3", "M4"):
            for i, a in enumerate(r.get("attempt_validations") or []):
                reas_hist.append({"eval_id": r["eval_id"], "dbn": r["dbn"], "model_id": r["model_id"], "method": r["method"],
                                  "sequence": r["sequence"], "element_id": r["element_id"], "priority_id": r["priority_id"],
                                  "attempt": i, "kind": "initial" if i == 0 else "reassessment", "valid": a.get("valid"),
                                  "level": a.get("level"), "score": a.get("score"), "confidence": a.get("confidence"),
                                  "verified_quotes": (a.get("evidence") or {}).get("n_verified"),
                                  "attempt_id": a.get("attempt_id"), "final_status": r["status"]})
    miss_units = units_df[units_df["applicability"] != "APPLICABLE"][["dbn", "element_id", "priority_id", "applicability",
                                                                       "rationale"]]
    miss_evals = df[df["status"] != "COMPLETED_VALID"][["eval_id", "dbn", "model_id", "method", "sequence", "element_id",
                                                        "priority_id", "status", "deterministic_flags", "process_flags"]] \
        if not df.empty else pd.DataFrame()
    # Why evaluations have no score (user requirement): by model, by model x method x sequence, and one row per evaluation
    uns_model = A.nonscored_breakdown(df, ("model_id",)) if not df.empty else pd.DataFrame()
    uns_cond = A.nonscored_breakdown(df, ("model_id", "method", "sequence")) if not df.empty else pd.DataFrame()
    uns_detail = df[~df["scored"] | (df["status"] == "UNRESOLVED_LOW_CONFIDENCE")][
        ["eval_id", "dbn", "model_id", "method", "sequence", "element_id", "priority_id", "status", "invalid_reason",
         "schema_errors", "any_unverified_quote", "n_quotes", "n_verified", "n_unverified_quotes", "initial_confidence",
         "final_confidence", "threshold", "n_reassessments", "final_missing_evidence", "final_explanation", "process_flags"]] \
        if not df.empty else pd.DataFrame()
    fsum = ctx["failures"].groupby(["category", "check_type", "model_id", "method"])["eval_id"].nunique().rename(
        "n_evaluations_flagged").reset_index() if not ctx["failures"].empty else pd.DataFrame()
    dd = pd.DataFrame([{"field": k, "definition": v} for k, v in DATA_DICTIONARY.items()])
    conf = pd.DataFrame([{"key": k, "value": json.dumps(v, default=str) if not isinstance(v, (str, int, float, bool)) else v}
                         for k, v in cfg.items() if not k.startswith("_")] +
                        [{"key": f"protocol.{k}", "value": protocol[k]} for k in ("methodology_hash", "evidence_config_hash",
                                                                                   "rc_spec_hash", "frozen_at")] +
                        [{"key": "protocol.chars_per_token_worst", "value": protocol["budget_policy"]["chars_per_token_worst"]}])
    sheets = {"Executive_Summary": pd.DataFrame(summ, columns=["metric", "value", "denominator / note"]),
              "Wave_Membership": wave_tbl, "Coverage": cov, "Execution_Runs": runs,
              "School_Wide": R.school_wide(df, ctx["planned_conditions"], manifest, units_df) if not df.empty else
              manifest[["dbn", "selection_order", "sample_membership"]],
              "School_Wide_incl_Overall": R.school_wide(df, ctx["planned_conditions"], manifest, units_df, include_overall=True)
              if not df.empty else pd.DataFrame(),
              "Priority_Level": pr_lvl, "Element_Level": el_lvl,
              "Level_Distribution": A.level_distribution(df, ["model_id", "method", "sequence", "element_id"]) if not df.empty else pd.DataFrame(),
              "Evaluations_Detail": df, "Criterion_Evidence": crit, "Quotations": quotes, "Root_Cause": rct,
              "Comparisons": ctx["contrasts"], "Comparisons_excl_Unresolved": contr_unres,
              "Comparisons_excl_Overall": contr_noov, "Model_Agreement": ctx["agreement"],
              "Confidence_Reassessment": ctx["reassess"], "Reassessment_History": pd.DataFrame(reas_hist),
              "Evidence_Quality": ctx["quality"], "Failure_Summary": fsum, "Failure_Detail": ctx["failures"],
              "Compute": ctx["compute"], "Unscored_By_Model": uns_model, "Unscored_By_Condition": uns_cond,
              "Unscored_Detail": uns_detail, "Missing_NA_Units": miss_units, "Invalid_Unresolved_Evals": miss_evals,
              "Extraction_Quality": docs_quality, "Sample_Manifest": manifest, "Data_Dictionary": dd, "Configuration": conf}
    fx = ctx.get("fixtures")
    if fx is not None and not fx.empty:
        fs = fx.assign(detected=fx["result"] == "PASS").groupby(["fixture_id", "description", "expected", "model_id"]).agg(
            runs=("result", "size"), passed=("detected", "sum"),
            partial=("result", lambda r: int((r == "PARTIAL").sum()))).reset_index()
        fs["pass_rate"] = (fs["passed"] / fs["runs"]).round(3)
        sheets["Fixture_Sensitivity"] = fs
        sheets["Fixture_Detail"] = fx
    if extra:
        sheets.update(extra)
    return sheets


# ------------------------------------------------------------------------------------------ completion + QA
def completion_tables(units_df, manifest, models, methods, sequences, store: Path, sizes=(25, 50, 100)) -> pd.DataFrame:
    ev, rc = A.load_records(store)
    df = A.evals_table(ev) if ev else pd.DataFrame(columns=["model_id", "method", "sequence", "dbn", "status", "scored"])
    cov = A.coverage_table(units_df, df, models, methods, sequences, manifest, sizes)
    return cov


def run_pytest(root: Path) -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(root / "tests")],
                       capture_output=True, text=True, cwd=root)
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    return {"returncode": r.returncode, "summary": tail[0], "passed": r.returncode == 0}


def write_completion_report(path_md: Path, info: dict) -> None:
    L = [f"# Run 002 completion report ({info['generated_at'][:16]})", "",
         f"**Status:** {info['status']}", "",
         f"- Notebook: `{info['notebook']}`", f"- Execution command: `{info['command']}`",
         f"- Experiment version: {info['experiment_version']}; methodology hash {info['methodology_hash']}",
         f"- Session wall time: {info['session_hours']:.2f} h; inference concurrency: {info['concurrency']}", "",
         "## Completed vs planned evaluation keys", "", info["coverage_md"], "",
         "## Evaluations without scores (reasons)", ""] + [f"- {x}" for x in info.get("unscored", []) or ["none recorded"]] + ["",
         "## New vs reused evaluations by execution run", "", info["runs_md"], "",
         "## Blockers and remaining work", ""] + [f"- {b}" for b in info["blockers"]] + ["",
         "## How to resume", "", info["resume"], "", "## Resources", "", info["resources_md"], ""]
    path_md.write_text("\n".join(L), encoding="utf-8")
