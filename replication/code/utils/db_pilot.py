"""Evidence-source pilot: answers database (DB) vs PDF extraction (PDF) for rubric elements E01-E03.

Same units, models, method (M2, detailed rubric) and both sequences in each arm; only the evidence text differs.
Quotations from both arms are verified against the same PDF text. Stores live under outputs/db_pilot/ and never mix
with the main experiment's stores (experiment version run002-v2-dbpilot, separate evidence configuration hash).

Run:  .venv/bin/python -m utils.db_pilot --schools 6
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import db_evidence as DBE
from .common import Logger, hash_obj, read_json, write_json
from .extraction import extract_cached, mark_template
from .model_runner import Study, build_packets, plan_units
from .rubric import parse_detailed_rubric, parse_original_rubric

ROOT = Path(__file__).resolve().parents[1]
DB_DEFAULT = "<ANSWERS_DB_PATH>"
OUT = ROOT / "outputs" / "db_pilot"


def select_schools(rows: pd.DataFrame, inv: pd.DataFrame, n: int, seed: int = 42, must=("<PILOT_SCHOOL_CODE>",)) -> list[str]:
    usable = rows.assign(c=rows["answer_text"].fillna("").str.len()).groupby(["school_key", "table_no"])["c"].sum()
    ok = (usable >= 20).groupby("school_key").sum()
    cand = sorted(k for k in ok[ok >= 5].index if k in set(inv["file_code"]))
    rng = np.random.default_rng(seed)
    pick = [k for k in must if k in cand]
    rest = [k for k in cand if k not in pick]
    pick += list(rng.choice(rest, size=max(0, n - len(pick)), replace=False))
    return pick


def prepare(n_schools: int, db_path: str, log) -> dict:
    rows, _ = DBE.load_answers(db_path)
    inv = pd.read_csv(ROOT / "outputs/manifests/corpus_inventory.csv", dtype=str)
    inv = inv[inv["readable"] == "True"].drop_duplicates("file_code")
    keys = select_schools(rows, inv, n_schools)
    sel = inv[inv["file_code"].isin(keys)].set_index("file_code").loc[keys].reset_index()
    proto = read_json(ROOT / "config/frozen_protocol_run002-v2.json")
    template = read_json(ROOT / "outputs/extracted_content/template_set.json")
    orig = parse_original_rubric(ROOT / "original_rubric.pdf")
    det = parse_detailed_rubric(ROOT / "detailed_rubric.xlsx")
    with ProcessPoolExecutor(6) as ex:
        docs = list(ex.map(extract_cached, sel["original_path"], [ROOT / "outputs/extracted_content"] * len(sel), sel["dbn"]))
    D, U, PK_PDF, PK_DB, qual = {}, {}, {}, {}, []
    for d, key in zip(docs, sel["file_code"]):
        mark_template(d, template)
        units = plan_units(d)
        pdf = build_packets(d, units, orig, det, proto["budget_policy"])
        db, q = DBE.build_db_packets(d["dbn"], rows[rows["school_key"] == key], pdf)
        keep = set(db)                                    # units evaluated in both arms
        D[d["dbn"]] = d
        U[d["dbn"]] = [u for u in units if u["unit_id"] in keep]
        PK_PDF[d["dbn"]] = {k: v for k, v in pdf.items() if k in keep}
        PK_DB[d["dbn"]] = db
        qual.append(q)
    log(f"db pilot: schools {list(sel['dbn'])}; units per arm {sum(len(v) for v in U.values())}")
    return {"docs": D, "units": U, "pk_pdf": PK_PDF, "pk_db": PK_DB, "proto": proto, "orig": orig, "det": det,
            "quality": pd.concat(qual, ignore_index=True), "dbns": list(sel["dbn"])}


def _interleave(tasks: list[dict], dbns: list[str], seqs) -> list[dict]:
    """Order tasks so a time-capped run still covers every school: sequence A first, units interleaved across schools."""
    rank, seen = {}, {}
    for t in tasks:
        u = t["unit"]
        if u["unit_id"] not in rank:
            seen[u["dbn"]] = seen.get(u["dbn"], -1) + 1
            rank[u["unit_id"]] = seen[u["dbn"]]
    return sorted(tasks, key=lambda t: (list(seqs).index(t["sequence"]), rank[t["unit"]["unit_id"]],
                                        dbns.index(t["unit"]["dbn"])))


def run(n_schools: int = 6, db_path: str = DB_DEFAULT, methods=("M2",), seqs=("A", "B"), slots: int = 2,
        deadline_min: float | None = None) -> dict:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    log = Logger(OUT / "db_pilot.log")
    P = prepare(n_schools, db_path, log)
    cfg = read_json(ROOT / "config/experiment_config.json")
    reg = read_json(ROOT / "outputs/manifests/model_registry_resolved.json")["models"]
    models = [m for m in reg if m.get("wave") == 1 and m.get("available", True)]
    mids = [m["model_id"] for m in models]
    scfg = {"OLLAMA_URL": cfg["OLLAMA_URL"], "EXPERIMENT_VERSION": "run002-v2-dbpilot",
            "MAX_TECHNICAL_RETRIES": cfg["MAX_TECHNICAL_RETRIES"], "REQUEST_TIMEOUT_S": cfg["REQUEST_TIMEOUT_S"],
            "CONFIDENCE_THRESHOLDS": cfg["CONFIDENCE_THRESHOLDS"], "MAX_REASSESSMENTS": cfg["MAX_REASSESSMENTS"],
            "MAX_FORMAT_REPAIRS": 1}
    arms = {}
    for arm, pk in (("pdf", P["pk_pdf"]), ("db", P["pk_db"])):
        proto = dict(P["proto"])
        proto["evidence_config_hash"] = hash_obj({"base": P["proto"]["evidence_config_hash"], "arm": arm,
                                                  "db_evidence_version": DBE.DB_EVIDENCE_VERSION}, 16)
        st = Study(scfg, proto, P["orig"], P["det"], models, P["docs"], P["units"], pk, OUT / f"store_{arm}", log,
                   run_label=f"dbpilot:{arm}")
        if deadline_min:
            st.deadline = time.time() + deadline_min * 60
        arms[arm] = (st, _interleave(st.eval_tasks(P["dbns"], mids, list(methods), list(seqs)), P["dbns"], seqs))
    n = sum(len(t) for _, t in arms.values())
    log(f"db pilot: {n} evaluation tasks ({len(arms['pdf'][1])} per arm); models {mids}; methods {methods}; sequences {seqs}")
    t0 = time.time()
    res = {}

    def go(arm):
        st, tasks = arms[arm]
        res[arm] = st.run_tasks(tasks, mids, max_workers=len(mids), slots=slots, progress_every=100)
        st.writer.flush()
        st.close()

    th = [threading.Thread(target=go, args=(a,)) for a in arms]  # both arms at once: same contention for both
    for t in th:
        t.start()
    for t in th:
        t.join()
    log(f"db pilot finished in {(time.time() - t0) / 60:.1f} min")
    P["quality"].to_csv(OUT / "db_completeness_selected_schools.csv", index=False)
    return compare(P)


def _arm_table(arm: str) -> pd.DataFrame:
    ev, _ = A.load_records(OUT / f"store_{arm}")
    d = A.evals_table(ev)
    d["arm"] = arm
    return d


def compare(P: dict | None = None) -> dict:
    d = pd.concat([_arm_table("pdf"), _arm_table("db")], ignore_index=True)
    d.to_csv(OUT / "db_pilot_evaluations.csv", index=False)
    s = d[d["scored"]]
    summ = d.groupby("arm").agg(evaluations=("eval_id", "size"), scored=("scored", "sum"),
                                invalid=("status", lambda x: int((x == "INVALID_RESPONSE").sum())),
                                repaired=("format_repaired", "sum"),
                                band_consistency=("band_ok", "mean"), quote_verified=("quote_verified_rate", "mean"),
                                page_correct=("page_correct_rate", "mean"), quotes_per_eval=("n_quotes", "mean"),
                                evidence_chars=("evidence_chars", "mean"), prompt_tokens=("prompt_tokens", "mean"),
                                output_tokens=("output_tokens", "mean"), model_seconds=("model_seconds", "mean"))
    summ["mean_level"] = s.groupby("arm")["final_level"].mean()
    summ["level_1_share"] = s.groupby("arm")["final_level"].apply(lambda x: (x == 1).mean())
    # stability and agreement within each arm
    rows = []
    for arm, g in s.groupby("arm"):
        w = g.pivot_table(index=["unit", "model_id"], columns="sequence", values="final_level")
        ab = (w["A"] == w["B"]).mean() if {"A", "B"} <= set(w) else np.nan
        m = g.pivot_table(index=["unit", "sequence"], columns="model_id", values="final_level")
        try:
            import krippendorff
            alpha = krippendorff.alpha(m.T.values, level_of_measurement="ordinal")
        except Exception:
            alpha = np.nan
        rows.append({"arm": arm, "a_vs_b_exact": ab, "kripp_alpha_models": alpha})
    summ = summ.join(pd.DataFrame(rows).set_index("arm"))
    # matched comparison: same unit, model and sequence across arms
    w = s.pivot_table(index=["unit", "model_id", "sequence"], columns="arm", values="final_level").dropna()
    matched = {"n_pairs": len(w), "exact_agreement": float((w["db"] == w["pdf"]).mean()) if len(w) else None,
               "mean_level_db_minus_pdf": float((w["db"] - w["pdf"]).mean()) if len(w) else None,
               "db_lower_share": float((w["db"] < w["pdf"]).mean()) if len(w) else None,
               "db_higher_share": float((w["db"] > w["pdf"]).mean()) if len(w) else None}
    by_el = s.pivot_table(index=["element_id"], columns="arm", values="final_level", aggfunc="mean").round(2)
    out = {"summary": summ.round(3), "matched": matched, "by_element": by_el}
    summ.round(3).to_csv(OUT / "db_vs_pdf_summary.csv")
    write_json(OUT / "db_vs_pdf_matched.json", matched)
    with pd.ExcelWriter(OUT / "db_pilot_results.xlsx") as xw:
        summ.round(3).to_excel(xw, sheet_name="Summary_by_arm")
        pd.DataFrame([matched]).to_excel(xw, sheet_name="Matched_levels", index=False)
        by_el.to_excel(xw, sheet_name="Mean_level_by_element")
        A.nonscored_breakdown(d, ("arm", "model_id")).to_excel(xw, sheet_name="Unscored_By_Arm_Model", index=False)
        d.to_excel(xw, sheet_name="Evaluations_Detail", index=False)
        if P is not None:
            P["quality"].to_excel(xw, sheet_name="DB_Completeness", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--schools", type=int, default=6)
    ap.add_argument("--db", default=DB_DEFAULT)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--deadline-min", type=float, default=None)
    a = ap.parse_args()
    r = compare() if a.compare_only else run(a.schools, a.db, slots=a.slots, deadline_min=a.deadline_min)
    print(r["summary"].to_string())
    print(json.dumps(r["matched"], indent=1))
    print(r["by_element"].to_string())
