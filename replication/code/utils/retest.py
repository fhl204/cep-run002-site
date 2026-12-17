"""Test-retest side pilot (scope update U6): the same ratings asked a second time, with everything held the same.

For the first RETEST_PLANS plans of the selection order, every focus unit (the run's sections x priorities) is asked
again in all eight conditions on every model, after that model's original rating exists. The frozen Run 3 protocol,
the evidence packets, the prompts, the model digests, the decoding options and the per-evaluation seed are the same:
the evaluation key is identical, and before anything runs each prompt hash and evidence-packet id is checked against the
original record (a mismatch stops the pilot). Only the occasion differs: a new process and server session, and whatever
else the server is answering at the same time (requests are batched up to 4 per model, as in the original run).

The pilot is outside the main analysis set. It runs inside the notebook as milestones RT003-W3, RT003-W2 and RT003-W1,
after the 10-plan stage on all waves, through the same GPU gate as the main run (a separate process would make Ollama
evict models the main run is using: seen on 16 Dec). Its ratings are stored in outputs/run003/retest/store, never in the
main store; the master database holds them under run_label "run003 retest" (source_kind "retest"); this module pairs each
one with its original and writes the report, which the notebook reads. Shareable outputs use plan numbers
(selection order), never school codes.

    .venv/bin/python -m utils.retest --check     # prompts and evidence of every planned retest equal the originals
    .venv/bin/python -m utils.retest --report    # rebuild outputs/run003/retest/retest_report.md and retest_summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import run003 as R3
from .common import read_json, write_json
from .extraction import extract_cached, mark_template
from .model_runner import Study, build_packets, plan_units
from .prompts import build_messages
from .rubric import parse_detailed_rubric, parse_original_rubric

ROOT = Path(__file__).resolve().parents[1]
R3_DIR = ROOT / "outputs" / "run003"
MAIN_STORE = R3_DIR / "store"
OUT = R3_DIR / "retest"
STORE = OUT / "store"          # = R3_RETEST_STORE in the notebook
RUN_LABEL = "run003 retest"   # master-database run label
RETEST_PLANS = 3
RETEST_VERSION = "retest-v1"
CONDITIONS = [f"{m}{q}" for m in ("M1", "M2", "M3", "M4") for q in ("A", "B")]


# ------------------------------------------------------------------------------------------ inputs
def _setup() -> dict:
    return read_json(R3_DIR / "status.json")["setup"]


def prepare(n_plans: int = RETEST_PLANS, log=print) -> dict:
    """Rebuild the run's frozen inputs for the retest plans exactly as the notebook builds them."""
    setup = _setup()
    proto = read_json(ROOT / "config" / f"frozen_protocol_{setup['experiment_version']}.json")
    assert proto["methodology_hash"] == setup["methodology_hash"], "frozen protocol differs from the running protocol"
    assert proto["evidence_config_hash"] == setup["evidence_config_hash"], "evidence configuration differs"
    man = pd.read_csv(ROOT / "outputs" / "manifests" / "sample_manifest.csv").sort_values("selection_order")
    sel = man.head(n_plans)
    template = read_json(ROOT / "outputs" / "extracted_content" / "template_set.json")
    orig = parse_original_rubric(ROOT / "original_rubric.pdf")
    det = parse_detailed_rubric(ROOT / "detailed_rubric.xlsx")
    docs, units, packets = {}, {}, {}
    for _, r in sel.iterrows():
        d = extract_cached(r["original_path"], ROOT / "outputs" / "extracted_content", r["dbn"])
        mark_template(d, template)
        docs[r["dbn"]] = d
        units[r["dbn"]] = plan_units(d)
        packets[r["dbn"]] = build_packets(d, units[r["dbn"]], orig, det, proto["budget_policy"])
    p = setup["parameters"]
    cfg = read_json(ROOT / "config" / "experiment_config.json")
    scfg = {"OLLAMA_URL": cfg["OLLAMA_URL"], "EXPERIMENT_VERSION": setup["experiment_version"],
            "MAX_TECHNICAL_RETRIES": p["max_technical_retries"], "REQUEST_TIMEOUT_S": p["request_timeout_s"],
            "CONFIDENCE_THRESHOLDS": p["confidence_thresholds"], "MAX_REASSESSMENTS": p["max_reassessments"],
            "MAX_FORMAT_REPAIRS": p["max_format_repairs"]}
    models = read_json(ROOT / "outputs" / "manifests" / "model_registry_resolved.json")["models"]
    flt = R3.focus_filter([s["element_id"] for s in setup["sections"]], setup["priorities"])
    plan_no = dict(zip(sel["dbn"], sel["selection_order"].astype(int)))
    log(f"retest: plans {sorted(plan_no.values())}; sections {[s['element_id'] for s in setup['sections']]}; "
        f"priorities {setup['priorities']}")
    return {"setup": setup, "proto": proto, "cfg": scfg, "orig": orig, "det": det, "docs": docs, "units": units,
            "packets": packets, "models": models, "flt": flt, "dbns": list(sel["dbn"]), "plan_no": plan_no}


def make_study(P: dict, log) -> Study:
    return Study(P["cfg"], P["proto"], P["orig"], P["det"], P["models"], P["docs"], P["units"], P["packets"], STORE, log,
                 run_label=RUN_LABEL)


def originals() -> dict:
    return {r["eval_id"]: r for r in R3.load_store(MAIN_STORE)}


def check_identical(st: Study, tasks: list[dict], orig_recs: dict) -> dict:
    """Prompt hash and evidence packet of every task with an original must equal the original's (else stop)."""
    n = bad_msg = bad_pk = 0
    for t in tasks:
        o = orig_recs.get(t["eval_id"])
        if o is None:
            continue
        u = t["unit"]
        pk = st.packets[u["dbn"]][u["unit_id"]]
        _, _, comp = build_messages(t["method"], t["sequence"], orig=st.orig, det=st.det, dbn=u["dbn"],
                                    element_id=u["element_id"], priority_id=u["priority_id"],
                                    source_label=u.get("source_label"), evidence_text=pk["text"])
        n += 1
        bad_msg += comp["messages_sha"] != o.get("messages_sha")
        bad_pk += pk["packet_id"] != o.get("evidence_packet_id")
    return {"checked": n, "prompt_mismatch": int(bad_msg), "packet_mismatch": int(bad_pk)}


# ------------------------------------------------------------------------------------------ comparison
def _raw_texts(store: Path, attempt_ids: set[str]) -> dict:
    out = {}
    d = store / "raw_responses"
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        for line in open(p, encoding="utf-8"):
            if '"attempt_id"' not in line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("attempt_id") in attempt_ids and r.get("raw") is not None:
                out[r["attempt_id"]] = (r["raw"], r.get("inflight_at_start"))
    return out


def _lvl(v):
    return (v or {}).get("level") if (v or {}).get("valid") else None


def pairs() -> pd.DataFrame:
    """One row per rating asked twice: the original (main run) and the retest."""
    ret = {r["eval_id"]: r for r in R3.load_store(STORE)}
    if not ret:
        return pd.DataFrame()
    org = {k: v for k, v in originals().items() if k in ret}
    plan_no = dict(zip(*pd.read_csv(ROOT / "outputs" / "manifests" / "sample_manifest.csv")[["dbn", "selection_order"]]
                        .values.T))
    ids = {r.get(k) for rs in (org, ret) for r in rs.values() for k in ("initial_attempt_id", "final_attempt_id")}
    raw_o, raw_r = _raw_texts(MAIN_STORE, ids), _raw_texts(STORE, ids)
    rows = []
    for k, r in ret.items():
        o = org.get(k)
        if o is None:
            continue
        ro_i, rr_i = raw_o.get(o.get("initial_attempt_id")), raw_r.get(r.get("initial_attempt_id"))
        ro_f, rr_f = raw_o.get(o.get("final_attempt_id")), raw_r.get(r.get("final_attempt_id"))
        scored = lambda x: x.get("status") == "COMPLETED_VALID"
        rows.append({
            "plan": int(plan_no.get(o["dbn"], -1)), "element_id": o["element_id"], "priority_id": o["priority_id"],
            "model_id": o["model_id"], "wave": o.get("model_wave"), "method": o["method"], "sequence": o["sequence"],
            "condition": f"{o['method']}{o['sequence']}",
            "status_1": o.get("status"), "status_2": r.get("status"),
            "level_init_1": _lvl(o.get("initial")), "level_init_2": _lvl(r.get("initial")),
            "level_1": (o.get("final") or {}).get("level") if scored(o) else None,
            "level_2": (r.get("final") or {}).get("level") if scored(r) else None,
            "conf_init_1": (o.get("initial") or {}).get("confidence"), "conf_init_2": (r.get("initial") or {}).get("confidence"),
            "reassess_1": o.get("n_reassessments"), "reassess_2": r.get("n_reassessments"),
            "same_text_initial": (ro_i[0] == rr_i[0]) if ro_i and rr_i else None,
            "same_text_final": (ro_f[0] == rr_f[0]) if ro_f and rr_f else None,
            "inflight_1": ro_i[1] if ro_i else None, "inflight_2": rr_i[1] if rr_i else None,
            "same_prompt": o.get("messages_sha") == r.get("messages_sha"),
            "same_packet": o.get("evidence_packet_id") == r.get("evidence_packet_id"),
        })
    return pd.DataFrame(rows)


def _stats(g: pd.DataFrame) -> dict:
    both = g.dropna(subset=["level_1", "level_2"])
    a, b = both["level_1"].astype(int), both["level_2"].astype(int)
    ini = g.dropna(subset=["level_init_1", "level_init_2"])
    txt = g["same_text_initial"].dropna()
    conf = g.dropna(subset=["conf_init_1", "conf_init_2"])
    re_ = g.dropna(subset=["reassess_1", "reassess_2"])
    re_ = re_[re_["method"].isin(["M3", "M4"])]
    f = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)
    return {"pairs": int(len(g)), "both_scored": int(len(both)),
            "same_status": f((g["status_1"] == g["status_2"]).mean()) if len(g) else None,
            "same_level": f((a.values == b.values).mean()) if len(both) else None,
            "changed": int((a.values != b.values).sum()),
            "within_one": f((np.abs(a.values - b.values) <= 1).mean()) if len(both) else None,
            "mean_shift": f((b.values - a.values).mean()) if len(both) else None,
            "weighted_kappa": f(A.weighted_kappa(a, b)) if len(both) > 1 else None,
            "same_initial_level": f((ini["level_init_1"] == ini["level_init_2"]).mean()) if len(ini) else None,
            "same_text_initial": f(txt.astype(bool).mean()) if len(txt) else None,
            "same_confidence": f((conf["conf_init_1"] == conf["conf_init_2"]).mean()) if len(conf) else None,
            "same_reassessments": f((re_["reassess_1"] == re_["reassess_2"]).mean()) if len(re_) else None}


def noise_floor_context(df: pd.DataFrame) -> dict:
    """Inside the main run, for the same plans and models: M3 vs M4 first answers (identical prompts) and A vs B."""
    if df.empty:
        return {}
    plans, mids = set(df["plan"]), set(df["model_id"])
    plan_no = dict(zip(*pd.read_csv(ROOT / "outputs" / "manifests" / "sample_manifest.csv")[["dbn", "selection_order"]]
                        .values.T))
    recs = [r for r in R3.load_store(MAIN_STORE) if plan_no.get(r["dbn"]) in plans and r["model_id"] in mids]
    key = lambda r: (r["dbn"], r["element_id"], r["priority_id"], r["model_id"])
    ini = {(key(r), r["method"], r["sequence"]): _lvl(r.get("initial")) for r in recs}
    fin = {(key(r), r["method"], r["sequence"]): (r.get("final") or {}).get("level")
           for r in recs if r.get("status") == "COMPLETED_VALID"}
    m34 = [(ini[(k, "M3", q)], ini[(k, "M4", q)]) for (k, m, q) in ini if m == "M3" and (k, "M4", q) in ini
           and ini[(k, "M3", q)] and ini[(k, "M4", q)]]
    ab = [(fin[(k, m, "A")], fin[(k, m, "B")]) for (k, m, q) in fin if q == "A" and (k, m, "B") in fin]
    rate = lambda xs: round(float(np.mean([x != y for x, y in xs])), 4) if xs else None
    return {"m3_m4_first_answer_pairs": len(m34), "m3_m4_first_answer_changed": rate(m34),
            "a_b_pairs": len(ab), "a_b_changed": rate(ab)}


def report(log=print) -> dict:
    df = pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    if df.empty:
        summ = {"version": RETEST_VERSION, "pairs": 0, "status": "no retest ratings yet"}
        write_json(OUT / "retest_summary.json", summ)
        return summ
    df.to_csv(OUT / "retest_pairs.csv.gz", index=False)
    summ = {"version": RETEST_VERSION, "run_label": RUN_LABEL, "plans": sorted(int(p) for p in df["plan"].unique()),
            "models": sorted(df["model_id"].unique()), "overall": _stats(df),
            "identical_inputs": {"prompt": float(df["same_prompt"].mean()), "packet": float(df["same_packet"].mean())},
            "by_model": {m: {"wave": int(g["wave"].iloc[0]), **_stats(g)} for m, g in df.groupby("model_id")},
            "by_condition": {c: _stats(g) for c, g in df.groupby("condition")},
            "by_model_condition": {f"{m}|{c}": _stats(g) for (m, c), g in df.groupby(["model_id", "condition"])},
            "context": noise_floor_context(df),
            "concurrency": {"original_mean_inflight": _mean(df["inflight_1"]), "retest_mean_inflight": _mean(df["inflight_2"])},
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_json(OUT / "retest_summary.json", summ)
    (OUT / "retest_report.md").write_text(_markdown(summ), encoding="utf-8")
    o = summ["overall"]
    log(f"retest report: {o['pairs']} pairs, same level {o['same_level']}, same first text {o['same_text_initial']}")
    return summ


def _mean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(s.mean()), 2) if len(s) else None


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def _markdown(s: dict) -> str:
    o, c = s["overall"], s.get("context", {})
    L = ["# Test-retest side pilot (outside the main analysis set)", "",
         f"Plans {', '.join(map(str, s['plans']))} (selection order), every focus unit, all 8 conditions, asked a second "
         "time with the same protocol, prompts, evidence, model digests, decoding options and seeds.", "",
         f"- Rating pairs: {o['pairs']} ({o['both_scored']} scored both times)",
         f"- Same level both times: {_pct(o['same_level'])} ({o['changed']} changed); within one level: {_pct(o['within_one'])}",
         f"- Weighted kappa: {o['weighted_kappa']}; mean shift (second minus first): {o['mean_shift']}",
         f"- Same first answer, character for character: {_pct(o['same_text_initial'])}",
         f"- Same status: {_pct(o['same_status'])}; same confidence (M3/M4): {_pct(o['same_confidence'])}; "
         f"same number of reassessments (M3/M4): {_pct(o['same_reassessments'])}",
         f"- Identical inputs checked: prompts {_pct(s['identical_inputs']['prompt'])}, evidence {_pct(s['identical_inputs']['packet'])}",
         f"- Requests in flight per model when asked (mean): original {s['concurrency']['original_mean_inflight']}, "
         f"retest {s['concurrency']['retest_mean_inflight']}", ""]
    if c:
        L += [f"Context from the main run, same plans and models: M3 vs M4 first answers (identical prompts) changed in "
              f"{_pct(c['m3_m4_first_answer_changed'])} of {c['m3_m4_first_answer_pairs']} pairs; "
              f"score-first vs explanation-first changed in {_pct(c['a_b_changed'])} of {c['a_b_pairs']} pairs.", ""]
    L += ["## By model", "", "| Model | Wave | Pairs | Same level | Same first text | Weighted kappa | Mean shift |",
          "|---|---|---|---|---|---|---|"]
    for m, v in s["by_model"].items():
        L.append(f"| {m} | {v['wave']} | {v['pairs']} | {_pct(v['same_level'])} | {_pct(v['same_text_initial'])} | "
                 f"{v['weighted_kappa']} | {v['mean_shift']} |")
    L += ["", "## By way of asking", "", "| Condition | Pairs | Same level | Same first text | Weighted kappa |",
          "|---|---|---|---|---|"]
    for k, v in s["by_condition"].items():
        L.append(f"| {k} | {v['pairs']} | {_pct(v['same_level'])} | {_pct(v['same_text_initial'])} | {v['weighted_kappa']} |")
    return "\n".join(L) + "\n"


def planned_counts(n_plans: int = RETEST_PLANS) -> dict:
    """Planned retest ratings per model (from the stored unit list; no extraction needed)."""
    setup = _setup()
    units = pd.read_csv(ROOT / "outputs" / "manifests" / "evaluation_units.csv")
    man = pd.read_csv(ROOT / "outputs" / "manifests" / "sample_manifest.csv").sort_values("selection_order").head(n_plans)
    u = units[units["dbn"].isin(man["dbn"]) & (units["applicability"] == "APPLICABLE")
              & units["element_id"].isin([s["element_id"] for s in setup["sections"]])
              & units["priority_id"].isin(setup["priorities"])]
    return {"units": int(len(u)), "per_model": int(len(u) * len(CONDITIONS)), "models": len(setup["models"]),
            "total": int(len(u) * len(CONDITIONS) * len(setup["models"]))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="rebuild the comparison report")
    ap.add_argument("--check", action="store_true", help="check that prompts and evidence equal the originals")
    a = ap.parse_args()
    if a.check:
        P = prepare()
        st = make_study(P, print)
        ts = st.eval_tasks(P["dbns"], [m["model_id"] for m in P["models"]], ["M1", "M2", "M3", "M4"], ["A", "B"],
                           unit_filter=P["flt"])
        o = originals()
        print({"tasks": len(ts), "with_original": sum(t["eval_id"] in o for t in ts), **check_identical(st, ts, o),
               "planned": planned_counts()})
    else:
        print(json.dumps(report(), indent=1)[:3000])
