"""Breadth check: the 25-plan sample, one condition (M2 detailed rubric, sequence A), four representative rubric units
per plan, all Wave 1 models. Answers "do the models agree across many plans, and which elements score low or high?"
It does not test rubric wording, response order or reassessment (those stay pilot-only).

Evaluation keys are identical to the production keys for the same condition (same experiment version and protocol),
but they are stored separately in outputs/breadth/ so the pilot-based reports of this cycle are not mixed with them.

Run:      .venv/bin/python -m utils.breadth_run --deadline-min 30
Analyse:  .venv/bin/python -m utils.breadth_run --analyse-only
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from .common import Logger, read_json, write_json, now_iso
from .extraction import extract_cached, mark_template
from .model_runner import Study, build_packets, plan_units
from .rubric import parse_detailed_rubric, parse_original_rubric

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "breadth"
VERSION = "run002-v2"
UNITS = {("E02", "P1"), ("E05", "P1"), ("E10", "ATT"), ("E12", None)}   # same representative set as the production smoke test
UNIT_LABEL = {"E02": "E02 root causes (priority 1)", "E05": "E05 (priority 1)", "E10": "E10 (attendance)", "E12": "E12 (plan-wide)"}


def _flt(u: dict) -> bool:
    return (u["element_id"], u["priority_id"]) in UNITS


def prepare(n_plans: int = 25):
    man = pd.read_csv(ROOT / "outputs/manifests/sample_manifest.csv", dtype=str)
    man["selection_order"] = man["selection_order"].astype(int)
    sel = man[man["in_sample_025"] == "True"].sort_values("selection_order").head(n_plans)
    proto = read_json(ROOT / f"config/frozen_protocol_{VERSION}.json")
    template = read_json(ROOT / "outputs/extracted_content/template_set.json")
    orig = parse_original_rubric(ROOT / "original_rubric.pdf")
    det = parse_detailed_rubric(ROOT / "detailed_rubric.xlsx")
    with ProcessPoolExecutor(6) as ex:
        docs = list(ex.map(extract_cached, sel["copied_path_sample_025"], [ROOT / "outputs/extracted_content"] * len(sel),
                           sel["dbn"]))
    D, U, PK = {}, {}, {}
    for d in docs:
        mark_template(d, template)
        units = plan_units(d)
        D[d["dbn"]], U[d["dbn"]] = d, units
        PK[d["dbn"]] = build_packets(d, [u for u in units if _flt(u)], orig, det, proto["budget_policy"])
    return {"docs": D, "units": U, "packets": PK, "proto": proto, "orig": orig, "det": det, "dbns": list(sel["dbn"])}


def run(n_plans: int = 25, deadline_min: float | None = None, slots: int = 4, only_models: list[str] | None = None) -> dict:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    log = Logger(OUT / "breadth.log")
    P = prepare(n_plans)
    cfg = read_json(ROOT / "config/experiment_config.json")
    reg = read_json(ROOT / "outputs/manifests/model_registry_resolved.json")["models"]
    models = [m for m in reg if m.get("wave") == 1 and m.get("available", True)]
    if only_models:                               # top-up run for a slower model; other models' records are reused
        models = [m for m in models if m["model_id"] in only_models]
    mids = [m["model_id"] for m in models]
    scfg = {"OLLAMA_URL": cfg["OLLAMA_URL"], "EXPERIMENT_VERSION": VERSION,
            "MAX_TECHNICAL_RETRIES": cfg["MAX_TECHNICAL_RETRIES"], "REQUEST_TIMEOUT_S": cfg["REQUEST_TIMEOUT_S"],
            "CONFIDENCE_THRESHOLDS": cfg["CONFIDENCE_THRESHOLDS"], "MAX_REASSESSMENTS": cfg["MAX_REASSESSMENTS"],
            "MAX_FORMAT_REPAIRS": 1}
    st = Study(scfg, P["proto"], P["orig"], P["det"], models, P["docs"], P["units"], P["packets"], OUT / "store", log,
               run_label="breadth:25plans")
    if deadline_min:
        st.deadline = time.time() + deadline_min * 60
    tasks = st.eval_tasks(P["dbns"], mids, ["M2"], ["A"], unit_filter=_flt)
    # unit-major order: every model rates a unit before the next unit starts, so a time-capped run keeps matched sets
    order = {d: i for i, d in enumerate(P["dbns"])}
    tasks.sort(key=lambda t: (order[t["unit"]["dbn"]], t["unit"]["element_id"]))
    log(f"breadth: {len(P['dbns'])} plans, {len(tasks)} tasks; models {mids}; M2 x A; units {sorted(map(str, UNITS))}")
    t0 = time.time()
    res = st.run_tasks(tasks, mids, max_workers=len(mids), slots=slots, progress_every=50)
    st.writer.flush()
    st.close()
    log(f"breadth finished in {(time.time() - t0) / 60:.1f} min; stopped by deadline: {res.get('stopped_by_deadline')}")
    write_json(OUT / "breadth_run.json", {"finished_at": now_iso(), "plans": P["dbns"], "n_tasks_planned": len(tasks),
                                          "minutes": round((time.time() - t0) / 60, 1),
                                          "stopped_by_deadline": res.get("stopped_by_deadline")})
    n_w1 = sum(1 for m in reg if m.get("wave") == 1 and m.get("available", True))
    return analyse(len({t["unit"]["unit_id"] for t in tasks}) * n_w1)   # planned = units x all Wave 1 models


def _boot_mean(x: pd.Series, by: pd.Series, B: int = 1000, seed: int = 42):
    """Mean with a school-clustered bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"x": x.values, "s": by.values}).groupby("s")["x"].agg(["sum", "count"])
    if len(g) < 2:
        return float(x.mean()), None, None
    idx = rng.integers(0, len(g), size=(B, len(g)))
    sums, cnts = g["sum"].values[idx].sum(1), g["count"].values[idx].sum(1)
    bs = sums / cnts
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(n_planned: int | None = None) -> dict:
    ev, _ = A.load_records(OUT / "store")
    d = A.evals_table(ev)
    if d.empty:
        return {}
    d.to_csv(OUT / "breadth_evaluations.csv", index=False)
    s = d[d["scored"]].copy()
    s["unit_key"] = s["unit"]
    # agreement among the four models on the same unit
    s = s[(s["method"] == "M2") & (s["sequence"] == "A")]           # the breadth condition only: one rating per unit x model
    w = s.pivot_table(index="unit_key", columns="model_id", values="final_level", aggfunc="first")
    full = w.dropna()
    alpha = A.kripp_alpha_ordinal(w.T.values)
    pairs = []
    ms = list(w.columns)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            x = w[[ms[i], ms[j]]].dropna()
            if len(x):
                pairs.append({"model_a": ms[i], "model_b": ms[j], "n_units": len(x),
                              "exact": float((x[ms[i]] == x[ms[j]]).mean()),
                              "within_one": float(((x[ms[i]] - x[ms[j]]).abs() <= 1).mean())})
    pairs = pd.DataFrame(pairs)
    all_same = float((full.nunique(axis=1) == 1).mean()) if len(full) else None
    spread = float((full.max(axis=1) - full.min(axis=1)).mean()) if len(full) else None
    # element means (pooled over models), school-clustered CI
    el = []
    for e, g in s.groupby("element_id"):
        m, lo, hi = _boot_mean(g["final_level"], g["dbn"])
        el.append({"element_id": e, "label": UNIT_LABEL.get(e, e), "n": len(g), "plans": g["dbn"].nunique(),
                   "mean_level": m, "ci_low": lo, "ci_high": hi,
                   **{f"share_level_{k}": float((g["final_level"] == k).mean()) for k in (1, 2, 3, 4)}})
    el = pd.DataFrame(el).sort_values("mean_level")
    bym = s.groupby("model_id").agg(n=("final_level", "size"), mean_level=("final_level", "mean"),
                                    level_1_share=("final_level", lambda x: (x == 1).mean()),
                                    band_consistency=("band_ok", "mean"),
                                    quote_verified=("quote_verified_rate", "mean")).reset_index()
    uns = A.nonscored_breakdown(d, ("model_id",))
    summ = {"generated_at": now_iso(), "version": VERSION, "condition": "M2 (detailed rubric), sequence A (score first)",
            "units_rated": sorted(UNIT_LABEL[e] for e in s["element_id"].unique()),
            "n_planned": n_planned, "n_evaluations": int(len(d)), "n_scored": int(d["scored"].sum()),
            "n_plans": int(d["dbn"].nunique()), "n_units": int(d["unit"].nunique()),
            "units_rated_by_all_models": int(len(full)),
            "kripp_alpha_ordinal": alpha, "share_units_all_models_same_level": all_same,
            "mean_level_range_across_models": spread,
            "pairwise_exact_mean": float(pairs["exact"].mean()) if len(pairs) else None,
            "pairwise_within_one_mean": float(pairs["within_one"].mean()) if len(pairs) else None,
            "quote_verified_rate": float(s["quote_verified_rate"].mean()),
            "band_consistency": float(s["band_ok"].mean()),
            "unscored_summaries": [r["summary"] for r in uns.to_dict("records")] if "summary" in uns else [],
            "elements": el.round(3).to_dict("records"), "by_model": bym.round(3).to_dict("records"),
            "pairwise": pairs.round(3).to_dict("records")}
    write_json(OUT / "breadth_summary.json", summ)
    with pd.ExcelWriter(OUT / "breadth_results.xlsx") as xw:
        pd.DataFrame([{k: v for k, v in summ.items() if not isinstance(v, (list, dict))}]).T.rename(columns={0: "value"}) \
            .to_excel(xw, sheet_name="Summary")
        el.round(3).to_excel(xw, sheet_name="Elements", index=False)
        bym.round(3).to_excel(xw, sheet_name="By_Model", index=False)
        pairs.round(3).to_excel(xw, sheet_name="Model_Pairs", index=False)
        uns.to_excel(xw, sheet_name="Unscored_By_Model", index=False)
        w.reset_index().to_excel(xw, sheet_name="Levels_Unit_x_Model", index=False)
    _figures(el, w)
    return summ


def _figures(el: pd.DataFrame, w: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figd = OUT / "figures"
    figd.mkdir(exist_ok=True)
    cols = ["#d4e4f7", "#84b9f3", "#338ced", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    left = np.zeros(len(el))
    for k, c in zip((1, 2, 3, 4), cols):
        v = el[f"share_level_{k}"].values
        ax.barh(el["label"], v, left=left, color=c, edgecolor="white", linewidth=1.5, label=f"Level {k}")
        left += v
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of ratings (4 models x plans)")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(figd / f"breadth_levels_by_element.{ext}", dpi=200)
    plt.close(fig)
    if w.shape[1] > 1:
        ms = list(w.columns)
        M = np.full((len(ms), len(ms)), np.nan)
        for i, a in enumerate(ms):
            for j, b in enumerate(ms):
                if i == j:
                    M[i, j] = 1.0
                    continue
                x = w[[a, b]].dropna()
                M[i, j] = (x[a] == x[b]).mean() if len(x) else np.nan
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(ms)), ms, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(ms)), ms, fontsize=8)
        for i in range(len(ms)):
            for j in range(len(ms)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if M[i, j] > 0.6 else "#1a1a1a")
        ax.set_title("Same level assigned (share of units)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(figd / f"breadth_model_agreement.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=int, default=25)
    ap.add_argument("--deadline-min", type=float, default=None)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    if a.prepare_only:
        P = prepare(a.plans)
        n = sum(sum(1 for u in P["units"][d] if _flt(u) and u["applicability"] == "APPLICABLE") for d in P["dbns"])
        print(f"{len(P['dbns'])} plans; {n} applicable units; {n * 4} tasks (4 models x M2 x A)")
    else:
        r = analyse() if a.analyse_only else run(a.plans, a.deadline_min, a.slots, a.models)
        print(json.dumps({k: v for k, v in r.items() if not isinstance(v, (list, dict))}, indent=1, default=str))
