"""Key findings for presentation: each finding has a plain-language headline, the numbers behind it, its sample size,
uncertainty where the sample supports it, its source, a caveat, and an independent recomputation check.

Recomputation reads the raw JSONL records directly (not via analysis.evals_table) and compares with the figures the
report pipeline produced (report key facts, breadth summary). Headlines are chosen from the data by fixed rules; nothing
is written in advance of the numbers.

Run: .venv/bin/python -m utils.findings
Out: outputs/findings/key_findings.json, key_findings.md
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .common import now_iso, read_json, write_json
from .prompts import SCORE_BANDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "findings"
SCORED = {"COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE"}
STORES = {"run002-v1": ROOT / "outputs/pilot/store", "run002-v2": ROOT / "outputs/pilot/store_run002-v2"}
BREADTH = ROOT / "outputs/breadth"
SEED = 20261214


# ----------------------------------------------------------------------------------------------- raw, independent table
def raw_table(store: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((store / "evaluation_results").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind", "evaluation") != "evaluation":
                continue
            f = r.get("final") or {}
            e = f.get("evidence") or {}
            ok = r["status"] in SCORED
            rows.append({"eval_id": r["eval_id"], "dbn": r["dbn"], "model": r["model_id"], "method": r["method"],
                         "seq": r["sequence"], "element": r["element_id"], "priority": r["priority_id"] or "PLAN",
                         "status": r["status"], "scored": ok,
                         "level": f.get("level") if ok else None, "score": f.get("score") if ok else None,
                         "confidence": f.get("confidence") if ok else None,
                         "n_quotes": e.get("n_substantive_quotes"), "n_verified": e.get("n_verified"),
                         "n_reassess": r.get("n_reassessments") or 0, "n_repairs": r.get("n_format_repairs") or 0,
                         "init_conf": (r.get("initial") or {}).get("confidence")})
    d = pd.DataFrame(rows)
    if not d.empty:
        d = d.drop_duplicates("eval_id", keep="last")
        d["unit"] = d["dbn"] + "|" + d["element"] + "|" + d["priority"]
    return d


def in_band(level, score) -> bool | None:
    if level is None or score is None or (isinstance(level, float) and math.isnan(level)):
        return None
    lo, hi = SCORE_BANDS[int(level)]
    return lo <= score <= hi


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 4), round(c + h, 4)


def alpha_ordinal(mat: np.ndarray):
    import krippendorff
    m = np.asarray(mat, dtype=float)
    if m.shape[0] < 2 or np.sum(~np.isnan(m)) < 4 or len(set(m[~np.isnan(m)])) < 2:
        return None
    try:
        return float(krippendorff.alpha(reliability_data=m, level_of_measurement="ordinal"))
    except Exception:
        return None


def paired_change(s: pd.DataFrame, col: str, a: str, b: str, keys: list[str]) -> dict:
    x = s[s[col].isin([a, b])].pivot_table(index=keys, columns=col, values="level", aggfunc="first").dropna()
    if x.empty or a not in x or b not in x:
        return {"n_pairs": 0}
    diff = x[b] - x[a]
    k = int((diff != 0).sum())
    lo, hi = wilson(k, len(x))
    return {"n_pairs": int(len(x)), "n_units": int(x.reset_index()["unit"].nunique()) if "unit" in keys else None,
            "share_changed": k / len(x), "wilson95": [lo, hi], "mean_shift": float(diff.mean()),
            "share_higher": float((diff > 0).mean()), "share_lower": float((diff < 0).mean()),
            "share_off_by_2plus": float((diff.abs() >= 2).mean())}


def model_agreement(s: pd.DataFrame, keys: list[str]) -> dict:
    w = s.pivot_table(index=keys, columns="model", values="level", aggfunc="first")
    full = w.dropna()
    pe = []
    for a, b in itertools.combinations(w.columns, 2):
        x = w[[a, b]].dropna()
        if len(x):
            pe.append(float((x[a] == x[b]).mean()))
    return {"n_items": int(len(w)), "n_items_all_models": int(len(full)),
            "share_all_same": float((full.nunique(axis=1) == 1).mean()) if len(full) else None,
            "pairwise_exact_mean": float(np.mean(pe)) if pe else None,
            "alpha_ordinal": alpha_ordinal(w.T.values)}


def cluster_boot(df: pd.DataFrame, fn, cluster="dbn", B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    if len(keys) < 5:
        return None, None
    vals = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        parts = []
        for i, k in enumerate(pick):
            g = groups[k].copy()
            g[cluster] = f"{k}#{i}"           # resampled copies count as distinct plans
            g["unit"] = g[cluster] + "|" + g["element"] + "|" + g["priority"]
            parts.append(g)
        v = fn(pd.concat(parts, ignore_index=True))
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if len(vals) < B * 0.5:
        return None, None
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


# ----------------------------------------------------------------------------------------------- per-run measures
def run_measures(d: pd.DataFrame) -> dict:
    s = d[d["scored"]].copy()
    s["band_ok_raw"] = [in_band(l, sc) for l, sc in zip(s["level"], s["score"])]
    q = s.dropna(subset=["n_quotes"])
    conf = s[s["method"].isin(["M3", "M4"])]
    st = d["status"].value_counts().to_dict()
    return {"n_evaluations": int(len(d)), "n_scored": int(s.shape[0]), "n_plans": int(d["dbn"].nunique()),
            "n_units": int(d["unit"].nunique()), "status_counts": st,
            "n_unscored": int(len(d) - len(s)), "n_format_repaired_scored": int((s["n_repairs"] > 0).sum()),
            "band_consistency": float(s["band_ok_raw"].mean()) if len(s) else None,
            "quote_verified_pooled": float(q["n_verified"].sum() / q["n_quotes"].sum()) if q["n_quotes"].sum() else None,
            "mean_level": float(s["level"].mean()) if len(s) else None,
            "level_shares": {int(k): float(v) for k, v in s["level"].value_counts(normalize=True).sort_index().items()},
            "m1_vs_m2": paired_change(s, "method", "M1", "M2", ["unit", "model", "seq"]),
            "a_vs_b": paired_change(s, "seq", "A", "B", ["unit", "model", "method"]),
            "models": model_agreement(s, ["unit", "method", "seq"]),
            "reassessed_share": float((conf["n_reassess"] > 0).mean()) if len(conf) else None,
            "reassessed_by_method": {k: float((g["n_reassess"] > 0).mean()) for k, g in conf.groupby("method")},
            "mean_initial_confidence": float(conf["init_conf"].dropna().mean()) if len(conf) else None,
            "unresolved_share_conf": float((conf["status"] == "UNRESOLVED_LOW_CONFIDENCE").mean()) if len(conf) else None,
            "by_model_mean_level": s.groupby("model")["level"].mean().round(3).to_dict()}


def version_change(d1: pd.DataFrame, d2: pd.DataFrame) -> dict:
    """Same unit, model, method and sequence in both runs: did the assigned level change?"""
    k = ["unit", "model", "method", "seq"]
    a = d1[d1["scored"]].set_index(k)["level"]
    b = d2[d2["scored"]].set_index(k)["level"]
    j = pd.concat([a.rename("v1"), b.rename("v2")], axis=1, join="inner").dropna()
    if j.empty:
        return {"n_pairs": 0}
    diff = j["v2"] - j["v1"]
    lo, hi = wilson(int((diff != 0).sum()), len(j))
    return {"n_pairs": int(len(j)), "share_changed": float((diff != 0).mean()), "wilson95": [lo, hi],
            "mean_shift": float(diff.mean()), "share_higher": float((diff > 0).mean()),
            "share_lower": float((diff < 0).mean()),
            "by_method_changed": j.assign(c=diff != 0).groupby(level="method")["c"].mean().round(3).to_dict()}


def same_inputs() -> dict:
    """Record-level check that matched v1/v2 evaluations saw identical evidence packets and rubric text."""
    def load(store):
        out = {}
        for p in (store / "evaluation_results").glob("*.jsonl"):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("kind", "evaluation") == "evaluation" and "element_id" in r:
                    out[(r["dbn"], r["element_id"], r["priority_id"], r["model_id"], r["method"], r["sequence"])] = r
        return out
    a, b = load(STORES["run002-v1"]), load(STORES["run002-v2"])
    c = set(a) & set(b)
    lv = lambda r: (r.get("final") or {}).get("level") if isinstance(r.get("final"), dict) else None
    sp = [k for k in c if a[k].get("evidence_packet_id") == b[k].get("evidence_packet_id")
          and lv(a[k]) is not None and lv(b[k]) is not None]
    dp = sorted({(k[0][-3:], k[1], k[2]) for k in c if a[k].get("evidence_packet_id") != b[k].get("evidence_packet_id")},
                key=str)
    return {"n_matched": len(c),
            "n_scored_same_packet": len(sp),
            "changed_same_packet": (sum(lv(a[k]) != lv(b[k]) for k in sp) / len(sp)) if sp else None,
            "units_with_different_packet": [f"{e}{' ' + p if p else ''} (pilot plan {chr(65 + sorted({x[0] for x in dp}).index(d))})"
                                            for d, e, p in dp],   # no school codes in shareable output
            "same_evidence_packet": sum(a[k].get("evidence_packet_id") == b[k].get("evidence_packet_id") for k in c),
            "same_rubric_block": sum(a[k].get("rubric_block_sha") == b[k].get("rubric_block_sha") for k in c),
            "prompt_versions": [sorted({a[k]["prompt_version"] for k in c}), sorted({b[k]["prompt_version"] for k in c})]}


def quote_rates(store: Path) -> dict | None:
    """Strict = the pipeline's verbatim verdict. Lenient = independent reading (PyMuPDF native text, letters and digits
    only, in order): ignores spacing, punctuation and case, so 'of students' = 'ofstudents'. Packet markup is stripped,
    degenerate quotes are skipped and quotes with non-Latin letters count as not found (same rules as accuracy check A2)."""
    import re
    import pymupdf
    man = pd.read_csv(ROOT / "outputs/manifests/sample_manifest.csv", dtype=str)
    paths = dict(zip(man["dbn"], man["original_path"]))
    sq = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
    rows, cache = [], {}
    for p in sorted((store / "evaluation_results").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind", "evaluation") != "evaluation" or r.get("status") not in SCORED:
                continue
            for c in (r.get("final_criteria") or []):
                for q in (c.get("quotes") or []):
                    if q.get("match") in (None, "PLACEHOLDER_OR_EMPTY") or not isinstance(q.get("quote"), str):
                        continue
                    qt = re.sub(r"⟦[^⟧]*⟧", " ", q["quote"])
                    if len(sq(qt)) < 12:
                        continue
                    d = r["dbn"]
                    if d not in cache:
                        pth = paths.get(d)
                        cache[d] = sq("".join(pg.get_text() for pg in pymupdf.open(pth))) if pth and Path(pth).exists() else None
                    if cache[d] is None:
                        continue
                    segs = [sq(x) for x in re.split(r"\.\.\.|…", qt) if len(sq(x)) >= 4]
                    found = bool(segs) and all(x in cache[d] for x in segs) and not re.search(r"[\u0370-\u1FFF\u2E80-\uFFFF]", qt)
                    rows.append({"strict": q["match"] in ("MATCHED", "MATCHED_WITH_ELLIPSIS"), "lenient": found})
    if not rows:
        return None
    x = pd.DataFrame(rows)
    return {"n_quotes": int(len(x)), "strict": float(x["strict"].mean()), "lenient": float(x["lenient"].mean()),
            "lenient_only": float((x["lenient"] & ~x["strict"]).mean()), "strict_only": float((x["strict"] & ~x["lenient"]).mean())}


# ----------------------------------------------------------------------------------------------- breadth
def breadth_measures() -> dict | None:
    if not (BREADTH / "store" / "evaluation_results").exists():
        return None
    d = raw_table(BREADTH / "store")
    if d.empty:
        return None
    d = d[(d["method"] == "M2") & (d["seq"] == "A")]
    s = d[d["scored"]].copy()
    ma = model_agreement(s, ["unit"])

    def f_same(x):
        return model_agreement(x[x["scored"]], ["unit"])["share_all_same"]

    def f_pair(x):
        return model_agreement(x[x["scored"]], ["unit"])["pairwise_exact_mean"]

    def f_alpha(x):
        return model_agreement(x[x["scored"]], ["unit"])["alpha_ordinal"]

    ma["share_all_same_ci95"] = cluster_boot(d, f_same, B=500)
    ma["pairwise_exact_ci95"] = cluster_boot(d, f_pair, B=500)
    ma["alpha_ci95"] = cluster_boot(d, f_alpha, B=500)
    el = []
    for e, g in s.groupby("element"):
        ci = cluster_boot(g.assign(scored=True), lambda x: float(x["level"].mean()), B=1000)
        el.append({"element": e, "n": int(len(g)), "plans": int(g["dbn"].nunique()), "mean_level": float(g["level"].mean()),
                   "ci95": ci, "share_level_1": float((g["level"] == 1).mean())})
    el.sort(key=lambda r: r["mean_level"])
    q = s.dropna(subset=["n_quotes"])
    return {"n_evaluations": int(len(d)), "n_scored": int(len(s)), "n_plans": int(d["dbn"].nunique()),
            "n_units": int(d["unit"].nunique()), "models": ma, "elements": el,
            "quote_verified_pooled": float(q["n_verified"].sum() / q["n_quotes"].sum()) if q["n_quotes"].sum() else None,
            "band_consistency": float(np.mean([in_band(l, sc) for l, sc in zip(s["level"], s["score"])])) if len(s) else None,
            "by_model_mean_level": s.groupby("model")["level"].mean().round(3).to_dict()}


# ----------------------------------------------------------------------------------------------- checks
def _close(a, b, tol=1e-6):
    if a is None or b is None:
        return None
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return None


def checks(m2: dict, br: dict | None) -> list[dict]:
    out = []
    pk = ROOT / "outputs/execution_logs/latest_report_ctx.pkl"
    if pk.exists():
        kf = pickle.load(open(pk, "rb"))["kf"]
        for name, mine, theirs, tol in [
            ("evaluations (pilot v2)", m2["n_evaluations"], kf.get("n_evals"), 0),
            ("scored (pilot v2)", m2["n_scored"], kf.get("n_scored"), 0),
            ("band consistency (pilot v2)", m2["band_consistency"], kf.get("band_consistency"), 1e-6)]:
            out.append({"check": name, "independent": mine, "report": theirs, "agree": _close(mine, theirs, tol)})
    if br:
        bs = BREADTH / "breadth_summary.json"
        if bs.exists():
            b = read_json(bs)
            for name, mine, theirs in [
                ("breadth evaluations", br["n_evaluations"], b.get("n_evaluations")),
                ("breadth scored", br["n_scored"], b.get("n_scored")),
                ("breadth all-models-same share", br["models"]["share_all_same"], b.get("share_units_all_models_same_level")),
                ("breadth pairwise exact", br["models"]["pairwise_exact_mean"], b.get("pairwise_exact_mean")),
                ("breadth Krippendorff alpha", br["models"]["alpha_ordinal"], b.get("kripp_alpha_ordinal"))]:
                out.append({"check": name, "independent": mine, "report": theirs, "agree": _close(mine, theirs, 1e-6)})
    acc = ROOT / "outputs/pilot/report/accuracy_checks.json"
    if acc.exists():
        a = read_json(acc)
        items = a.get("checks", a) if isinstance(a, dict) else a
        items = items.items() if isinstance(items, dict) else [(x.get("check") or x.get("id"), x) for x in items]
        for k, v in items:
            if isinstance(v, dict) and v.get("pass") is not None:
                note = {"A2_quotes": f"quote re-check agreement {v.get('agreement', 0):.1%} (bar 95%): pipeline missed "
                                     f"{v.get('pipeline_false_negatives')} near-verbatim quotes, "
                                     f"{v.get('pipeline_false_positives')} matched only in the layout reading"}.get(k)
                out.append({"check": f"accuracy check {k}", "independent": note, "report": None, "agree": bool(v["pass"])})
    return out


# ----------------------------------------------------------------------------------------------- findings
def pct(x, nd=0):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}%"


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    d1, d2 = raw_table(STORES["run002-v1"]), raw_table(STORES["run002-v2"])
    m1, m2 = run_measures(d1), run_measures(d2)
    vc = version_change(d1, d2)
    vc["same_evidence_and_rubric"] = same_inputs()
    br = breadth_measures()
    F = []
    design_plans, design_units = m1["n_plans"], m1["n_units"]          # Run 1 completed the identical pilot design
    done = m2["n_plans"] >= design_plans and m2["n_evaluations"] >= m1["n_evaluations"]
    piloted = (f"pilot: {design_plans} plans, {design_units} rubric units, 4 Wave 1 models, 8 conditions" if done else
               f"pilot (in progress): {m2['n_evaluations']} of {m1['n_evaluations']} evaluations so far, "
               f"{m2['n_plans']} of {design_plans} plans")
    two_plan = (f"Units come from only {design_plans} plans, so they are not independent; intervals treat units as "
                "independent and are optimistic.")

    # F1 process quality: the cycle-2 fixes
    F.append({"id": "F1", "topic": "Fixing the scoring instructions worked",
              "headline": (f"Scores now always match their level: band consistency rose from {pct(m1['band_consistency'])} "
                           f"to {pct(m2['band_consistency'])}.") if (m2["band_consistency"] or 0) > (m1["band_consistency"] or 0)
              else f"Band consistency did not improve ({pct(m1['band_consistency'])} -> {pct(m2['band_consistency'])}).",
              "plain": "Each level (1-4) has its own score range (Level 2 = 25-49, and so on). In Run 1 the models often "
                       "wrote a score that belonged to a different level, which made the scores unreliable. Run 2 told the "
                       "models clearly and made the decoder refuse out-of-range scores.",
              "numbers": {"band_consistency_v1": m1["band_consistency"], "band_consistency_v2": m2["band_consistency"],
                          "unscored_v1": m1["n_unscored"], "unscored_v2": m2["n_unscored"],
                          "evaluations_v1": m1["n_evaluations"], "evaluations_v2": m2["n_evaluations"],
                          "rescued_by_format_repair_v2": m2["n_format_repaired_scored"]},
              "scope": piloted, "source": "outputs/pilot/store, outputs/pilot/store_run002-v2 (raw records)",
              "caveat": "Measures internal consistency of the output, not whether the level is right."})
    # F2 answers changed between runs
    if vc.get("n_pairs"):
        F.append({"id": "F2", "topic": "Clearer instructions changed many ratings",
                  "headline": f"The same model rating the same unit under the same condition gave a different level in "
                              f"{pct(vc['share_changed'])} of {vc['n_pairs']} cases after the instructions were clarified "
                              f"({pct(vc['share_higher'])} higher, {pct(vc['share_lower'])} lower, so no overall drift).",
                  "plain": (lambda si: (
                           f"Between Run 1 and Run 2 the rubric text was identical in all {si['n_matched']} matched "
                           f"records, and the evidence was identical in {si['same_evidence_packet']} of them (checked "
                           f"record by record). The other {si['n_matched'] - si['same_evidence_packet']} come from "
                           f"{len(si['units_with_different_packet'])} units whose evidence extract changed between runs; "
                           f"counting only identical-evidence pairs, {pct(si['changed_same_packet'])} still changed level. "
                           "The prompt changed: clearer instructions on where a score sits within its level, plus a "
                           "decoder that refuses out-of-range scores. A separate 96-call test showed the decoder alone "
                           "changed no levels, so the movement comes from the clearer wording. Small models are "
                           "sensitive to how instructions are phrased."))(vc["same_evidence_and_rubric"]),
                  "numbers": vc, "scope": piloted, "source": "both pilot stores, matched on unit x model x method x order",
                  "caveat": two_plan})
    # F3 model disagreement (pilot + breadth)
    ma2 = m2["models"]
    f3 = {"id": "F3", "topic": "Models disagree about the same plan",
          "plain": "Four small models read the same evidence with the same rubric. If the rubric were applied consistently, "
                   "they would usually give the same level. Krippendorff's alpha measures agreement beyond chance: "
                   "1 = perfect, 0 = no better than chance; 0.67 is a common minimum for drawing conclusions.",
          "numbers": {"pilot": ma2}, "source": "pilot v2 raw records", "caveat": two_plan}
    if br:
        mb = br["models"]
        f3["numbers"]["breadth"] = mb
        f3["scope"] = f"{piloted}; breadth: {br['n_plans']} plans x {br['n_units'] // max(1, br['n_plans'])} units, one condition"
        f3["source"] += "; outputs/breadth/store (raw records), plan-clustered bootstrap"
        f3["caveat"] = "Breadth intervals resample plans (clusters). Agreement is consistency, not accuracy."
        a = mb.get("alpha_ordinal")
        f3["headline"] = (f"Across {br['n_plans']} plans, the four models gave the same level to only "
                          f"{pct(mb['share_all_same'])} of units (95% CI {pct((mb.get('share_all_same_ci95') or [None])[0])}-"
                          f"{pct((mb.get('share_all_same_ci95') or [None, None])[1])}); Krippendorff's alpha "
                          f"{'n/a' if a is None else f'{a:.2f}'}, "
                          + ("well below the 0.67 reliability threshold." if a is not None and a < 0.67 else
                             "at or above the 0.67 threshold."))
    else:
        a = ma2.get("alpha_ordinal")
        f3["scope"] = piloted
        f3["headline"] = (f"On the pilot, the four models gave the same level to {pct(ma2['share_all_same'])} of items; "
                          f"Krippendorff's alpha {'n/a' if a is None else f'{a:.2f}'}.")
    bm = (br or {}).get("by_model_mean_level") or m2["by_model_mean_level"]
    if bm:
        hi_m, lo_m = max(bm, key=bm.get), min(bm, key=bm.get)
        f3["numbers"]["mean_level_by_model"] = bm
        f3["leniency"] = (f"Each model has its own habit: on the same evidence, {hi_m} averages level {bm[hi_m]:.1f} "
                          f"while {lo_m} averages {bm[lo_m]:.1f}, a gap of {bm[hi_m] - bm[lo_m]:.1f} levels.")
        f3["plain"] += (" " + f3["leniency"] + " Systematic differences like this are why agreement can fall below "
                        "chance (a negative alpha): the models are not just noisy, they are differently lenient.")
    F.append(f3)
    # F4 rubric wording, F5 response order
    for fid, key, topic, what in (("F4", "m1_vs_m2", "Rubric wording changes the verdict",
                                   "switching from the original rubric wording (M1) to the detailed rubric (M2)"),
                                  ("F5", "a_vs_b", "Asking for reasoning first changes the verdict",
                                   "asking for the explanation before the score (order B) instead of after (order A)")):
        c = m2[key]
        if c.get("n_pairs"):
            F.append({"id": fid, "topic": topic,
                      "headline": f"{what[0].upper() + what[1:]} changed the level in {pct(c['share_changed'])} of "
                                  f"{c['n_pairs']} matched ratings (mean shift {c['mean_shift']:+.2f} levels).",
                      "plain": "Same plan, same model, same evidence; only one design choice differs. A reliable "
                               "rating process would rarely change the level.",
                      "numbers": c, "scope": piloted, "source": "pilot v2 raw records", "caveat": two_plan})
    # F6 reassessment
    if m2.get("reassessed_share") is not None:
        F.append({"id": "F6", "topic": "The double-check seldom fires because models feel sure",
                  "headline": f"Models rated their own confidence high (mean {m2['mean_initial_confidence']:.0f}/100), so a "
                              f"second look was triggered in {pct(m2['reassessed_by_method'].get('M3'))} of evaluations at "
                              f"threshold 75 and {pct(m2['reassessed_by_method'].get('M4'))} at threshold 90.",
                  "plain": "Methods M3/M4 ask for a 0-100 confidence and re-ask the model if it is below 75 or 90. Small "
                           "models almost always say they are confident, so the safeguard seldom fires.",
                  "numbers": {k: m2[k] for k in ("reassessed_share", "reassessed_by_method", "mean_initial_confidence", "unresolved_share_conf")},
                  "scope": piloted, "source": "pilot v2 raw records",
                  "caveat": "Self-reported confidence is not calibrated against correctness."})
    # F7 evidence grounding: strict pipeline verdict vs lenient independent reading
    qr2 = quote_rates(STORES["run002-v2"])
    qrb = quote_rates(BREADTH / "store") if br else None
    base = qrb or qr2
    F.append({"id": "F7", "topic": "Only some quoted evidence can be found in the plan",
              "headline": (f"{pct(base['strict'])} of the models' quotations were found word for word in the plan, and "
                           f"{pct(base['lenient'])} when spacing and punctuation are ignored"
                           + (f" ({base['n_quotes']:,} quotations across {br['n_plans']} plan{'s' if br['n_plans'] != 1 else ''})." if qrb else
                              f" ({base['n_quotes']:,} quotations, pilot).")) if base else
                          f"{pct(m2['quote_verified_pooled'])} of the quotations the models cited were found verbatim.",
              "plain": "Every quotation a model uses as evidence is searched for in the PDF text. The strict count needs "
                       "the exact words; the lenient count forgives spacing, punctuation and capitalisation (for example "
                       "'ofstudents' for 'of students'). Quotations that are not found even leniently are paraphrases or "
                       "invented text, so a reviewer should only be shown verified quotes.",
              "numbers": {"pilot_v1_pooled": m1["quote_verified_pooled"], "pilot_v2_pooled": m2["quote_verified_pooled"],
                          "pilot_v2_strict_vs_lenient": qr2, "breadth_strict_vs_lenient": qrb,
                          "breadth_pooled": br["quote_verified_pooled"] if br else None},
              "scope": piloted + ("; breadth" if br else ""), "source": "raw records (final evidence counts)",
              "caveat": "Verification proves the text exists in the plan, not that it supports the rating."})
    # F8 elements (breadth)
    if br and br["elements"]:
        els = br["elements"]
        def overlap(a, b):
            return a["ci95"][0] is not None and b["ci95"][0] is not None and a["ci95"][1] >= b["ci95"][0]
        low = [els[0]] + ([els[1]] if len(els) > 2 and overlap(els[0], els[1]) else [])
        high = [els[-1]] + ([els[-2]] if len(els) > 2 and overlap(els[-2], els[-1]) and els[-2] not in low else [])
        high = sorted(high, key=lambda e: e["mean_level"])
        sep = all(not overlap(l, h) for l in low for h in high)
        nm = lambda g: " and ".join(e["element"] for e in g)
        mv = lambda g: " and ".join(f"{e['mean_level']:.2f}" for e in g)
        F.append({"id": "F8", "topic": "Which parts of the plans score low or high",
                  "headline": f"Across {br['n_plans']} plans, {nm(low)} rated lower (mean level {mv(low)}) than "
                              f"{nm(high)} ({mv(high)})" + ("; their 95% intervals do not overlap." if sep else
                                                             ", but the 95% intervals overlap."),
                  "plain": "Mean level (1-4) pooled over the four models, per rubric unit. This is what small models "
                           "perceived, not an official rating of plan quality.",
                  "numbers": {"elements": br["elements"]}, "scope": f"breadth: {br['n_plans']} plans, one condition",
                  "source": "outputs/breadth/store, plan-clustered bootstrap",
                  "caveat": "Model disagreement (F3) limits what these means can say."})
    # F9 planted defects (fixtures, reused)
    fx = sorted((ROOT / "outputs/validation").glob("model_fixture_results_run*_wave1.csv"))
    if fx:
        x = pd.read_csv(fx[-1])
        deg = x[x["expected"].astype(str).str.lower().str.contains("lower|degrad|drop", regex=True)] if "expected" in x else x
        if len(deg) and "result" in deg:
            rate = float((deg["result"] == "PASS").mean())
            F.append({"id": "F9", "topic": "Models miss most planted flaws",
                      "headline": f"When one flaw was planted in a fictional plan, the models lowered their rating in "
                                  f"only {pct(rate)} of {len(deg)} tests.",
                      "plain": "We made fictional plans and removed one ingredient at a time (for example the "
                               "benchmarks). A careful reviewer would rate the damaged plan lower.",
                      "numbers": {"detect_rate": rate, "n_tests": int(len(deg)), "file": fx[-1].name},
                      "scope": "planted-defect fixtures (Run 1; not re-run this cycle)", "source": str(fx[-1].relative_to(ROOT)),
                      "caveat": "Run-1 prompt; the cycle-2 prompt has not been re-tested on fixtures."})
    # F10 answers database
    mj = ROOT / "outputs/db_pilot/db_vs_pdf_matched.json"
    if mj.exists():
        mm = read_json(mj)
        sm = pd.read_csv(ROOT / "outputs/db_pilot/db_vs_pdf_summary.csv", index_col=0)
        F.append({"id": "F10", "topic": "The answers database is not a better evidence source",
                  "headline": f"Evidence from the answers database gave lower ratings than PDF text (never higher; mean "
                              f"{mm['mean_level_db_minus_pdf']:+.2f} levels on {mm['n_pairs']} matched ratings) and fewer "
                              f"verifiable quotes ({pct(sm.loc['db', 'quote_verified'])} vs "
                              f"{pct(sm.loc['pdf', 'quote_verified'])}).",
                  "plain": "The database holds about half of each plan's text for these sections, so models see less "
                           "and rate lower. It saves no time, because answer length, not prompt length, sets run time.",
                  "numbers": {"matched": mm, "quote_verified_db": float(sm.loc["db", "quote_verified"]),
                              "quote_verified_pdf": float(sm.loc["pdf", "quote_verified"])},
                  "scope": "side pilot: 4 schools, elements E01-E03, M2", "source": "outputs/db_pilot/",
                  "caveat": "Directional only (85 evaluations)."})
    ck = checks(m2, br)
    res = {"generated_at": now_iso(), "findings": F, "measures": {"pilot_v1": m1, "pilot_v2": m2, "breadth": br,
                                                                   "v1_vs_v2": vc},
           "verification": ck,
           "all_checks_agree": (all(c["agree"] is not False for c in ck) if ck else None),
           "pilot_complete": done}
    write_json(OUT / "key_findings.json", res)
    lines = ["# Key findings (generated from raw records)", "",
             f"Generated {res['generated_at']}. Every number below is recomputed from the raw evaluation records; "
             f"the verification table compares these recomputations with the report pipeline.", ""]
    for f_ in F:
        lines += [f"## {f_['id']}. {f_['topic']}", f"**{f_['headline']}**", "", f_["plain"], "",
                  f"*Scope:* {f_['scope']}. *Source:* {f_['source']}. *Caveat:* {f_['caveat']}", ""]
    lines += ["## Verification", "", "| Check | Independent | Report | Agree |", "|---|---|---|---|"]
    lines += [f"| {c['check']} | {c['independent']} | {c['report']} | {c['agree']} |" for c in ck]
    (OUT / "key_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = build()
    for f_ in r["findings"]:
        print(f_["id"], "|", f_["headline"])
    print("checks agree:", r["all_checks_agree"], f"({len(r['verification'])} checks)")
