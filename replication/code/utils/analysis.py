"""Canonical tables and comparative statistics.  Everything is computed on matched units with explicit denominators.

Definitions (see data dictionary):
* scored = structurally valid final evaluation (COMPLETED_VALID or UNRESOLVED_LOW_CONFIDENCE).
* unit = (dbn, element_id, priority_id or PLAN); condition = model x method x sequence.
* Agreement between conditions is not accuracy: there is no human reference in this study.
"""
from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import iter_jsonl_dir, read_jsonl

SCORED = {"COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE"}
ABSTAINED = "ABSTAINED_INSUFFICIENT_EVIDENCE"
FINALISED = SCORED | {"INVALID_RESPONSE", ABSTAINED}
OVERALL = {"E04", "E12"}


# ------------------------------------------------------------------------------------------ loading
def load_records(store: Path) -> tuple[list[dict], list[dict]]:
    recs = list(iter_jsonl_dir(Path(store) / "evaluation_results"))
    latest = {}
    for r in recs:  # latest record per eval_id wins (technical errors may be superseded on resume)
        latest[r["eval_id"]] = r
    ev = [r for r in latest.values() if r.get("kind") == "evaluation"]
    rc = [r for r in latest.values() if r.get("kind") == "root_cause"]
    return ev, rc


def evals_table(ev: list[dict]) -> pd.DataFrame:
    rows = []
    for r in ev:
        i, f = r.get("initial") or {}, r.get("final") or {}
        fe, ie = f.get("evidence") or {}, i.get("evidence") or {}
        rows.append({
            "eval_id": r["eval_id"], "dbn": r["dbn"], "model_id": r["model_id"], "model_wave": r["model_wave"],
            "method": r["method"], "sequence": r["sequence"], "condition": f"{r['model_id']}|{r['method']}|{r['sequence']}",
            "element_id": r["element_id"], "priority_id": r["priority_id"] or "PLAN",
            "unit": f"{r['dbn']}|{r['element_id']}|{r['priority_id'] or 'PLAN'}", "status": r["status"],
            "scored": r["status"] in SCORED, "threshold": r.get("threshold"), "threshold_met": r.get("threshold_met"),
            "initial_level": i.get("level"), "initial_score": i.get("score"), "initial_confidence": i.get("confidence"),
            "final_level": f.get("level") if r["status"] in SCORED else None,
            "final_score": f.get("score") if r["status"] in SCORED else None,
            "final_confidence": f.get("confidence") if r["status"] in SCORED else None,
            "initial_valid": i.get("valid"), "order_ok": f.get("order_ok"), "initial_order_ok": i.get("order_ok"),
            "band_ok": f.get("band_ok"), "initial_band_ok": i.get("band_ok"),
            "n_quotes": fe.get("n_substantive_quotes"), "n_verified": fe.get("n_verified"),
            "n_unmatched": fe.get("n_unmatched"), "n_placeholder": fe.get("n_placeholder"),
            "n_page_correct": fe.get("n_page_correct"), "quote_verified_rate": fe.get("quote_verified_rate"),
            "page_correct_rate": fe.get("page_correct_rate"), "initial_n_verified": ie.get("n_verified"),
            "initial_quote_verified_rate": ie.get("quote_verified_rate"),
            "criteria_with_verified_evidence": fe.get("criteria_with_verified_evidence"), "n_criteria": fe.get("n_criteria"),
            "n_reassessments": r.get("n_reassessments"), "n_technical_retries": r.get("n_technical_retries"),
            "evidence_truncated": r.get("evidence_truncated"), "evidence_chars": r.get("evidence_chars"),
            "prompt_tokens": r.get("prompt_tokens_total"), "output_tokens": r.get("output_tokens_total"),
            "model_seconds": r.get("model_seconds_total"), "wall_seconds": r.get("wall_seconds"),
            "deterministic_flags": ";".join(r.get("deterministic_flags") or []),
            "heuristic_flags": ";".join(r.get("heuristic_flags") or []), "process_flags": ";".join(r.get("process_flags") or []),
            "finished_at": r.get("finished_at"), "run_label": r.get("run_label"),
            "abstained": r["status"] == ABSTAINED,
            "n_format_repairs": r.get("n_format_repairs") or 0,
            "format_repaired": "FORMAT_REPAIRED" in (r.get("process_flags") or []),
            "invalid_reason": _invalid_reason(r) if r["status"] == "INVALID_RESPONSE" else None,
            "schema_errors": "; ".join(map(str, (f.get("schema_errors") or [])[:4])) if r["status"] == "INVALID_RESPONSE" else None,
            "any_unverified_quote": bool((fe.get("n_unmatched") or 0) + (fe.get("n_near") or 0) + (fe.get("n_partial") or 0)
                                         + (fe.get("n_placeholder") or 0)) if fe else None,
            "n_unverified_quotes": (fe.get("n_unmatched") or 0) + (fe.get("n_near") or 0) + (fe.get("n_partial") or 0) if fe else None,
            "final_explanation": (r.get("final_explanation") or "")[:400] or None,
            "final_missing_evidence": (str(r.get("final_missing_evidence") or ""))[:300] or None,
        })
    return pd.DataFrame(rows)


def _invalid_reason(r: dict) -> str:
    """Primary reason an evaluation failed validation (deterministic, from the final attempt's validation record)."""
    f = r.get("final") or {}
    pf = r.get("process_flags") or []
    if "INVALID_RESPONSE:output_token_limit" in pf or f.get("done_reason") == "length":
        return "output token limit (JSON cut off)"
    if f.get("parsed") is False:
        return "unparseable JSON"
    errs = " ".join(map(str, f.get("schema_errors") or []))
    if "missing" in errs:
        return "schema: required field or criterion missing"
    if "bad status" in errs or "bad level" in errs:
        return "schema: invalid criterion status or level"
    if "level" in errs or "score" in errs or "confidence" in errs or "abstention" in errs:
        return "schema: level, score or confidence out of range"
    return "schema: other"


def nonscored_breakdown(df: pd.DataFrame, by: tuple = ("model_id",)) -> pd.DataFrame:
    """Why evaluations have no score, and how many scored ones ended below the confidence threshold.

    Denominators: evaluations = all final records in the group. not_scored = invalid + abstained + technical error.
    'with_unverified_quote' counts responses in which at least one quotation could not be verified verbatim against the
    plan (unmatched, near/partial match or placeholder); quotation problems are reported, they do not by themselves remove
    a score."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for g, d in df.groupby(list(by)):
        g = g if isinstance(g, tuple) else (g,)
        inv = d[d["status"] == "INVALID_RESPONSE"]
        ab = d[d["abstained"]]
        sc = d[d["scored"]]
        conf = sc[sc["method"].isin(["M3", "M4"])]
        row = dict(zip(by, g))
        row.update(evaluations=len(d), scored=len(sc), not_scored=len(d) - len(sc),
                   invalid=len(inv), abstained=len(ab), technical_error=int((d["status"] == "TECHNICAL_ERROR").sum()),
                   invalid_with_unverified_quote=int(inv["any_unverified_quote"].fillna(False).sum()),
                   invalid_quotes_checkable=int(inv["any_unverified_quote"].notna().sum()),
                   repaired=int(d["format_repaired"].sum()) if "format_repaired" in d else 0,
                   invalid_after_repair=int((inv["n_format_repairs"] > 0).sum()) if "n_format_repairs" in inv else 0,
                   scored_confidence_methods=len(conf),
                   scored_below_threshold=int((sc["status"] == "UNRESOLVED_LOW_CONFIDENCE").sum()),
                   scored_with_unverified_quote=int(sc["any_unverified_quote"].fillna(False).sum()))
        for reason, n in inv["invalid_reason"].value_counts().items():
            row[f"invalid: {reason}"] = int(n)
        row["summary"] = nonscored_sentence(row, " / ".join(map(str, g)))
        rows.append(row)
    out = pd.DataFrame(rows).fillna(0)
    return out


def _num(n: int) -> str:
    words = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    return words[n] if 0 <= n <= 10 else f"{n:,}"


REASON_PHRASE = {
    "output token limit (JSON cut off)": "ran out of output tokens before the JSON was complete",
    "unparseable JSON": "returned JSON that could not be parsed",
    "schema: required field or criterion missing": "left out a required field or criterion",
    "schema: invalid criterion status or level": "used an invalid criterion status or level",
    "schema: level, score or confidence out of range": "gave a level, score or confidence outside the allowed range",
    "schema: other": "broke the output schema in another way",
}


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:]


def nonscored_sentence(r: dict, who: str) -> str:
    """Plain-language account of one group's unscored evaluations (used in the workbook and report)."""
    ns, inv, ab, te = int(r["not_scored"]), int(r["invalid"]), int(r["abstained"]), int(r["technical_error"])
    if ns == 0:
        s = f"All {_num(int(r['evaluations']))} {who} evaluations produced a score."
    else:
        fv = "failed validation even after a format-repair request" if inv and int(r.get("invalid_after_repair", 0)) == inv \
            else "failed validation"
        parts = [f"{_num(inv)} {fv}" if inv else None,
                 f"{_num(ab)} {'was an abstention' if ab == 1 else 'were abstentions'}" if ab else None,
                 f"{_num(te)} ended in a technical error" if te else None]
        parts = [p for p in parts if p]
        if len(parts) == 1 and ns > 1:
            head = {inv: fv, ab: "were abstentions", te: "ended in a technical error"}[ns]
            s = f"{'Both' if ns == 2 else 'All ' + _num(ns)} {who} evaluations without scores {head}."
        elif len(parts) == 1:
            s = f"The one {who} evaluation without a score {parts[0].split(' ', 1)[1].replace('were', 'was')}."
        else:
            s = f"Of the {_num(ns)} {who} evaluations without scores, " + ", ".join(parts[:-1]) + " and " + parts[-1] + "."
        if inv:
            reasons = {k[len("invalid: "):]: int(v) for k, v in r.items() if str(k).startswith("invalid: ") and v}
            if len(reasons) == 1:
                (k, v), = reasons.items()
                lead = "It" if inv == 1 else ("Both" if inv == 2 else f"All {_num(inv)}")
                s += f" {lead} {REASON_PHRASE.get(k, k)}."
            else:
                s += " Of the invalid responses, " + "; ".join(
                    f"{_num(v)} {REASON_PHRASE.get(k, k)}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) + "."
            chk = int(r.get("invalid_quotes_checkable", inv))
            q = int(r["invalid_with_unverified_quote"])
            if chk == 0:
                s += " Their quotations could not be checked because the output was incomplete."
            elif q:
                which = (("the one" if chk == 1 else "both" if chk == 2 else f"all {_num(chk)}") if q == chk
                         else f"{_num(q)} of the {_num(chk)}")
                s += (f" In {which} invalid response{'s' if chk > 1 else ''}" +
                      (" whose quotations could be checked" if chk < inv else "") +
                      ", at least one quotation could not be verified against the plan.")
            else:
                s += " Every quotation in the invalid responses could be verified against the plan."
        if ab:
            s += (f" In {'the abstention' if ab == 1 else 'the ' + _num(ab) + ' abstentions'}, the model reported that the "
                  "supplied excerpts gave it too little evidence to assign a rating.")
    rep = int(r.get("repaired", 0) or 0)
    if rep:
        s += (f" {_cap(_num(rep))} other response{'s were' if rep > 1 else ' was'} invalid at first and "
              f"{'were' if rep > 1 else 'was'} scored after a format-repair request.")
    sc, below = int(r["scored_confidence_methods"]), int(r["scored_below_threshold"])
    if sc:
        s += (f" Of the {_num(sc)} scored responses under the confidence methods (M3, M4), {_num(below)} ended below the "
              "required confidence threshold." if below else
              f" None of the {_num(sc)} scored responses under the confidence methods (M3, M4) ended below the required "
              "confidence threshold.")
    return s



def criteria_tables(ev: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    crit, quotes = [], []
    for r in ev:
        for c in r.get("final_criteria") or []:
            qs = c.get("quotes") or []
            crit.append({"eval_id": r["eval_id"], "model_id": r["model_id"], "method": r["method"], "sequence": r["sequence"],
                         "dbn": r["dbn"], "element_id": r["element_id"], "priority_id": r["priority_id"] or "PLAN",
                         "criterion_id": c["criterion_id"], "status": c.get("status"), "criterion_level": c.get("level"),
                         "note": c.get("note"), "n_quotes": len(qs),
                         "n_verified": sum(q["match"] in ("MATCHED", "MATCHED_WITH_ELLIPSIS") for q in qs)})
            for k, q in enumerate(qs):
                quotes.append({"eval_id": r["eval_id"], "model_id": r["model_id"], "method": r["method"],
                               "sequence": r["sequence"], "dbn": r["dbn"], "element_id": r["element_id"],
                               "priority_id": r["priority_id"] or "PLAN", "criterion_id": c["criterion_id"], "quote_index": k,
                               "quote": q.get("quote"), "cited_page": q.get("cited_page"), "match": q.get("match"),
                               "found_pages": ",".join(map(str, q.get("found_pages") or [])), "page_status": q.get("page_status"),
                               "priority_status": q.get("priority_status"), "in_packet": q.get("in_packet"),
                               "coverage": q.get("coverage")})
    return pd.DataFrame(crit), pd.DataFrame(quotes)


def rc_table(rc: list[dict]) -> pd.DataFrame:
    rows = []
    for r in rc:
        v = r.get("result") or {}
        row = {"eval_id": r["eval_id"], "dbn": r["dbn"], "model_id": r["model_id"], "model_wave": r["model_wave"],
               "priority_id": r["priority_id"], "status": r["status"], "root_cause_stated": v.get("root_cause_stated"),
               "root_cause": v.get("root_cause"), "rc_total_supported": v.get("rc_total_supported"),
               "rc_unassessable": v.get("rc_unassessable"), "rc_not_demonstrated": v.get("rc_not_demonstrated"),
               "rc_supported_with_verified_quote": v.get("rc_supported_with_verified_quote"), "complete": v.get("complete"),
               "model_seconds": r.get("model_seconds_total")}
        for k, c in (v.get("checks") or {}).items():
            row[f"{k}_status"] = c.get("status")
            row[f"{k}_verified_quote"] = c.get("has_verified_quote")
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ agreement
def weighted_kappa(a, b, labels=(1, 2, 3, 4)) -> float | None:
    """Quadratic-weighted Cohen's kappa for 4-level ordinal ratings (numpy implementation; matches sklearn)."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if len(a) < 2:
        return None
    k = len(labels)
    O = np.bincount((a - 1) * k + (b - 1), minlength=k * k).reshape(k, k).astype(float)
    n = O.sum()
    E = np.outer(O.sum(1), O.sum(0)) / n
    i, j = np.indices((k, k))
    W = (i - j) ** 2 / (k - 1) ** 2
    den = (W * E).sum()
    if den == 0:
        return None
    return float(1 - (W * O).sum() / den)


def kripp_alpha_ordinal(matrix: np.ndarray) -> float | None:
    """matrix: raters x units with np.nan for missing."""
    import krippendorff

    m = np.asarray(matrix, dtype=float)
    if m.shape[0] < 2 or np.sum(~np.isnan(m)) < 4:
        return None
    vals = m[~np.isnan(m)]
    if len(set(vals)) < 2:
        return None
    try:
        return float(krippendorff.alpha(reliability_data=m, level_of_measurement="ordinal", value_domain=[1, 2, 3, 4]))
    except Exception:
        return None


def cluster_bootstrap(df: pd.DataFrame, stat, cluster="dbn", B=1000, seed=20261214) -> tuple[float | None, float | None]:
    """Percentile 95% CI, resampling schools (clusters) with replacement; `stat` receives (level_l, level_r, score_l, score_r)."""
    if B <= 0 or df.empty or df[cluster].nunique() < 3:
        return None, None
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(df[cluster])
    groups = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    arrs = tuple(df[c].to_numpy(dtype=float) for c in ("level_l", "level_r", "score_l", "score_r"))
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        v = stat(*(x[idx] for x in arrs))
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals or len(vals) < B * 0.5:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired(df: pd.DataFrame, left: dict, right: dict, by: list[str], level_col_l="final_level", level_col_r="final_level",
           score_col_l="final_score", score_col_r="final_score", exclude_unresolved=False) -> pd.DataFrame:
    """Match two condition selections on unit (+ `by` columns); returns paired rows."""
    sel = df[df["scored"]]
    if exclude_unresolved:
        sel = sel[sel["status"] == "COMPLETED_VALID"]
    L = sel.loc[np.logical_and.reduce([sel[k] == v for k, v in left.items()])] if left else sel
    R = sel.loc[np.logical_and.reduce([sel[k] == v for k, v in right.items()])] if right else sel
    keys = ["unit", "dbn", "element_id", "priority_id"] + by
    m = L[keys + [level_col_l, score_col_l]].merge(R[keys + [level_col_r, score_col_r]], on=keys, suffixes=("_l", "_r"))
    if level_col_l == level_col_r:
        m = m.rename(columns={f"{level_col_l}_l": "level_l", f"{level_col_r}_r": "level_r"})
    else:
        m = m.rename(columns={level_col_l: "level_l", level_col_r: "level_r"})
    if score_col_l == score_col_r:
        m = m.rename(columns={f"{score_col_l}_l": "score_l", f"{score_col_r}_r": "score_r"})
    else:
        m = m.rename(columns={score_col_l: "score_l", score_col_r: "score_r"})
    return m.dropna(subset=["level_l", "level_r"])


def pair_stats(m: pd.DataFrame, B=1000, seed=20261214) -> dict:
    if m.empty:
        return {"n_pairs": 0, "n_schools": 0}
    d = m["level_r"].astype(float) - m["level_l"].astype(float)
    sd = (m["score_r"].astype(float) - m["score_l"].astype(float))
    out = {"n_pairs": len(m), "n_schools": m["dbn"].nunique(),
           "exact_agreement": float((d == 0).mean()), "adjacent_agreement": float((d.abs() <= 1).mean()),
           "weighted_kappa": weighted_kappa(m["level_l"].astype(int), m["level_r"].astype(int)),
           "mean_level_diff_r_minus_l": float(d.mean()), "mean_abs_score_diff": float(sd.abs().mean()),
           "mean_score_diff_r_minus_l": float(sd.mean()), "share_level_changed": float((d != 0).mean())}
    lo, hi = cluster_bootstrap(m, lambda ll, lr, sl, sr: float((lr - ll).mean()), B=B, seed=seed)
    out["mean_level_diff_ci95"] = [lo, hi]
    lo, hi = cluster_bootstrap(m, lambda ll, lr, sl, sr: float(np.nanmean(np.abs(sr - sl))), B=B, seed=seed)
    out["mean_abs_score_diff_ci95"] = [lo, hi]
    lo, hi = cluster_bootstrap(m, lambda ll, lr, sl, sr: weighted_kappa(ll.astype(int), lr.astype(int)), B=B, seed=seed)
    out["weighted_kappa_ci95"] = [lo, hi]
    return out


PRIMARY_CONTRASTS = [
    # name, left selector, right selector, grouping (within), description
    ("M1_vs_M2", {"method": "M1"}, {"method": "M2"}, ["model_id", "sequence"], "Original vs detailed rubric (RQ4)"),
    ("A_vs_B", {"sequence": "A"}, {"sequence": "B"}, ["model_id", "method"], "Score-first vs explanation-first (RQ3)"),
    ("M2_vs_M3final", {"method": "M2"}, {"method": "M3"}, ["model_id", "sequence"], "Detailed vs +confidence/reassess@75 (RQ5)"),
    ("M2_vs_M4final", {"method": "M2"}, {"method": "M4"}, ["model_id", "sequence"], "Detailed vs +confidence/reassess@90 (RQ5)"),
    ("M3_vs_M4final", {"method": "M3"}, {"method": "M4"}, ["model_id", "sequence"], "Threshold 75 vs 90 (RQ5)"),
]


def contrasts(df: pd.DataFrame, B=1000, include_overall=True, exclude_unresolved=False) -> pd.DataFrame:
    rows = []
    d0 = df if include_overall else df[~df["element_id"].isin(OVERALL)]
    for name, L, R, within, desc in PRIMARY_CONTRASTS:
        groups = d0[within].drop_duplicates().to_dict("records") if not d0.empty else []
        for g in groups:
            m = paired(d0, {**L, **g}, {**R, **g}, by=[], exclude_unresolved=exclude_unresolved)
            st = pair_stats(m, B=B)
            rows.append({"contrast": name, "description": desc, **g, **{k: v for k, v in st.items()}})
        # pooled across groups (pairs matched within group)
        allm = []
        for g in groups:
            m = paired(d0, {**L, **g}, {**R, **g}, by=[], exclude_unresolved=exclude_unresolved)
            allm.append(m.assign(**{k: v for k, v in g.items()}))
        if allm:
            mm = pd.concat(allm, ignore_index=True)
            st = pair_stats(mm, B=B)
            rows.append({"contrast": name, "description": desc + " - pooled", **{w: "ALL" for w in within}, **st})
    out = pd.DataFrame(rows)
    for c in ("mean_level_diff_ci95", "mean_abs_score_diff_ci95", "weighted_kappa_ci95"):
        if c in out:
            out[c] = out[c].apply(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else
                                  ("[" + ", ".join("NA" if x is None else f"{x:.3f}" for x in v) + "]"))
    return out


def reassessment_contrast(df: pd.DataFrame, B=1000) -> pd.DataFrame:
    rows = []
    for meth in ("M3", "M4"):
        sub = df[(df["method"] == meth) & df["scored"] & df["initial_level"].notna()]
        for g, gd in list(sub.groupby(["model_id", "sequence"])) + [(("ALL", "ALL"), sub)]:
            if gd.empty:
                continue
            m = gd.rename(columns={"initial_level": "level_l", "final_level": "level_r", "initial_score": "score_l",
                                   "final_score": "score_r"})
            st = pair_stats(m[["unit", "dbn", "level_l", "level_r", "score_l", "score_r"]].dropna(), B=B)
            re = gd[gd["n_reassessments"] > 0]
            rows.append({"method": meth, "model_id": g[0], "sequence": g[1], "n_evaluations": len(gd),
                         "n_reassessed": len(re), "share_reassessed": len(re) / len(gd),
                         "share_threshold_met_final": float(gd["threshold_met"].mean()) if gd["threshold_met"].notna().any() else None,
                         "mean_initial_conf": gd["initial_confidence"].mean(), "mean_final_conf": gd["final_confidence"].mean(),
                         "reassessed_conf_increase_mean": (re["final_confidence"] - re["initial_confidence"]).mean() if len(re) else None,
                         "reassessed_verified_quotes_change_mean": (re["n_verified"] - re["initial_n_verified"]).mean() if len(re) else None,
                         "conf_up_without_evidence_gain": int(((re["final_confidence"] > re["initial_confidence"]) &
                                                               (re["n_verified"] <= re["initial_n_verified"])).sum()) if len(re) else 0,
                         **{f"initial_vs_final_{k}": v for k, v in st.items() if k in
                            ("n_pairs", "share_level_changed", "mean_level_diff_r_minus_l", "mean_abs_score_diff")}})
    return pd.DataFrame(rows)


def model_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Krippendorff ordinal alpha across models (raters) for each method x sequence, on units scored by >=2 models."""
    rows = []
    sc = df[df["scored"]]
    for (meth, seq), g in sc.groupby(["method", "sequence"]):
        piv = g.pivot_table(index="model_id", columns="unit", values="final_level", aggfunc="first")
        rows.append({"method": meth, "sequence": seq, "n_models": piv.shape[0], "n_units": piv.shape[1],
                     "n_units_all_models": int(piv.notna().all(axis=0).sum()),
                     "kripp_alpha_ordinal": kripp_alpha_ordinal(piv.values),
                     "kripp_alpha_ordinal_no_overall": kripp_alpha_ordinal(
                         piv[[c for c in piv.columns if c.split("|")[1] not in OVERALL]].values) if piv.shape[1] else None})
    return pd.DataFrame(rows)


def pairwise_condition_kappa(df: pd.DataFrame, sequence="A") -> pd.DataFrame:
    sc = df[df["scored"] & (df["sequence"] == sequence)]
    piv = sc.pivot_table(index="unit", columns="condition", values="final_level", aggfunc="first")
    conds = list(piv.columns)
    mat = pd.DataFrame(index=conds, columns=conds, dtype=float)
    for a, b in itertools.combinations_with_replacement(conds, 2):
        x = piv[[a, b]].dropna()
        k = 1.0 if a == b else weighted_kappa(x[a].astype(int), x[b].astype(int)) if len(x) >= 5 else None
        mat.loc[a, b] = mat.loc[b, a] = np.nan if k is None else k
    return mat


def transition_matrix(df: pd.DataFrame, left: dict, right: dict, within: list[str]) -> pd.DataFrame:
    ms = []
    for g in df[within].drop_duplicates().to_dict("records"):
        ms.append(paired(df, {**left, **g}, {**right, **g}, by=[]))
    m = pd.concat(ms) if ms else pd.DataFrame(columns=["level_l", "level_r"])
    t = pd.crosstab(m["level_l"].astype(int), m["level_r"].astype(int)).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4],
                                                                                   fill_value=0)
    t.index.name, t.columns.name = "left_level", "right_level"
    return t


# ------------------------------------------------------------------------------------------ quality + compute
def quality_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model_id", "model_wave", "method", "sequence"])
    out = g.agg(n=("eval_id", "size"), valid_rate=("scored", "mean"),
                completed_valid=("status", lambda s: (s == "COMPLETED_VALID").mean()),
                unresolved_rate=("status", lambda s: (s == "UNRESOLVED_LOW_CONFIDENCE").mean()),
                invalid_rate=("status", lambda s: (s == "INVALID_RESPONSE").mean()),
                technical_error_rate=("status", lambda s: (s == "TECHNICAL_ERROR").mean()),
                abstained_rate=("status", lambda s: (s == ABSTAINED).mean()),
                order_compliance=("initial_order_ok", "mean"), band_consistency=("band_ok", "mean"),
                quotes=("n_quotes", "sum"), verified=("n_verified", "sum"), unmatched=("n_unmatched", "sum"),
                placeholder=("n_placeholder", "sum"), page_correct=("n_page_correct", "sum"),
                mean_level=("final_level", "mean"), mean_score=("final_score", "mean"),
                mean_model_seconds=("model_seconds", "mean"), mean_output_tokens=("output_tokens", "mean"),
                reassessment_calls=("n_reassessments", "sum"), technical_retries=("n_technical_retries", "sum")).reset_index()
    out["quote_verified_rate"] = out["verified"] / out["quotes"].replace(0, np.nan)
    out["page_correct_rate"] = out["page_correct"] / out["verified"].replace(0, np.nan)
    out["unmatched_rate"] = out["unmatched"] / out["quotes"].replace(0, np.nan)
    return out


FAILURE_MAP = {
    "FABRICATED_EVIDENCE": "Fabricated evidence", "INCORRECT_ATTRIBUTION": "Incorrect attribution",
    "RUBRIC_MISAPPLICATION": "Rubric misapplication", "UNSUPPORTED_SCORING": "Unsupported scoring",
    "SCORE_EXPLANATION_INCONSISTENCY": "Score-explanation inconsistency", "EXCESSIVE_CONFIDENCE": "Excessive confidence",
    "APPLICABILITY_ERROR": "Applicability errors", "SCORE_BAND_INCONSISTENT": "Score-band inconsistency",
    "RESPONSE_ORDER_VIOLATION": "Response-order violation", "INVALID_RESPONSE": "Invalid response",
    "ALTERED_QUOTATION": "Altered/near quotation", "PLACEHOLDER_QUOTATION": "Placeholder quotation",
    "REASSESSMENT_INVALID": "Reassessment failure", "REASSESSMENT_CONTEXT_LIMIT": "Reassessment context limit",
}


def failure_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        for col, kind in (("deterministic_flags", "deterministic"), ("heuristic_flags", "heuristic"), ("process_flags", "process")):
            for f in filter(None, (r[col] or "").split(";")):
                base = f.split(":")[0]
                rows.append({"eval_id": r["eval_id"], "model_id": r["model_id"], "method": r["method"],
                             "sequence": r["sequence"], "element_id": r["element_id"], "priority_id": r["priority_id"],
                             "flag": f, "category": FAILURE_MAP.get(base, base), "check_type": kind})
    return pd.DataFrame(rows)


def sequence_sensitivity(df: pd.DataFrame, material_levels=1) -> pd.DataFrame:
    m = []
    for g in df[["model_id", "method"]].drop_duplicates().to_dict("records"):
        p = paired(df, {"sequence": "A", **g}, {"sequence": "B", **g}, by=[])
        p = p.assign(**g)
        m.append(p[(p["level_r"] - p["level_l"]).abs() >= material_levels])
    return pd.concat(m, ignore_index=True) if m else pd.DataFrame()


def compute_table(df: pd.DataFrame, attempts_dir: Path) -> pd.DataFrame:
    att = pd.DataFrame([{k: a.get(k) for k in ("model_id", "kind", "substantive_kind", "eval_count", "prompt_eval_count",
                                                "total_duration_s", "load_duration_s", "wall_s", "started_at", "finished_at",
                                                "error", "run_label", "session_id")}
                        for a in iter_jsonl_dir(attempts_dir)])
    if att.empty:
        return att
    rows = []
    for (mid, lab), g in att.groupby(["model_id", "run_label"]):
        span = (g["finished_at"].max() - g["started_at"].min()) / 60 if g["started_at"].notna().any() else None
        rows.append({"model_id": mid, "run_label": lab, "calls": len(g), "errors": int(g["error"].notna().sum()),
                     "initial_calls": int((g["kind"] == "initial").sum()),
                     "reassessment_calls": int((g["substantive_kind"] == "reassessment").sum()),
                     "root_cause_calls": int((g["substantive_kind"] == "root_cause").sum()),
                     "technical_retry_calls": int((g["kind"] == "technical_retry").sum()),
                     "prompt_tokens": int(g["prompt_eval_count"].fillna(0).sum()),
                     "output_tokens": int(g["eval_count"].fillna(0).sum()),
                     "model_seconds": float(g["total_duration_s"].fillna(0).sum()),
                     "load_seconds": float(g["load_duration_s"].fillna(0).sum()),
                     "mean_call_wall_s": float(g["wall_s"].mean()), "active_span_min": span,
                     "calls_per_min_wall": len(g) / span if span else None,
                     "output_tokens_per_s_model": float(g["eval_count"].fillna(0).sum() / max(1e-9, g["total_duration_s"].fillna(0).sum()))})
    return pd.DataFrame(rows)


def overlap_stats(attempts_dir: Path) -> dict:
    """Did inference actually overlap?  Max simultaneous in-flight calls from start/finish timestamps."""
    ev = []
    for a in iter_jsonl_dir(attempts_dir):
        if a.get("started_at") and a.get("finished_at"):
            ev.append((a["started_at"], 1, a["model_id"]))
            ev.append((a["finished_at"], -1, a["model_id"]))
    ev.sort()
    cur, mx, models_cur, mx_models = 0, 0, Counter(), 0
    for t, d, m in ev:
        cur += d
        models_cur[m] += d
        mx = max(mx, cur)
        mx_models = max(mx_models, sum(1 for v in models_cur.values() if v > 0))
    return {"max_concurrent_calls": mx, "max_concurrent_models": mx_models, "n_calls": len(ev) // 2}


# ------------------------------------------------------------------------------------------ CEP descriptive
def school_aggregates(df: pd.DataFrame, include_overall=False) -> pd.DataFrame:
    """Documented rule: mean of directly scored applicable units within element, then mean of element means.
    Overall elements excluded from the primary aggregate (sensitivity: include_overall=True)."""
    sc = df[df["scored"]]
    if not include_overall:
        sc = sc[~sc["element_id"].isin(OVERALL)]
    el = sc.groupby(["dbn", "condition", "element_id"])["final_score"].mean().reset_index()
    agg = el.groupby(["dbn", "condition"]).agg(aggregate_pct=("final_score", "mean"), n_elements=("element_id", "nunique"))
    n_units = sc.groupby(["dbn", "condition"]).size().rename("n_scored_units")
    return agg.join(n_units).reset_index()


def level_distribution(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    sc = df[df["scored"]]
    t = sc.groupby(by + ["final_level"]).size().unstack("final_level", fill_value=0)
    t.columns = [f"level_{int(c)}" for c in t.columns]
    t["n"] = t.sum(axis=1)
    for c in [c for c in t.columns if c.startswith("level_")]:
        t[c.replace("level_", "share_L")] = t[c] / t["n"]
    return t.reset_index()


def coverage_table(units: pd.DataFrame, df: pd.DataFrame, models: list[dict], methods, sequences, manifest: pd.DataFrame,
                   sizes=(25, 50, 100)) -> pd.DataFrame:
    rows = []
    appl = units[units["applicability"] == "APPLICABLE"]
    for s in sizes:
        dbns = set(manifest.loc[manifest[f"in_sample_{s:03d}"], "dbn"])
        n_units = int(appl["dbn"].isin(dbns).sum())
        for m in models:
            for meth in methods:
                for seq in sequences:
                    sub = df[(df["model_id"] == m["model_id"]) & (df["method"] == meth) & (df["sequence"] == seq) & df["dbn"].isin(dbns)]
                    rows.append({"sample": s, "model_id": m["model_id"], "model_wave": m["wave"], "method": meth,
                                 "sequence": seq, "planned": n_units, "finalised": int(sub["status"].isin(FINALISED).sum()),
                                 "scored": int(sub["scored"].sum()), "invalid": int((sub["status"] == "INVALID_RESPONSE").sum()),
                                 "unresolved": int((sub["status"] == "UNRESOLVED_LOW_CONFIDENCE").sum()),
                                 "technical_error": int((sub["status"] == "TECHNICAL_ERROR").sum()),
                                 "abstained": int((sub["status"] == ABSTAINED).sum()),
                                 "model_available": m.get("available", False)})
    cov = pd.DataFrame(rows)
    cov["remaining"] = cov["planned"] - cov["finalised"]
    cov["complete"] = cov["remaining"] <= 0
    return cov
