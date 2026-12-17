"""Independent accuracy verification, run after every cycle (CICP).

Each check recomputes a published quantity by a different code path from the one that produced it, then compares.
  A1 counts       - evaluation records re-read straight from the JSONL store (own parser, last line per key wins)
                    vs the key facts used in the deck and workbook.
  A2 quotations   - a seeded random sample of quotations re-checked against PDF text that PyMuPDF extracts afresh
                    (plain page text, alphanumerics only). This differs from the pipeline's geometry-aware extraction.
  A3 agreement    - M1-vs-M2 pooled exact agreement and quadratic kappa recomputed with scikit-learn from raw records.
  A4 workbook     - row counts of the published workbook vs the records; one School_Wide cell recomputed by hand.
  A5 fixtures     - known-answer accuracy: synthetic plans with a planted defect, plus validator cases with known
                    verdicts. This is the only ground truth available without human scores.
A check passes when values agree within a stated tolerance; every disagreement is listed for review."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

SCORED = {"COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE"}


def _raw_latest(store: Path) -> dict:
    latest = {}
    for p in sorted((Path(store) / "evaluation_results").glob("*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest[r["eval_id"]] = r
    return latest


def _squeeze(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def check_counts(store: Path, kf: dict) -> dict:
    ev = [r for r in _raw_latest(store).values() if r.get("kind") == "evaluation"]
    n, s = len(ev), sum(r["status"] in SCORED for r in ev)
    ok = n == kf.get("n_evals", 0) and s == kf.get("n_scored", 0)
    return {"check": "A1_counts", "pass": ok, "independent": {"n_evals": n, "n_scored": s},
            "published": {"n_evals": kf.get("n_evals"), "n_scored": kf.get("n_scored")}}


def check_quotes(store: Path, manifest: pd.DataFrame, n: int = 120, seed: int = 7) -> dict:
    """Pipeline verdict (verbatim or not) vs an independent reading: PyMuPDF native page text squeezed to
    alphanumerics (ordered), plus an order-free word-containment test for quotes the pipeline matched in its
    layout-ordered text. A pipeline 'not verbatim' disagrees only when the ordered native text contains the quote."""
    import pymupdf

    ev = [r for r in _raw_latest(store).values() if r.get("kind") == "evaluation"]
    qs = [(r["dbn"], q) for r in ev for c in (r.get("final_criteria") or []) for q in (c.get("quotes") or [])
          if q.get("match") not in (None, "PLACEHOLDER_OR_EMPTY") and isinstance(q.get("quote"), str)]
    if not qs:
        return {"check": "A2_quotes", "pass": None, "note": "no quotations yet"}
    random.Random(seed).shuffle(qs)
    qs = qs[:n]
    paths = dict(zip(manifest["dbn"], manifest["original_path"]))
    cache, rows = {}, []
    for dbn, q in qs:
        if dbn not in cache:
            p = paths.get(dbn)
            if p and Path(p).exists():
                pdf = pymupdf.open(p)
                txt = [pg.get_text() for pg in pdf]
                cache[dbn] = ("".join(_squeeze(t) for t in txt), [set(re.findall(r"[a-z0-9]{2,}", t.lower())) for t in txt])
            else:
                cache[dbn] = None
        if cache[dbn] is None:
            continue
        joined, bags = cache[dbn]
        qt = re.sub(r"⟦[^⟧]*⟧", " ", q["quote"])          # packet markup the pipeline also strips
        if len(_squeeze(qt)) < 12:                          # degenerate quote (e.g. only dashes): not checkable
            continue
        # letters from non-Latin scripts (e.g. CJK appended by a model) cannot be verbatim plan text
        ordered_override = False if re.search(r"[\u0370-\u1FFF\u2E80-\uFFFF]", qt) else None
        segs = [_squeeze(s) for s in re.split(r"\.\.\.|…", qt) if len(_squeeze(s)) >= 4]
        ordered = bool(segs) and all(s in joined for s in segs)
        if ordered_override is False:
            ordered = False
        toks = set(re.findall(r"[a-z0-9]{2,}", qt.lower()))
        unordered = bool(toks) and any(toks <= b for b in bags)
        pipe = q["match"] in ("MATCHED", "MATCHED_WITH_ELLIPSIS")
        agree = (ordered or unordered) if pipe else not ordered
        rows.append({"dbn": dbn, "quote": q["quote"][:120], "pipeline": q["match"], "source": q.get("match_source"),
                     "native_ordered": ordered, "words_on_one_page": unordered, "agree": agree})
    d = pd.DataFrame(rows)
    rate = float(d["agree"].mean()) if len(d) else None
    pipe_found = d["pipeline"].isin(["MATCHED", "MATCHED_WITH_ELLIPSIS"]) if len(d) else None
    return {"check": "A2_quotes", "pass": rate is not None and rate >= 0.95, "n": len(d), "agreement": rate,
            "pipeline_false_negatives": int((~pipe_found & d["native_ordered"]).sum()) if len(d) else 0,
            "pipeline_false_positives": int((pipe_found & ~d["native_ordered"] & ~d["words_on_one_page"]).sum()) if len(d) else 0,
            "disagreements": d[~d["agree"]].head(25).to_dict("records") if len(d) else []}


def check_kappa(store: Path, kf: dict) -> dict:
    from sklearn.metrics import cohen_kappa_score

    ev = [r for r in _raw_latest(store).values() if r.get("kind") == "evaluation" and r["status"] in SCORED]
    rows = [{"u": (r["dbn"], r["element_id"], r["priority_id"] or "PLAN", r["model_id"], r["sequence"]), "m": r["method"],
             "lvl": (r.get("final") or {}).get("level")} for r in ev if r["method"] in ("M1", "M2")]
    if not rows:
        return {"check": "A3_kappa", "pass": None, "note": "no M1/M2 pairs yet"}
    d = pd.DataFrame(rows).dropna()
    w = d.pivot_table(index="u", columns="m", values="lvl", aggfunc="first").dropna()
    if len(w) < 2 or "M1" not in w or "M2" not in w:
        return {"check": "A3_kappa", "pass": None, "note": "fewer than two pairs"}
    a, b = w["M1"].astype(int), w["M2"].astype(int)
    k = cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4]) if (a.nunique() > 1 or b.nunique() > 1) else None
    ex = float((a == b).mean())
    pub = kf.get("M1_vs_M2") or {}
    pk, pe = pub.get("weighted_kappa"), pub.get("exact_agreement")
    ok = len(w) == pub.get("n_pairs") and abs(ex - (pe or 0)) < 1e-9 and \
        (k is None or pk is None or (isinstance(pk, float) and np.isnan(pk)) or abs(k - pk) < 1e-6)
    return {"check": "A3_kappa", "pass": bool(ok), "independent": {"n_pairs": len(w), "exact": ex, "kappa": k},
            "published": {"n_pairs": pub.get("n_pairs"), "exact": pe, "kappa": pk}}


def check_workbook(xl: Path | None, kf: dict, store: Path) -> dict:
    if not xl or not Path(xl).exists():
        return {"check": "A4_workbook", "pass": None, "note": "no workbook in this bundle"}
    det = pd.read_excel(xl, sheet_name="Evaluations_Detail")
    ok_rows = len(det) == kf.get("n_evals")
    sw = pd.read_excel(xl, sheet_name="School_Wide")
    pct_cols = [c for c in sw.columns if str(c).startswith("pct|")]
    cell = None
    filled = [(i, c) for c in pct_cols for i in sw.index[sw[c].notna()]]
    if filled:
        i, c = random.Random(3).choice(filled)
        dbn, cond = sw.loc[i, "dbn"], c.split("|", 1)[1]
        mid, meth, seq = cond.split("|")
        ev = [r for r in _raw_latest(store).values() if r.get("kind") == "evaluation" and r["dbn"] == dbn and
              r["model_id"] == mid and r["method"] == meth and r["sequence"] == seq and r["status"] in SCORED and
              r["element_id"] not in ("E04", "E12")]
        by_el = {}
        for r in ev:
            by_el.setdefault(r["element_id"], []).append((r.get("final") or {}).get("score"))
        val = float(np.mean([np.mean(v) for v in by_el.values()])) if by_el else None
        cell = {"dbn": dbn, "condition": cond, "workbook": float(sw.loc[i, c]), "recomputed": val,
                "agree": val is not None and abs(val - float(sw.loc[i, c])) < 1e-6}
    ok = ok_rows and (cell is None or cell["agree"])
    return {"check": "A4_workbook", "pass": bool(ok), "detail_rows": len(det), "n_evals": kf.get("n_evals"), "school_wide_cell": cell}


def check_fixtures(validation_dir: Path, version: str | None = None) -> dict:
    out = {"check": "A5_fixtures", "pass": None}
    vc = validation_dir / "validator_fixture_results.csv"
    if vc.exists():
        v = pd.read_csv(vc)
        out["validator_pass"] = f"{int(v['pass'].sum())}/{len(v)}"
        out["pass"] = bool(v["pass"].all())
    fx = sorted(validation_dir.glob(f"model_fixture_results_{version}_wave*.csv" if version else "model_fixture_results*.csv"))
    if fx:
        f = pd.concat([pd.read_csv(p) for p in fx], ignore_index=True)
        col = "verdict" if "verdict" in f else ("result" if "result" in f else None)
        if col:
            out["model_fixture_verdicts"] = f[col].value_counts().to_dict()
            if "model_id" in f:
                out["model_fixture_pass_by_model"] = (f.assign(p=f[col] == "PASS").groupby("model_id")["p"].mean().round(3).to_dict())
    return out


def check_unscored(store: Path, xl: Path | None) -> dict:
    """A6: the workbook's Unscored_By_Model table equals an independent recount from the raw evaluation records."""
    out = {"check": "A6_unscored_accounting", "pass": None}
    if xl is None or not Path(xl).exists():
        return out
    try:
        wb = pd.read_excel(xl, sheet_name="Unscored_By_Model")
    except ValueError:
        return out
    rec = {}
    for r in _raw_latest(store).values():
        if r.get("kind") != "evaluation":
            continue
        c = rec.setdefault(r["model_id"], {"invalid": 0, "abstained": 0, "technical_error": 0, "scored_below_threshold": 0,
                                           "not_scored": 0, "evaluations": 0})
        st = r["status"]
        c["evaluations"] += 1
        c["invalid"] += st == "INVALID_RESPONSE"
        c["abstained"] += st == "ABSTAINED_INSUFFICIENT_EVIDENCE"
        c["technical_error"] += st == "TECHNICAL_ERROR"
        c["scored_below_threshold"] += st == "UNRESOLVED_LOW_CONFIDENCE"
        c["not_scored"] += st not in ("COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE")
    mism = []
    for _, row in wb.iterrows():
        ind = rec.get(row["model_id"], {})
        for k, v in ind.items():
            if int(row.get(k, -1)) != v:
                mism.append(f"{row['model_id']}.{k}: workbook {row.get(k)} vs recount {v}")
    out.update(models=len(wb), mismatches=mism[:10], independent=rec)
    out["pass"] = not mism and set(rec) == set(wb["model_id"])
    return out


def run_all(store: Path, kf: dict, manifest: pd.DataFrame, xl: Path | None, validation_dir: Path,
            version: str | None = None) -> dict:
    res = [check_counts(store, kf), check_quotes(store, manifest), check_kappa(store, kf), check_workbook(xl, kf, store),
           check_fixtures(validation_dir, version), check_unscored(store, xl)]
    decided = [r["pass"] for r in res if r["pass"] is not None]
    return {"checks": res, "passed": sum(decided), "decided": len(decided),
            "summary": f"{sum(decided)}/{len(decided)} pass" + (f" ({len(res) - len(decided)} not yet applicable)"
                                                                 if len(decided) < len(res) else "")}
