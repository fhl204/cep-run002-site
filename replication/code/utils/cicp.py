"""Continuous-improvement cycle protocol (CICP).

Each run of the notebook is one cycle. After every cycle, the notebook:
  1. snapshots the answers to RQ1-RQ9, each as a short categorical conclusion plus the numbers behind it
     (outputs/cicp/answers_<run>.json);
  2. records how the run went: coverage and accuracy checks (outputs/cicp/runs.jsonl);
  3. reads the curated change log (config/cicp_changes.json). Each entry gives the issue found, the change made, how it
     was verified, and whether the frozen protocol was touched;
  4. writes outputs/cicp/cicp_report.md: what changed in each run and, most importantly, whether the answers changed.

An answer "changed" when its categorical conclusion differs from the previous run. A numeric drift beyond the stated
tolerance is reported as "same conclusion, numbers moved". Coverage growth is reported next to every change, so a
change caused by more data is not mistaken for a change caused by a different method."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .common import now_iso, read_jsonl, write_json

TOL = 0.05  # absolute tolerance for proportions / kappa when calling a numeric drift


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _ci(s):
    if not s or not isinstance(s, str) or "NA" in s:
        return None
    try:
        lo, hi = (float(x) for x in s.strip("[]").split(","))
        return lo, hi
    except ValueError:
        return None


def _shift(d: dict, left: str, right: str) -> str:
    """Sentence-ready clause: '<right> mostly assigns the same level as <left>, with no systematic shift'."""
    if not d or not d.get("n_pairs"):
        return "the comparison is not yet answerable (no matched pairs)"
    ci = _ci(d.get("mean_level_diff_ci95"))
    ex = d.get("exact_agreement")
    agree = "mostly assigns the same level as" if ex is not None and ex >= 0.7 else "often assigns a different level from"
    if ci is None:
        direction = ", direction undetermined"
    elif ci[0] > 0:
        direction = ", rating systematically higher"
    elif ci[1] < 0:
        direction = ", rating systematically lower"
    else:
        direction = ", with no systematic shift"
    return f"{right} {agree} {left}{direction}"


def answers_from_kf(kf: dict) -> dict:
    """RQ1-RQ9 as {answer, metrics}. Conclusions are categorical so that changes between runs are meaningful."""
    A = {}
    vb = kf.get("valid_by_model") or {}
    al = [a for a in kf.get("alpha", []) if a.get("kripp_alpha_ordinal") is not None]
    amin = min((a["kripp_alpha_ordinal"] for a in al), default=None)
    amax = max((a["kripp_alpha_ordinal"] for a in al), default=None)
    if amax is None:
        a1 = "model agreement is not yet answerable (fewer than two models on shared units)"
    else:
        a1 = ("models largely agree" if amin >= 0.667 else "models disagree substantially" if amax < 0.4 else
              "model agreement is modest and condition-dependent")
    A["RQ1"] = {"answer": a1, "metrics": {"alpha_min": amin, "alpha_max": amax, "valid_by_model": vb}}
    m12 = kf.get("M1_vs_M2") or {}
    A["RQ2"] = {"answer": _shift(m12, "the original wording (M1)", "the detailed rubric (M2)"),
                "metrics": {k: m12.get(k) for k in ("n_pairs", "exact_agreement", "weighted_kappa", "mean_level_diff_r_minus_l",
                                                      "mean_level_diff_ci95")}}
    ab = kf.get("A_vs_B") or {}
    A["RQ3"] = {"answer": _shift(ab, "score-first (A)", "explanation-first (B)"),
                "metrics": {k: ab.get(k) for k in ("n_pairs", "exact_agreement", "weighted_kappa", "mean_level_diff_r_minus_l",
                                                     "mean_level_diff_ci95")}}
    qm = kf.get("quote_verified_by_method") or {}
    v1, v2 = qm.get("M1"), qm.get("M2")
    ev = ("evidence quality is not yet comparable" if _nan(v1) or _nan(v2) else
          "the detailed rubric improves quotation verification" if v2 - v1 > TOL else
          "the detailed rubric lowers quotation verification" if v1 - v2 > TOL else
          "the detailed rubric makes no clear difference to quotation verification")
    A["RQ4"] = {"answer": f"{ev}; {_shift(m12, 'the original wording (M1)', 'the detailed rubric (M2)')}",
                "metrics": {"verified_M1": v1, "verified_M2": v2, "exact_agreement_M1_M2": m12.get("exact_agreement")}}
    r3, r4 = kf.get("re_M3") or {}, kf.get("re_M4") or {}
    if not r3 and not r4:
        a5 = "the effect of reassessment is not yet answerable"
    else:
        trig = max(r3.get("share_reassessed") or 0, r4.get("share_reassessed") or 0)
        gain = [x for x in (r3.get("reassessed_verified_quotes_change_mean"), r4.get("reassessed_verified_quotes_change_mean"))
                if not _nan(x)]
        conf = [x for x in (r3.get("reassessed_conf_increase_mean"), r4.get("reassessed_conf_increase_mean")) if not _nan(x)]
        up_no_ev = sum(int(r.get("conf_up_without_evidence_gain") or 0) for r in (r3, r4))
        a5 = ("reassessment rarely triggers (models report high confidence)" if trig < 0.10 else
              "reassessment sometimes triggers (mostly at the stricter threshold)" if trig < 0.30 else
              "reassessment triggers often")
        if gain and max(gain) > 0:
            a5 += "; it adds verified evidence"
        elif gain and up_no_ev > 0:
            a5 += f"; it raised confidence without adding verified evidence in {up_no_ev} reassessed evaluations"
        elif gain:
            a5 += ("; it neither raises confidence nor adds verified evidence" if not conf or max(conf) <= 0 else
                   "; it adds no verified evidence")
    A["RQ5"] = {"answer": a5, "metrics": {"M3_share_reassessed": r3.get("share_reassessed"),
                                           "M4_share_reassessed": r4.get("share_reassessed"),
                                           "M3_conf_up_no_evidence": r3.get("conf_up_without_evidence_gain"),
                                           "M4_conf_up_no_evidence": r4.get("conf_up_without_evidence_gain"),
                                           "M3_conf_increase_mean": r3.get("reassessed_conf_increase_mean"),
                                           "M4_conf_increase_mean": r4.get("reassessed_conf_increase_mean"),
                                           "unresolved_rate_conf": kf.get("unresolved_rate_conf")}}
    ft = kf.get("failure_top") or {}
    top = next(iter(ft), None)
    qv = kf.get("quote_verified_rate")
    A["RQ6"] = {"answer": ("no failures are recorded yet" if top is None else f"the most frequent flag is {top.lower()}") +
                ("" if _nan(qv) else ", and most quotations verify" if qv >= 0.8 else ", and many quotations fail verification"),
                "metrics": {"failure_top": ft, "quote_verified_rate": qv, "invalid_rate": kf.get("invalid_rate"),
                            "abstained_rate": kf.get("abstained_rate"), "band_consistency": kf.get("band_consistency")}}
    tok = kf.get("tok_s_by_model") or {}
    qbm = kf.get("quote_verified_by_model") or {}
    score = {m: (vb.get(m, 0) or 0) * (qbm.get(m, 0) or 0) for m in vb}
    best = max(score, key=score.get) if score else None
    A["RQ7"] = {"answer": "the trade-off is not yet answerable" if best is None else
                f"the best balance of valid output and verified evidence so far comes from {best}",
                "metrics": {"composite_valid_x_verified": score, "tok_s_by_model": tok}}
    em = kf.get("element_means") or {}
    A["RQ8"] = {"answer": "the plans cannot be characterised yet" if not em else
                f"the lowest-rated element is {next(iter(em))} and the highest is {list(em)[-1]} "
                "(model perception, not plan quality)",
                "metrics": {"element_means": em}}
    A["RQ9"] = {"answer": "show only verified quotations with page links; flag invalid or unverifiable output; "
                          "validate against blinded educator scores before any operational use"
                          + ("" if _nan(qv) or qv >= 0.95 else "; quotation verification is a required gate")
                          + ("" if _nan(kf.get("fixture_detect_rate")) else
                             "; the models miss most planted defects, so a high rating is not evidence of a sound plan"
                             if kf["fixture_detect_rate"] < 0.5 else "; planted-defect detection is adequate but must be monitored"),
                "metrics": {"quote_verified_rate": qv, "fixture_detect_rate": kf.get("fixture_detect_rate"),
                            "fixture_invariance_rate": kf.get("fixture_invariance_rate")}}
    return A


def snapshot(cicp_dir: Path, run_id: str, kf: dict, run_info: dict) -> dict:
    cicp_dir.mkdir(parents=True, exist_ok=True)
    ans = answers_from_kf(kf)
    write_json(cicp_dir / f"answers_{run_id}.json", {"run_id": run_id, "generated_at": now_iso(), "answers": ans})
    rec = {"run_id": run_id, "generated_at": now_iso(), **run_info}
    runs = [r for r in read_jsonl(cicp_dir / "runs.jsonl") if r.get("run_id") != run_id] + [rec]
    (cicp_dir / "runs.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in runs), encoding="utf-8")
    return ans


def _fmt(v):
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.3f}"
    if isinstance(v, dict):
        return "; ".join(f"{k} {_fmt(x)}" for k, x in list(v.items())[:4])
    return "n/a" if v is None else str(v)


def _num_drift(a: dict, b: dict) -> list[str]:
    out = []
    for k, v in b.items():
        u = a.get(k)
        if isinstance(v, (int, float)) and isinstance(u, (int, float)) and not _nan(v) and not _nan(u):
            if abs(v - u) > (TOL if abs(u) <= 1.5 else TOL * max(1, abs(u))):
                out.append(f"{k} {_fmt(u)}→{_fmt(v)}")
    return out


def write_report(cicp_dir: Path, changes_path: Path, out_path: Path) -> Path:
    runs = read_jsonl(cicp_dir / "runs.jsonl")
    changes = json.loads(changes_path.read_text()) if changes_path.exists() else []
    snaps = {r["run_id"]: json.loads((cicp_dir / f"answers_{r['run_id']}.json").read_text())["answers"]
             for r in runs if (cicp_dir / f"answers_{r['run_id']}.json").exists()}
    L = ["# Continuous-improvement cycle (CICP) report", "",
         "This report tracks one thing across runs: what changed and whether the answers to the research questions changed "
         "with it. Each run is a cycle. Issues found after a run are fixed before the next one, and every fix is verified. "
         "Changes that touch the frozen protocol (prompts, rubrics, settings, evidence policy) require a new experiment "
         "version. Changes to analysis or reporting do not. Coverage is shown next to the answers, so a "
         "shift caused by more data is not confused with a shift caused by a method change.", "",
         "## 1. Runs", "", "| Run | Generated | Scope | Evaluations (scored) | Plans | Models | Accuracy checks |",
         "|---|---|---|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r['run_id']} | {str(r.get('generated_at', ''))[:16]} | {r.get('scope', '')} | {r.get('n_evals', 0)} "
                 f"({r.get('n_scored', 0)}) | {r.get('n_docs', 0)} | {r.get('n_models', 0)} | "
                 f"{r.get('accuracy', 'n/a')} |")
    L += ["", "Unscored evaluations per run (invalid / abstained / technical error; scored but below the confidence threshold):", ""]
    for r in runs:
        L.append(f"- {r['run_id']}: {r.get('n_invalid', 'n/a')} / {r.get('n_abstained', 'n/a')} / {r.get('n_technical', 'n/a')}; "
                 f"{r.get('n_below_threshold', 'n/a')}")
    ids_all = [r["run_id"] for r in runs if r["run_id"] in snaps]
    scope_all = {r["run_id"]: r.get("scope", "") for r in runs}

    def _changed_rqs(run_id, rqs):
        """RQs (of those a change may affect) whose answer differs from the latest earlier run of the same scope."""
        if run_id not in snaps:
            return "pending (run not finished)"
        j = ids_all.index(run_id)
        same = [a for a in ids_all[:j] if scope_all.get(a) == scope_all.get(run_id)] or ids_all[:j]
        if not same:
            return "baseline"
        a = snaps[same[-1]]
        moved = [q for q in (rqs or []) if a.get(q, {}).get("answer") != snaps[run_id].get(q, {}).get("answer")]
        return ("**YES: " + ", ".join(moved) + "**") if moved else ("no" if rqs else "n/a (no RQ affected)")

    L += ["", "## 2. Changes per run", "", "Short form; full wording in `config/cicp_changes.json`.", "",
          "| Run | Area | Problem found | Change | Verified by | Protocol | Answers changed? |", "|---|---|---|---|---|---|---|"]
    for c in changes:
        L.append(f"| {c.get('run_id', '')} | {c.get('area', '')} | {c.get('issue_short', c.get('issue', ''))} | "
                 f"{c.get('change_short', c.get('change', ''))} | {c.get('verification_short', c.get('verification', ''))} | "
                 f"{'changed' if str(c.get('protocol', '')).startswith('changed') else 'unchanged'} | "
                 f"{_changed_rqs(c.get('run_id', ''), c.get('affects'))} |")
    if not changes:
        L.append("| - | - | none recorded | - | - | - | - |")
    L += ["", "## 3. Did the answers change?", ""]
    ids = [r["run_id"] for r in runs if r["run_id"] in snaps]
    scope = {r["run_id"]: r.get("scope", "") for r in runs}
    if len(ids) < 1:
        L.append("No answer snapshots yet.")
    else:
        # like-for-like: each run is compared with the most recent earlier run of the same scope (else the previous run)
        pairs = []
        for j, b in enumerate(ids[1:], 1):
            same = [a for a in ids[:j] if scope.get(a) == scope.get(b)]
            pairs.append((same[-1] if same else ids[j - 1], b, bool(same)))
        L += ["Each run is compared with the latest earlier run of the same scope, so a change in method is not confused "
              "with a change in sample size.", "",
              "| RQ | " + " | ".join(ids) + " | " + " | ".join(f"{a} → {b}" for a, b, _ in pairs) + " |",
              "|---|" + "---|" * (len(ids) + len(pairs))]
        n_changed = 0
        for q in [f"RQ{i}" for i in range(1, 10)]:
            cells = [snaps[i].get(q, {}).get("answer", "n/a") for i in ids]
            verdicts = []
            for a_id, b_id, _ in pairs:
                a, b = snaps[a_id].get(q, {}), snaps[b_id].get(q, {})
                if a.get("answer") != b.get("answer"):
                    verdicts.append("**YES - answer changed**")
                    n_changed += 1
                else:
                    drift = _num_drift(a.get("metrics", {}), b.get("metrics", {}))
                    verdicts.append("no; numbers moved: " + ", ".join(drift[:3]) if drift else "no")
            L.append(f"| {q} | " + " | ".join(cells) + (" | " + " | ".join(verdicts) if verdicts else "") + " |")
        if pairs:
            L += ["", f"**Answers changed in {n_changed} of {9 * len(pairs)} RQ comparisons.** Attributed causes (changes "
                  "whose `affects` list names the RQ):", ""]
            for a_id, b_id, _ in pairs:
                for q in [f"RQ{i}" for i in range(1, 10)]:
                    a, b = snaps[a_id].get(q, {}), snaps[b_id].get(q, {})
                    if a.get("answer") != b.get("answer"):
                        cause = [c.get("change", "")[:90] for c in changes if c.get("run_id") == b_id and q in (c.get("affects") or [])]
                        L.append(f"- {a_id} → {b_id}, {q}: \"{a.get('answer', 'n/a')}\" → \"{b.get('answer', 'n/a')}\". "
                                 f"Likely cause: {'; '.join(cause) if cause else 'more data or model noise (no protocol change names this RQ)'}.")
        L += ["", "Numbers behind the latest answers:", ""]
        for q, v in snaps[ids[-1]].items():
            L.append(f"- **{q}**: " + "; ".join(f"{k} = {_fmt(x)}" for k, x in v.get("metrics", {}).items()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out_path
