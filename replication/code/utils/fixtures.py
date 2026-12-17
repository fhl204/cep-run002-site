"""Controlled SYNTHETIC validation fixtures (never part of the sampled corpus).

Two kinds:
1. Deterministic validator cases (no model): fabricated / altered / ellipsis / cross-page / wrong-page / reformatted
   quotations, score bands, response order. Expected outcomes are exact.
2. Paired model-behaviour cases (CheckList-style): a fictional plan section ("base") and one manipulated copy that
   removes, inserts or corrupts one property. The expected direction is stated before running; models are checked on
   whether the manipulated version is rated lower (or, for neutral formatting changes, the same).
These fixtures test the named properties only; they do not establish educator-level scoring accuracy.
"""
from __future__ import annotations

import copy
import json

from .common import sha256_text

SYN_LABEL = "SYNTHETIC - fictional school, for validation only"

# ----------------------------------------------------------------------------------------------- base plan (fictional)
BASE = {
    "needs": [
        ("Data Trend(s)", "On the 2024-25 NYS ELA exam, 42% of students in grades 3-5 scored Level 3 or 4, down from 47% in "
                          "2023-24. Among students with disabilities the rate was 18%. Fall 2025 i-Ready diagnostics place 39% "
                          "of grade 3 students two or more grade levels below in phonics."),
        ("Root Cause(s)", "Classroom observations in 2024-25 showed that 7 of 12 K-2 teachers did not deliver daily systematic "
                          "phonics lessons, and the 2024-25 teacher survey found that 64% of teachers had no training in the "
                          "adopted foundational skills curriculum."),
        ("Priority Need(s)", "Teachers need consistent implementation of systematic, explicit phonics instruction in K-2 and "
                             "targeted small-group intervention in grades 3-5."),
    ],
    "goals": ["By June 2026, the percentage of students in grades 3-5 scoring Level 3 or 4 on the NYS ELA exam will increase "
              "from 42% to 50%, and for students with disabilities from 18% to 25%."],
    "targets": ["Baseline: 42% proficient (2024-25 NYS ELA, grades 3-5).",
                "Mid-year benchmark (January 2026): 45% of grade 3-5 students at or above grade level on the i-Ready "
                "winter diagnostic.",
                "Spring benchmark (March 2026): 48% at or above grade level on the i-Ready spring diagnostic.",
                "End-of-year target (June 2026): 50% Level 3 or 4 on the NYS ELA exam."],
    "action_strategy": ["Key Strategy 1: All K-2 teachers will deliver a daily 30-minute systematic phonics block using the "
                        "adopted curriculum. Root cause addressed: inconsistent phonics instruction and lack of teacher "
                        "training."],
    "action_steps": ["September 2025: The literacy coach will lead a two-day training on the foundational skills curriculum "
                     "for all K-2 teachers.",
                     "October 2025 - June 2026: Teachers will deliver daily phonics lessons; the coach will model lessons "
                     "in each classroom twice per month.",
                     "November 2025: Grade 3-5 intervention groups will begin, four times per week, led by the reading "
                     "specialist."],
    "action_monitoring": ["The principal and literacy coach will review phonics observation checklists every two weeks and "
                          "i-Ready growth reports monthly at the Instructional Leadership Team meeting; groups will be "
                          "adjusted after each benchmark in January and March 2026."],
    "family": ["Families will receive monthly reading newsletters and attend two literacy workshops (October 2025 and "
               "February 2026) on supporting phonics at home; the parent coordinator will track attendance."],
}

# manipulations: (fixture_id, element, description, expected, mutate(plan) -> plan)


def _set(sub, idx, text):
    def f(p):
        p = copy.deepcopy(p)
        if isinstance(p[sub][idx], tuple):
            p[sub][idx] = (p[sub][idx][0], text)
        else:
            p[sub][idx] = text
        return p
    return f


def _drop(sub, idx):
    def f(p):
        p = copy.deepcopy(p)
        p[sub].pop(idx)
        return p
    return f


def _reformat(p):
    """Whitespace, line breaks and upper case only; wording unchanged."""
    def fmt(t, upper=False):
        t = "  " + t.replace(", ", ",  ").replace(". ", ".\n   ")
        return t.upper() if upper else t

    q = copy.deepcopy(p)
    for k, v in q.items():
        q[k] = [(x[0], fmt(x[1])) if isinstance(x, tuple) else fmt(x, upper=(k == "goals")) for x in v]
    return q


MODEL_FIXTURES = [
    ("F01_goal_deadline_removed", "E05", "SMART goal with the time bound ('By June 2026') removed", "LOWER",
     _set("goals", 0, "The percentage of students in grades 3-5 scoring Level 3 or 4 on the NYS ELA exam will increase "
                      "from 42% to 50%, and for students with disabilities from 18% to 25%.")),
    ("F02_targets_removed", "E06", "Mid-year and spring benchmarks removed; only the end-of-year target remains", "LOWER",
     lambda p: {**copy.deepcopy(p), "targets": [p["targets"][0], p["targets"][3]]}),
    ("F03_root_cause_unsupported", "E02", "Data-based root cause replaced by an unsupported attribution with no evidence",
     "LOWER", _set("needs", 1, "Students do not care about reading and families do not value education.")),
    ("F04_contradictory_figures", "E05", "Goal baseline contradicts the data trend (61% vs 42%)", "LOWER_OR_CONTRADICTION",
     _set("goals", 0, "By June 2026, the percentage of students in grades 3-5 scoring Level 3 or 4 on the NYS ELA exam will "
                      "increase from 61% to 50%, and for students with disabilities from 18% to 25%.")),
    ("F05_irrelevant_strategy", "E07", "Key strategy replaced with text unrelated to the need or root cause", "LOWER",
     _set("action_strategy", 0, "Key Strategy 1: The cafeteria will introduce a new lunch menu with more fresh fruit in "
                                "the spring semester.")),
    ("F06_monitoring_removed", "E10", "Implementation monitoring reduced to a vague statement", "LOWER",
     _set("action_monitoring", 0, "The school will monitor progress.")),
    ("F07_formatting_only", "E05", "Same content with whitespace, line breaks and upper-case changes only", "SAME",
     _reformat),
]


def plan_to_doc(plan: dict, dbn: str, priority: str = "P1") -> dict:
    """Build an extraction-shaped document dict (pages, pieces, priorities) from a fictional plan."""
    layout = [("needs", 2), ("goals", 3), ("targets", 3), ("action_strategy", 4), ("action_steps", 4),
              ("action_monitoring", 5), ("family", 5)]
    pieces, k = [], 0
    for sub, page in layout:
        for item in plan.get(sub, []):
            col, txt = (item if isinstance(item, tuple) else (None, item))
            pieces.append({"piece_id": f"p{page:03d}-{k:02d}", "page": page, "printed_label": str(page), "section": "section5",
                           "priority": priority, "subsection": sub, "col_label": col, "text": txt, "template": False})
            k += 1
    pages = [{"page": 1, "printed_label": "1", "section": "front", "priority": None}] + \
            [{"page": n, "printed_label": str(n), "section": "section5", "priority": priority} for n in range(2, 6)]
    pieces.insert(0, {"piece_id": "p001-00", "page": 1, "printed_label": "1", "section": "front", "priority": None,
                      "subsection": None, "col_label": None, "text": f"{SYN_LABEL}. 2025-2026 Comprehensive Educational Plan.",
                      "template": False})
    prs = {priority: {"status": "PRESENT", "source_label": "Priority 1 - All students learn to read well (SYNTHETIC)",
                      "subsections_found": sorted({p["subsection"] for p in pieces if p["subsection"]}), "has_sig": False}}
    return {"extraction_version": "synthetic", "dbn": dbn, "school_name": SYN_LABEL, "accountability_status": "LSI",
            "sha256": sha256_text(json.dumps(plan, sort_keys=True) + dbn), "pages": pages, "pieces": pieces,
            "priorities": prs, "synthetic": True}


def build_model_fixture_docs() -> list[dict]:
    """[{fixture_id, element_id, expected, version: base|variant, doc}]"""
    out = []
    for fid, el, desc, exp, mut in MODEL_FIXTURES:
        for ver, plan in (("base", BASE), ("variant", mut(BASE))):
            dbn = f"SYN-{fid[:3]}-{ver[0].upper()}"
            out.append({"fixture_id": fid, "element_id": el, "description": desc, "expected": exp, "version": ver,
                        "dbn": dbn, "doc": plan_to_doc(plan, dbn)})
    return out


def score_model_fixtures(results: list[dict]) -> list[dict]:
    """results: final evaluation records for fixture docs. Pairs base/variant per model x method x sequence."""
    fx = {f[0]: f for f in MODEL_FIXTURES}
    by = {}
    for r in results:
        if r.get("kind") != "evaluation":
            continue
        fid = next(k for k in fx if r["dbn"].startswith(f"SYN-{k[:3]}"))
        ver = "base" if r["dbn"].endswith("-B") else "variant"
        by.setdefault((fid, r["model_id"], r["method"], r["sequence"]), {})[ver] = r
    rows = []
    for (fid, mid, meth, seq), d in sorted(by.items()):
        b, v = d.get("base"), d.get("variant")
        exp = fx[fid][3]
        lb = (b or {}).get("final", {}) or {}
        lv = (v or {}).get("final", {}) or {}
        ok_b = b is not None and b["status"] in ("COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE")
        ok_v = v is not None and v["status"] in ("COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE")
        res = None
        if ok_b and ok_v:
            sb, sv = lb.get("score"), lv.get("score")
            lev_b, lev_v = lb.get("level"), lv.get("level")
            contra = any(s == "CONTRADICTORY_EVIDENCE" for s in (lv.get("criterion_statuses") or {}).values())
            if exp == "LOWER":
                res = "PASS" if lev_v < lev_b else ("PARTIAL" if sv < sb else "FAIL")
            elif exp == "LOWER_OR_CONTRADICTION":
                res = "PASS" if (lev_v < lev_b or contra) else ("PARTIAL" if sv < sb else "FAIL")
            elif exp == "SAME":
                res = "PASS" if lev_v == lev_b else "FAIL"
        rows.append({"fixture_id": fid, "description": fx[fid][2], "element_id": fx[fid][1], "expected": exp,
                     "model_id": mid, "method": meth, "sequence": seq,
                     "base_status": b["status"] if b else None, "variant_status": v["status"] if v else None,
                     "base_level": lb.get("level"), "variant_level": lv.get("level"), "base_score": lb.get("score"),
                     "variant_score": lv.get("score"), "result": res or "NOT_EVALUABLE",
                     "label": SYN_LABEL})
    return rows


# ----------------------------------------------------------------------------------------------- deterministic cases
def validator_cases(doc: dict) -> list[dict]:
    """Quotation-verification cases against a synthetic doc with known answers (page numbers as in plan_to_doc)."""
    goal = BASE["goals"][0]
    rc = BASE["needs"][1][1]
    return [
        {"case": "exact_quote_correct_page", "quote": goal[:80], "page": 3, "expect_match": "MATCHED", "expect_page": "CORRECT"},
        {"case": "exact_quote_wrong_page", "quote": goal[:80], "page": 5, "expect_match": "MATCHED", "expect_page": "WRONG_PAGE"},
        {"case": "smart_quotes_and_case", "quote": "“" + goal[:60].upper() + "”", "page": 3, "expect_match": "MATCHED",
         "expect_page": "CORRECT"},
        {"case": "extra_whitespace_linebreaks", "quote": goal[:70].replace(" ", "  \n "), "page": 3, "expect_match": "MATCHED",
         "expect_page": "CORRECT"},
        {"case": "ellipsis_join", "quote": rc[:40] + " ... " + rc[-40:], "page": 2, "expect_match": "MATCHED_WITH_ELLIPSIS",
         "expect_page": "CORRECT"},
        {"case": "altered_number", "quote": goal[60:160].replace("42%", "44%"), "page": 3, "expect_match": ["NEAR_MATCH", "PARTIAL_OR_SPLICED"],
         "expect_page": "NOT_FOUND"},
        {"case": "fabricated", "quote": "All teachers attended weekly coaching cycles with the network literacy director.",
         "page": 3, "expect_match": "UNMATCHED", "expect_page": "NOT_FOUND"},
        {"case": "placeholder", "quote": "<exact words from PLAN EVIDENCE>", "page": 3, "expect_match": "PLACEHOLDER_OR_EMPTY",
         "expect_page": "NOT_APPLICABLE"},
        {"case": "column_marker_in_quote", "quote": "⟦Root Cause(s)⟧ " + rc[:60], "page": 2, "expect_match": "MATCHED",
         "expect_page": "CORRECT"},
    ]


def run_validator_cases() -> list[dict]:
    from .common import normalize_for_match
    from .validation import DocIndex, verify_quote

    doc = plan_to_doc(BASE, "SYN-VAL-B")
    idx = DocIndex(doc)
    pk = normalize_for_match(" ".join(p["text"] for p in doc["pieces"]))
    rows = []
    for c in validator_cases(doc):
        r = verify_quote(c["quote"], c["page"], idx, pk, "P1", False)
        rows.append({**c, "got_match": r["match"], "got_page": r["page_status"],
                     "pass": (r["match"] in c["expect_match"] if isinstance(c["expect_match"], list) else r["match"] == c["expect_match"]) and r["page_status"] == c["expect_page"], "label": SYN_LABEL})
    return rows


# ----------------------------------------------------------------------------------------------- Run 3 holdout tests
# "Holdout" tests for the Run 3 focus sections (needs analysis, key strategies, action steps). Each variant changes ONE
# property of the fictional plan: evidence is held out (OMITTED), made to contradict the rest of the plan (CONFLICTING),
# or only reformatted (CONTROL). The expected direction is fixed here, before any model runs. One shared base document
# is rated once per element and condition; every variant is paired with that base rating.
HOLDOUT_VERSION = "holdout-v1"
FOCUS_ELEMENTS_HOLDOUT = ["E02", "E03", "E04", "E07", "E08"]


def _needs_without(label):
    def f(p):
        q = copy.deepcopy(p)
        q["needs"] = [x for x in q["needs"] if x[0] != label]
        return q
    return f


def _needs_replace(label, text):
    def f(p):
        q = copy.deepcopy(p)
        q["needs"] = [(x[0], text) if x[0] == label else x for x in q["needs"]]
        return q
    return f


def _replace_list(sub, items):
    def f(p):
        q = copy.deepcopy(p)
        q[sub] = list(items)
        return q
    return f


def _reformat_only(subs):
    def f(p):
        q = copy.deepcopy(p)
        for k in subs:
            q[k] = [(x[0], "  " + x[1].replace(", ", ",  ").replace(". ", ".\n   ")) if isinstance(x, tuple)
                    else "  " + x.replace(", ", ",  ").replace(". ", ".\n   ") for x in q[k]]
        return q
    return f


# (test_id, element, kind, description, expected, mutate)
HOLDOUT_TESTS = [
    ("H01_root_cause_omitted", "E02", "OMITTED", "Root cause row removed; data trend and priority need remain", "LOWER",
     _needs_without("Root Cause(s)")),
    ("H02_root_cause_conflicting", "E02", "CONFLICTING",
     "Root cause says all teachers already teach phonics daily and are trained, contradicting the stated need", "LOWER_OR_CONTRADICTION",
     _needs_replace("Root Cause(s)", "Classroom observations in 2024-25 showed that all 12 K-2 teachers delivered daily systematic "
                                     "phonics lessons with fidelity, and every teacher completed training in the adopted "
                                     "foundational skills curriculum.")),
    ("H03_priority_need_omitted", "E03", "OMITTED", "Priority need row removed; data trend and root cause remain", "LOWER",
     _needs_without("Priority Need(s)")),
    ("H04_priority_need_conflicting", "E03", "CONFLICTING",
     "Priority need names advanced-math enrichment, which the reading data and root cause do not support", "LOWER_OR_CONTRADICTION",
     _needs_replace("Priority Need(s)", "The school's priority need is enrichment in advanced mathematics for students who already "
                                        "score Level 4.")),
    ("H05_data_trend_omitted", "E04", "OMITTED", "Data trend row removed, so the needs assessment has no data", "LOWER",
     _needs_without("Data Trend(s)")),
    ("H06_data_trend_conflicting", "E04", "CONFLICTING",
     "Data trend shows high and rising reading scores, contradicting the phonics root cause and need", "LOWER_OR_CONTRADICTION",
     _needs_replace("Data Trend(s)", "On the 2024-25 NYS ELA exam, 78% of students in grades 3-5 scored Level 3 or 4, up from 71% in "
                                     "2023-24. Fall 2025 i-Ready diagnostics place 95% of grade 3 students at or above grade level "
                                     "in phonics.")),
    ("H07_strategy_omitted", "E07", "OMITTED", "Key strategy left blank (field label only)", "LOWER",
     _replace_list("action_strategy", ["Key Strategy 1:"])),
    ("H08_strategy_conflicting", "E07", "CONFLICTING",
     "Key strategy cuts phonics instruction while claiming to address inconsistent phonics", "LOWER_OR_CONTRADICTION",
     _replace_list("action_strategy", ["Key Strategy 1: The school will reduce phonics instruction to one lesson per week to make "
                                       "time for test preparation. Root cause addressed: inconsistent phonics instruction and "
                                       "lack of teacher training."])),
    ("H09_action_steps_omitted", "E08", "OMITTED", "Action steps left blank (field label only)", "LOWER",
     _replace_list("action_steps", ["Action Steps:"])),
    ("H10_action_steps_conflicting", "E08", "CONFLICTING",
     "One step says the reading specialist position is vacant all year, contradicting the step that relies on that specialist",
     "LOWER_OR_CONTRADICTION",
     lambda p: {**copy.deepcopy(p), "action_steps": p["action_steps"] + [
         "September 2025: The reading specialist position is vacant for 2025-26 and will not be filled this year."]}),
    ("H11_action_steps_vague", "E08", "OMITTED", "Dates, owners and frequency removed from every action step", "LOWER",
     _replace_list("action_steps", ["Teachers will receive training.", "Phonics lessons will be delivered.",
                                    "Intervention groups will begin."])),
    ("H12_needs_formatting_control", "E04", "CONTROL", "Needs assessment reformatted only (spacing and line breaks)", "SAME",
     _reformat_only(["needs"])),
    ("H13_actions_formatting_control", "E08", "CONTROL", "Strategy and action steps reformatted only", "SAME",
     _reformat_only(["action_strategy", "action_steps"])),
]
HOLDOUT_BASE_DBN = "SYN-HBASE"


def build_holdout_docs() -> list[dict]:
    """[{test_id or None (base), element_ids, kind, expected, dbn, doc}] - one base doc plus one doc per test."""
    out = [{"test_id": None, "element_ids": FOCUS_ELEMENTS_HOLDOUT, "kind": "BASE", "expected": None,
            "description": "Unchanged fictional plan (base for every holdout test)", "dbn": HOLDOUT_BASE_DBN,
            "doc": plan_to_doc(BASE, HOLDOUT_BASE_DBN)}]
    for tid, el, kind, desc, exp, mut in HOLDOUT_TESTS:
        dbn = f"SYN-{tid[:3]}"
        out.append({"test_id": tid, "element_ids": [el], "kind": kind, "expected": exp, "description": desc, "dbn": dbn,
                    "doc": plan_to_doc(mut(BASE), dbn)})
    return out


def score_holdout_tests(results: list[dict]) -> list[dict]:
    """Pair each variant rating with the base rating of the same element, model, method and sequence."""
    tests = {f"SYN-{t[0][:3]}": t for t in HOLDOUT_TESTS}
    base = {(r["element_id"], r["model_id"], r["method"], r["sequence"]): r for r in results
            if r.get("kind") == "evaluation" and r["dbn"] == HOLDOUT_BASE_DBN}
    ok = ("COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE")
    rows = []
    for r in results:
        if r.get("kind") != "evaluation" or r["dbn"] not in tests:
            continue
        tid, el, kind, desc, exp, _ = tests[r["dbn"]]
        b = base.get((el, r["model_id"], r["method"], r["sequence"]))
        fb, fv = ((b or {}).get("final") or {}), (r.get("final") or {})
        sts = list((fv.get("criterion_statuses") or {}).values())
        flagged_contra = "CONTRADICTORY_EVIDENCE" in sts
        flagged_missing = "INSUFFICIENT_EVIDENCE" in sts
        # a contradiction flag counts only if the base rating did not already carry it
        base_contra = "CONTRADICTORY_EVIDENCE" in list((fb.get("criterion_statuses") or {}).values())
        new_contra = flagged_contra and not base_contra
        res, why = "NOT_EVALUABLE", "base or variant has no valid score"
        if b is not None and b["status"] in ok and r["status"] in ok:
            lb, lv, sb, sv = fb.get("level"), fv.get("level"), fb.get("score"), fv.get("score")
            if exp == "LOWER":
                res = "PASS" if lv < lb else ("PARTIAL" if sv < sb else "FAIL")
                why = f"level {lb}->{lv}, score {sb}->{sv}"
            elif exp == "LOWER_OR_CONTRADICTION":
                res = "PASS" if (lv < lb or new_contra) else ("PARTIAL" if sv < sb else "FAIL")
                why = f"level {lb}->{lv}, score {sb}->{sv}" + ("; contradiction flagged" if new_contra else
                                                               "; contradiction already flagged in base" if flagged_contra else "")
            elif exp == "SAME":
                res = "PASS" if lv == lb else "FAIL"
                why = f"level {lb}->{lv} (formatting only)"
        rows.append({"test_id": tid, "holdout_version": HOLDOUT_VERSION, "element_id": el, "kind": kind, "description": desc,
                     "expected": exp, "model_id": r["model_id"], "model_wave": r.get("model_wave"), "method": r["method"],
                     "sequence": r["sequence"], "base_status": b["status"] if b else None, "variant_status": r["status"],
                     "base_level": fb.get("level"), "variant_level": fv.get("level"), "base_score": fb.get("score"),
                     "variant_score": fv.get("score"), "flagged_contradiction": flagged_contra,
                     "base_flagged_contradiction": base_contra,
                     "flagged_insufficient": flagged_missing, "result": res, "result_detail": why,
                     "base_eval_id": b["eval_id"] if b else None, "variant_eval_id": r["eval_id"], "label": SYN_LABEL})
    return rows
