"""Load and validate the two supplied rubrics without altering them.

* ``original_rubric.pdf`` -> structured JSON of the 12 criteria and their exact Level 1-4 descriptors
  (parsed from word positions and the table rulings; wording is cross-checked against the
  "Official Parent Descriptor" column of the detailed rubric and against the raw PDF text).
* ``detailed_rubric.xlsx`` -> structured JSON of the 57 operational subcriteria x 4 levels, read cell by cell.

Derived JSON is written separately under ``config/``; the source files are opened read-only.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

from .common import normalize_for_match, sha256_file

ELEMENTS = OrderedDict([
    ("E01", "Data Trends"),
    ("E02", "Root Cause"),
    ("E03", "Priority Need"),
    ("E04", "Needs Assessment: Overall"),
    ("E05", "SMART Goals"),
    ("E06", "Progress Targets & Key Performance Indicators (KPIs)"),
    ("E07", "Key Strategies"),
    ("E08", "Action Steps"),
    ("E09", "SIG Expenditures for TSI, ATSI and CSI schools"),
    ("E10", "Implementation Monitoring"),
    ("E11", "Family & Community Engagement"),
    ("E12", "Action Steps: Overall"),
])
# Row order in the original PDF table, with the section each row sits under.
ORIGINAL_ROW_ORDER = [
    ("E01", "Needs Assessment"), ("E02", "Needs Assessment"), ("E03", "Needs Assessment"), ("E04", "Needs Assessment"),
    ("E05", "Annual Goals"), ("E06", "Annual Goals"),
    ("E07", "Action Steps"), ("E08", "Action Steps"), ("E09", "Action Steps"), ("E10", "Action Steps"),
    ("E11", "Action Steps"), ("E12", "Action Steps"),
]
LEVEL_LABELS = {1: "Revision Required", 2: "Meets Minimum Expectations", 3: "Promising", 4: "Advanced"}
PRIORITIES = OrderedDict([
    ("P1", "Reading and literacy"),
    ("P2", "Physical and emotional safety"),
    ("P3", "High-quality academic experiences"),
    ("P4", "Graduation, college and career readiness"),
    ("P5", "Family engagement and responsiveness"),
    ("ATT", "Attendance and chronic absenteeism"),
    ("SWD", "High-quality, inclusive and accessible learning for students with disabilities"),
])


def _cluster(values, tol=4.0):
    vals = sorted(values)
    groups: list[list[float]] = []
    for v in vals:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [(g[0], g[-1]) for g in groups]


def _join_words(words) -> str:
    """Join words of one cell in reading order; repair end-of-line hyphenation only for word-hyphen-word."""
    lines: list[list] = []
    for w in sorted(words, key=lambda w: (round(w[1], 0), w[0])):
        if lines and abs(w[1] - lines[-1][0][1]) < 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    out = ""
    for ln in lines:
        text = " ".join(x[4] for x in sorted(ln, key=lambda x: x[0]))
        if out.endswith("-") and re.search(r"[A-Za-z]-$", out) and text[:1].islower():
            out += text
        else:
            out = (out + " " + text).strip()
    return re.sub(r"\s+", " ", out).strip()


def parse_original_rubric(pdf_path: str | Path) -> dict:
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    preamble_words, rows = [], []
    for pno, page in enumerate(doc):
        words = page.get_text("words")
        hseg, vs = [], []
        for dr in page.get_drawings():
            for it in dr["items"]:
                if it[0] == "l":
                    a, b = it[1], it[2]
                    if abs(a.y - b.y) < 1:
                        hseg.append((a.y, min(a.x, b.x), max(a.x, b.x)))
                    elif abs(a.x - b.x) < 1:
                        vs.append(a.x)
                elif it[0] == "re":
                    r = it[1]
                    if r.height < 2.5:
                        hseg.append((r.y0, r.x0, r.x1))
                    if r.width < 2.5:
                        vs.append(r.x0)
        # keep only horizontal rulings that span the table (union coverage > 500pt), not link underlines
        hs = []
        for y0c, y1c in _cluster([h[0] for h in hseg], 1.5):
            segs = [h for h in hseg if y0c - 0.01 <= h[0] <= y1c + 0.01]
            cover = max(h[2] for h in segs) - min(h[1] for h in segs)
            if cover > 500:
                hs.extend(h[0] for h in segs)
        vcols = _cluster(vs, 9)
        if len(vcols) < 6:
            raise ValueError(f"original rubric page {pno+1}: could not find 5 table columns ({vcols})")
        edges = [vcols[0][0]] + [(g[0] + g[1]) / 2 for g in vcols[1:-1]] + [vcols[-1][1]]
        hrows = [(a + b) / 2 for a, b in _cluster(hs, 3)]
        top, bottom = hrows[0], hrows[-1]
        if pno == 0:
            preamble_words = [w for w in words if w[3] < top - 20]
        # Section headings sit outside the table (between tables) on the left margin.
        for i in range(len(hrows) - 1):
            y0, y1 = hrows[i], hrows[i + 1]
            cells = [[] for _ in range(5)]
            for w in words:
                cy = (w[1] + w[3]) / 2
                cx = (w[0] + w[2]) / 2
                if y0 < cy < y1 and edges[0] - 2 <= cx <= edges[-1] + 2:
                    col = max(0, min(4, sum(1 for e in edges[1:-1] if cx > e)))
                    cells[col].append(w)
            texts = [_join_words(c) for c in cells]
            if not any(texts):
                continue
            if texts[1].startswith("Level 1") or "Level 2 – Meets" in texts[2] or texts[3].startswith("Level 3"):
                continue  # header row
            if " ".join(t for t in texts if t) in ("Needs Assessment", "Annual Goals", "Action Steps", "Action Plan"):
                continue  # section title between tables
            rows.append({"page": pno + 1, "label": texts[0], "levels": texts[1:]})
    # Merge continuation rows (no label) into previous row; detect "section title" rows outside rubric rows.
    merged = []
    for r in rows:
        if not r["label"] and merged:
            for k in range(4):
                if r["levels"][k]:
                    merged[-1]["levels"][k] = (merged[-1]["levels"][k] + " " + r["levels"][k]).strip()
            merged[-1]["pages"].append(r["page"])
        elif r["label"] in ("Needs Assessment", "Annual Goals", "Action Steps") and not any(r["levels"]):
            continue
        else:
            merged.append({"label": r["label"], "levels": list(r["levels"]), "pages": [r["page"]]})
    if len(merged) != 12:
        raise ValueError(f"original rubric: expected 12 criteria rows, found {len(merged)}: {[m['label'] for m in merged]}")
    criteria = OrderedDict()
    for (eid, section), m in zip(ORIGINAL_ROW_ORDER, merged):
        criteria[eid] = {
            "element_id": eid,
            "element_name": ELEMENTS[eid],
            "source_label": m["label"],
            "rubric_section": section,
            "pages": sorted(set(m["pages"])),
            "levels": {str(k + 1): m["levels"][k] for k in range(4)},
        }
    preamble = _join_words(preamble_words)
    return {"source_file": Path(pdf_path).name, "sha256": sha256_file(pdf_path), "preamble": preamble,
            "level_labels": {str(k): v for k, v in LEVEL_LABELS.items()}, "criteria": criteria}


def _scope_code(text: str) -> str:
    t = text.lower()
    if t.startswith("attendance"):
        return "ATT_ONLY"
    if t.startswith("high quality inclusive"):
        return "SWD_ONLY"
    if t.startswith("sig-funded"):
        return "SIG_PRIORITY"
    if t.startswith("whole plan"):
        return "WHOLE_PLAN"
    if t.startswith("per priority"):
        return "PER_PRIORITY"
    raise ValueError(f"unrecognised applicability text: {text!r}")


def parse_detailed_rubric(xlsx_path: str | Path) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    recs = [dict(zip(header, [("" if v is None else str(v)) for v in r])) for r in rows[1:] if any(r)]
    subs: "OrderedDict[str, dict]" = OrderedDict()
    for r in recs:
        sid = r["Subcriterion ID"].strip()
        pid = r["Parent Criterion ID"].strip()
        eid = "E" + pid.split("R")[-1].zfill(2)
        s = subs.setdefault(sid, {
            "subcriterion_id": sid, "parent_criterion_id": pid, "element_id": eid,
            "rubric_section": r["Rubric Section"], "criterion": r["Criterion"], "subcriterion": r["Subcriterion"],
            "applicability_text": r["Applicability / Scope"], "scope_code": _scope_code(r["Applicability / Scope"]),
            "comment_bank_ids": r["Comment Bank IDs"], "official_rubric_page": r["Official Rubric Page"],
            "authority": r["Authority"], "ai_evaluation_rule": r["AI Evaluation Rule"], "levels": OrderedDict(),
        })
        lvl = int(float(r["Score"]))
        s["levels"][str(lvl)] = {
            "record_id": r["Record ID"], "scoring_level": r["Scoring Level"],
            "detailed_descriptor": r["Detailed Scoring Descriptor"], "evidence_required": r["Evidence Required"],
            "scoring_boundary": r["Scoring Boundary"], "official_parent_descriptor": r["Official Parent Descriptor"],
        }
    by_element = OrderedDict((e, [s["subcriterion_id"] for s in subs.values() if s["element_id"] == e]) for e in ELEMENTS)
    return {"source_file": Path(xlsx_path).name, "sha256": sha256_file(xlsx_path), "columns": header,
            "n_records": len(recs), "subcriteria": subs, "by_element": by_element}


def validate_rubrics(orig: dict, det: dict) -> dict:
    """Structural checks + traceability between detailed subcriteria and the original descriptors. Never edits sources."""
    issues, checks = [], []
    oc = orig["criteria"]
    checks.append(("original has 12 criteria", len(oc) == 12))
    checks.append(("original has 4 levels for every criterion", all(len(c["levels"]) == 4 and all(c["levels"].values()) for c in oc.values())))
    overall = [e for e, c in oc.items() if c["source_label"].strip().lower() == "overall"]
    checks.append(("original has exactly two 'Overall' rows (E04 needs-assessment, E12 action-steps/whole plan)", overall == ["E04", "E12"]))
    checks.append(("detailed has 228 records", det["n_records"] == 228))
    checks.append(("detailed subcriteria all have levels 1-4", all(sorted(s["levels"]) == ["1", "2", "3", "4"] for s in det["subcriteria"].values())))
    checks.append(("every element has >=1 detailed subcriterion", all(det["by_element"][e] for e in ELEMENTS)))
    lab_ok = all(lv["scoring_level"] == LEVEL_LABELS[int(k)] for s in det["subcriteria"].values() for k, lv in s["levels"].items())
    checks.append(("detailed level labels match official ratings 1-4", lab_ok))
    # Criterion name mapping
    for e, sids in det["by_element"].items():
        names = {det["subcriteria"][s]["criterion"] for s in sids}
        if e in ("E04", "E12"):
            ok = names == {"Overall"}
        else:
            ok = any(normalize_for_match(n) == normalize_for_match(ELEMENTS[e]) for n in names)
        if not ok:
            issues.append(f"{e}: detailed criterion names {names} do not match element name {ELEMENTS[e]!r}")
    # Traceability: official parent descriptors in the detailed file vs. the PDF wording
    trace = []
    for e, sids in det["by_element"].items():
        for k in "1234":
            pdf_txt = normalize_for_match(oc[e]["levels"][k])
            parents = {normalize_for_match(det["subcriteria"][s]["levels"][k]["official_parent_descriptor"]) for s in sids}
            match = all(p == pdf_txt for p in parents)
            near = all((p in pdf_txt) or (pdf_txt in p) for p in parents)
            trace.append({"element_id": e, "level": int(k), "pdf_descriptor": oc[e]["levels"][k],
                          "n_parent_variants": len(parents), "exact_match": match, "containment_match": near})
            if not match:
                issues.append(f"{e} L{k}: official parent descriptor in detailed rubric differs from PDF wording"
                              f" ({'containment' if near else 'different'})")
    checks.append(("all parent descriptors trace to PDF wording (normalised exact or containment)",
                   all(t["exact_match"] or t["containment_match"] for t in trace)))
    return {"checks": [{"check": c, "passed": bool(p)} for c, p in checks], "issues": issues, "traceability": trace,
            "all_passed": all(p for _, p in checks)}


def verify_original_against_raw_text(orig: dict, pdf_path: str | Path) -> list[dict]:
    """Each descriptor's words must appear, in order, in the PDF's raw word stream (guards against mis-parsed cells)."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    stream = normalize_for_match(" ".join(w[4] for p in doc for w in p.get_text("words")))
    out = []
    for e, c in orig["criteria"].items():
        for k, txt in c["levels"].items():
            toks = normalize_for_match(txt).split()
            # verify by sliding 6-word windows (tables wrap lines; columns interleave in the raw stream)
            windows = [" ".join(toks[i:i + 4]) for i in range(0, max(1, len(toks) - 3), 4)]
            found = sum(1 for w in windows if w in stream)
            out.append({"element_id": e, "level": int(k), "n_windows": len(windows), "windows_found": found,
                        "ratio": round(found / max(1, len(windows)), 3)})
    return out


# ------------------------------------------------------------------------------------------------ scope map
SCOPE_MAP_VERSION = "scope-v1"


def scope_map() -> dict:
    """Versioned element scope/applicability map (rubric-derived; not tuned on results)."""
    per = "per_priority"
    m = OrderedDict()
    for e in ELEMENTS:
        m[e] = {"element_id": e, "element_name": ELEMENTS[e], "scope": per,
                "rationale": "Original rubric: 'teams should self-assess each priority'; detailed rubric scope 'Per priority'."}
    m["E04"]["rationale"] = ("Needs Assessment 'Overall' row; detailed rubric CEP-R04 is scoped 'Per priority' "
                             "(coherence of data trends, root causes and priority need within each priority).")
    m["E09"].update(scope="per_priority_sig", rationale=(
        "Detailed rubric: 'SIG-funded TSI, ATSI or CSI schools; assess relevant priority; N/A if confirmed no SIG funding.' "
        "Evaluated for each priority containing a 'School Improvement Grant (SIG) Expenditures' section in a TSI/ATSI/CSI plan; "
        "LSI plans are NOT_APPLICABLE; unknown/ambiguous designation -> APPLICABILITY_UNKNOWN."))
    m["E12"].update(scope="whole_plan", rationale=(
        "Original rubric: 'review the Overall section under Action Steps after the full plan has been written to assess the plan "
        "as a whole'; detailed rubric CEP-R12 scope 'Whole plan'. Evaluated once per document and condition."))
    return {"version": SCOPE_MAP_VERSION, "elements": m,
            "priority_rules": {
                "PRESENT": "Section 5 priority heading found with page content -> evaluate per-priority elements.",
                "NOT_IN_PLAN_TEMPLATE": "Priority absent from the plan's own table of contents and body (template customised by "
                                        "accountability status / grade span) -> NOT_APPLICABLE, documented.",
                "EXPECTED_SECTION_MISSING": "Priority listed in the plan's table of contents but not located in the body -> not scored; "
                                            "flagged EXPECTED_SECTION_MISSING for human review (not N/A, not zero).",
            },
            "subcriterion_rules": {
                "PER_PRIORITY": "all priorities", "ATT_ONLY": "ATT priority only", "SWD_ONLY": "SWD priority only",
                "SIG_PRIORITY": "E09 SIG units only", "WHOLE_PLAN": "E12 only"}}


def applicable_subcriteria(det: dict, element_id: str, priority_id: str | None) -> list[str]:
    out = []
    for sid in det["by_element"][element_id]:
        code = det["subcriteria"][sid]["scope_code"]
        if code in ("PER_PRIORITY", "SIG_PRIORITY", "WHOLE_PLAN"):
            out.append(sid)
        elif code == "ATT_ONLY" and priority_id == "ATT":
            out.append(sid)
        elif code == "SWD_ONLY" and priority_id == "SWD":
            out.append(sid)
    return out
