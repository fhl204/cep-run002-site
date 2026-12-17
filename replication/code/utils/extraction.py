"""PDF extraction, Section 5 segmentation, template-boilerplate marking and evidence packing.

Text is extracted once per document (PyMuPDF block geometry), cached as JSON and reused by every
model/method/sequence.  Multi-column table rows are re-ordered cell by cell (column-major within a ruled
row) so that a table cell is contiguous text; column labels are inserted as clearly delimited markers ⟦...⟧
which the quotation checker strips.  PDF text is treated as untrusted data and never executed.
"""
from __future__ import annotations

import re
from collections import Counter, OrderedDict
from pathlib import Path

from .common import normalize_for_match, read_json, sha256_file, write_json

EXTRACTION_VERSION = "extract-v1.3"   # v1.3: keeps native page text for dual-reading quote verification
FOOTER_RE = re.compile(r"^\s*DBN:\s*\S+\s*\n\s*(\d+)\s+of\s+(\d+)", re.S)
SEC5_RE = re.compile(r"^\s*Section 5:\s*(.+)", re.S)
OTHER_SECTION_RE = re.compile(r"^\s*(Section [1-46-9][0-9]?:|Title I Program Information|Title III|Language Allocation Policy|"
                              r"Submission Assurances|LTI Overview|Appendi)", re.S)

PRIORITY_PATTERNS = [
    ("P1", re.compile(r"Priority\s*1\b")),
    ("P2", re.compile(r"Priority\s*2\b")),
    ("P3", re.compile(r"Priority\s*3\b")),
    ("P4", re.compile(r"Priority\s*4\b")),
    ("P5", re.compile(r"Priority\s*5\b")),
    ("ATT", re.compile(r"Attendance\s*/\s*Chronic", re.I)),
    ("SWD", re.compile(r"High Quality Inclusive", re.I)),
]
AREA_PREFIX = r"(?:Priority\s*[1-5]|Attendance\s*/\s*Chronic\s+Absenteeism|High Quality Inclusive\s*&\s*Accessible Learning for\s+Students with\s+Disabilities)"
SUBSECTION_PATTERNS = [
    ("needs", re.compile(AREA_PREFIX + r"\s+Data Trends,\s*Root", re.I)),
    ("goals", re.compile(AREA_PREFIX + r"\s+SMART Goal", re.I)),
    ("targets", re.compile(AREA_PREFIX + r"\s+Progress Measures and Targets", re.I)),
    ("action_strategy", re.compile(AREA_PREFIX + r"\s+Action Plan", re.I)),
    ("family", re.compile(AREA_PREFIX + r"\s+Family and Community Engagement", re.I)),
    ("budget", re.compile(AREA_PREFIX + r"\s+Budget and Resources", re.I)),
    ("sig", re.compile(r"^\s*School Improvement Grant \(SIG\) Expenditures", re.I)),
    ("goals", re.compile(r"^\s*" + AREA_PREFIX + r"\s*$", re.I)),  # goal-intro page heading ("Priority 1")
]
INNER_ACTION = [
    ("action_steps", re.compile(r"^\s*Action Steps\s*:?\s*(\n|$)", re.I)),
    ("action_monitoring", re.compile(r"^\s*Implementation Monitoring\s*:", re.I)),
    ("action_strategy", re.compile(r"^\s*Key Strategy\s*\d", re.I)),
]
SUBSECTION_LABELS = {
    "needs": "Data Trends, Root Causes and Priority Needs", "goals": "SMART Goal(s)", "targets": "Progress Measures and Targets",
    "action_strategy": "Action Plan: Key Strategy / Root Cause Addressed", "action_steps": "Action Plan: Action Steps",
    "action_monitoring": "Action Plan: Implementation Monitoring", "family": "Family and Community Engagement",
    "budget": "Budget and Resources", "sig": "School Improvement Grant (SIG) Expenditures", "summary": "Section 4: School Summary",
}
NEEDS_COLUMNS = ["Data Trend(s)", "Root Cause(s)", "Priority Need(s)"]


def _clean(t: str) -> str:
    t = t.replace(" ", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", " ", t)
    return t.strip()


def _rulings(page, min_w: float) -> list[float]:
    ys = []
    for dr in page.get_drawings():
        for it in dr["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1.0 and abs(a.x - b.x) >= min_w:
                    ys.append(a.y)
            elif it[0] == "re":
                r = it[1]
                if r.height < 2.5 and r.width >= min_w:
                    ys.append(r.y0)
                elif r.width >= min_w and r.height > 2.5:  # cell rectangles: top and bottom edges
                    ys.extend([r.y0, r.y1])
    ys.sort()
    out = []
    for y in ys:
        if not out or y - out[-1] > 2:
            out.append(y)
    return out


def _page_pieces(page) -> tuple[list[dict], str | None, str | None]:
    """Return ordered text pieces for one page, plus printed page label and footer total."""
    W = page.rect.width
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    printed, total = None, None
    content = []
    for b in blocks:
        m = FOOTER_RE.match(b[4])
        if m and b[1] > page.rect.height * 0.85:
            printed, total = m.group(1), m.group(2)
            continue
        content.append(b)
    rulings = _rulings(page, W * 0.4)
    content.sort(key=lambda b: (b[1], b[0]))
    # 1) horizontal bands: blocks whose vertical extents overlap belong to the same band
    bands: list[list] = []
    for b in content:
        if bands and b[1] < max(x[3] for x in bands[-1]) - 1.0:
            bands[-1].append(b)
        else:
            bands.append([b])

    def ncols(band):
        xs = sorted(x[0] for x in band)
        c = 1
        for a, b2 in zip(xs, xs[1:]):
            if b2 - a >= 25:
                c += 1
        return c

    # 2) consecutive multi-column bands not separated by a horizontal ruling form one table region (one table row)
    regions: list[tuple[bool, list]] = []
    for band in bands:
        multi = ncols(band) > 1
        top = min(x[1] for x in band)
        if multi and regions and regions[-1][0]:
            prev_bottom = max(x[3] for x in regions[-1][1])
            if not any(prev_bottom - 1 <= y <= top + 1 for y in rulings):
                regions[-1][1].extend(band)
                continue
        regions.append((multi, list(band)))
    pieces = []
    for multi, reg in regions:
        if not multi:
            for b in sorted(reg, key=lambda b: (b[1], b[0])):
                pieces.append({"text": _clean(b[4]), "col": None, "ncols": 1, "y": round(b[1], 1)})
            continue
        cols: list[list] = []
        for b in sorted(reg, key=lambda b: b[0]):
            for c in cols:
                if abs(c[0][0] - b[0]) < 25:
                    c.append(b)
                    break
            else:
                cols.append([b])
        cols.sort(key=lambda c: min(b[0] for b in c))
        for k, c in enumerate(cols):
            txt = " ".join(_clean(b[4]) for b in sorted(c, key=lambda b: b[1]))
            pieces.append({"text": txt, "col": k, "ncols": len(cols), "y": round(min(b[1] for b in c), 1)})
    return pieces, printed, total


def _columns_overlap(cols) -> bool:
    spans = [(min(b[1] for b in c), max(b[3] for b in c)) for c in cols]
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            a, b = spans[i], spans[j]
            if min(a[1], b[1]) - max(a[0], b[0]) > 4:
                return True
    return False


def _priority_of(text: str) -> str | None:
    for pid, rx in PRIORITY_PATTERNS:
        if rx.search(text[:160]):
            return pid
    return None


def extract_document(pdf_path: str | Path, dbn: str | None = None) -> dict:
    import pymupdf

    pdf_path = Path(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    pages, pieces = [], []
    toc_priorities: list[str] = []
    toc_labels: dict[str, str] = {}
    state = {"section": "front", "priority": None, "sub": None}
    accountability, grades, school_name = None, None, None
    sec5_seen = OrderedDict()
    for pno in range(doc.page_count):
        page = doc[pno]
        pp, printed, total = _page_pieces(page)
        raw_text = page.get_text()
        n_chars = sum(len(p["text"]) for p in pp)
        is_toc = "Table of Contents" in raw_text[:400] or (pno < 4 and raw_text.count("Section 5:") >= 3)
        if is_toc:
            for m in re.finditer(r"Section 5:\s*([^\n]+)", raw_text):
                pid = _priority_of(m.group(1))
                if pid and pid not in toc_priorities:
                    toc_priorities.append(pid)
                    toc_labels[pid] = m.group(1).strip()
        if pno == 0:
            nm = re.search(r"SCHOOL NAME\s*\n\s*(.+)", raw_text)
            school_name = nm.group(1).strip() if nm else None
        m = re.search(r"Accountability Status:\s*([A-Za-z\- ]+?)\s*(\n|$)", raw_text)
        if m and accountability is None:
            accountability = m.group(1).strip()
        g = re.search(r"Grades Served:\s*\n?\s*([^\n]+)", raw_text)
        if g and grades is None:
            grades = g.group(1).strip()
        first = pp[0]["text"] if pp else ""
        if not is_toc:
            ms = SEC5_RE.match(first)
            if ms:
                pid = _priority_of(ms.group(1))
                state.update(section="section5", priority=pid, sub="needs")
                if pid and pid not in sec5_seen:
                    sec5_seen[pid] = {"source_label": ms.group(1).strip(), "start_page": pno + 1}
            elif OTHER_SECTION_RE.match(first):
                sec = re.match(r"\s*(Section \d+|[A-Za-z ]+)", first).group(1).strip()
                state.update(section="section4" if sec == "Section 4" else sec.lower().replace(" ", "_"), priority=None, sub=None)
        page_rec = {"page": pno + 1, "printed_label": printed, "printed_total": total, "n_chars": n_chars,
                    "section": state["section"], "priority": state["priority"], "native_text": raw_text}
        pages.append(page_rec)
        for i, p in enumerate(pp):
            t = p["text"]
            if state["section"] == "section5":
                for sub, rx in SUBSECTION_PATTERNS:
                    if rx.search(t[:200]) and len(t) < 260:
                        state["sub"] = sub
                        break
                if state["sub"] and state["sub"].startswith("action"):
                    for sub, rx in INNER_ACTION:
                        if rx.match(t):
                            state["sub"] = sub
                            break
            sub = state["sub"] if state["section"] == "section5" else ("summary" if state["section"] == "section4" else None)
            col_label = None
            if p["col"] is not None:
                if sub == "needs" and p["ncols"] == 3:
                    col_label = NEEDS_COLUMNS[p["col"]]
                else:
                    col_label = f"column {p['col'] + 1} of {p['ncols']}"
            pieces.append({"piece_id": f"p{pno + 1:03d}-{i:02d}", "page": pno + 1, "printed_label": printed,
                           "section": state["section"], "priority": state["priority"] if state["section"] == "section5" else None,
                           "subsection": sub, "col_label": col_label, "text": t})
    for pid, info in sec5_seen.items():
        info["end_page"] = max(p["page"] for p in pages if p["priority"] == pid)
        info["subsections_found"] = sorted({x["subsection"] for x in pieces if x["priority"] == pid and x["subsection"]})
    # Priority applicability per the versioned scope rules
    priorities = OrderedDict()
    for pid in ["P1", "P2", "P3", "P4", "P5", "ATT", "SWD"]:
        if pid in sec5_seen:
            content_chars = sum(len(x["text"]) for x in pieces if x["priority"] == pid)
            priorities[pid] = {"status": "PRESENT", "source_label": sec5_seen[pid]["source_label"],
                               "toc_label": toc_labels.get(pid), "pages": [sec5_seen[pid]["start_page"], sec5_seen[pid]["end_page"]],
                               "subsections_found": sec5_seen[pid]["subsections_found"], "content_chars": content_chars,
                               "has_sig": "sig" in sec5_seen[pid]["subsections_found"]}
        elif pid in toc_priorities:
            priorities[pid] = {"status": "EXPECTED_SECTION_MISSING", "toc_label": toc_labels.get(pid),
                               "rationale": "Listed in the plan's table of contents but no Section 5 heading located in the body."}
        else:
            priorities[pid] = {"status": "NOT_IN_PLAN_TEMPLATE",
                               "rationale": "Not listed in the plan's table of contents and not found in the body."}
    low_text = [p["page"] for p in pages if p["section"] == "section5" and p["n_chars"] < 30]
    image_low_text = [n for n in low_text if len(doc[n - 1].get_images()) > 0]
    out = {
        "extraction_version": EXTRACTION_VERSION, "file_name": pdf_path.name, "sha256": sha256_file(pdf_path), "dbn": dbn,
        "school_name": school_name, "page_count": doc.page_count, "accountability_status": accountability,
        "grades_served": grades, "toc_priorities": toc_priorities, "priorities": priorities, "pages": pages, "pieces": pieces,
        "quality": {"section5_pages": sum(1 for p in pages if p["section"] == "section5"),
                    "section5_chars": sum(len(x["text"]) for x in pieces if x["section"] == "section5"),
                    "blank_section5_pages": [n for n in low_text if n not in image_low_text],
                    "possible_scanned_section5_pages": image_low_text, "ocr_used": False,
                    "ocr_note": ("Image-bearing low-text Section 5 pages found; OCR not available (tesseract not installed) - "
                                 "flagged for review." if image_low_text else "No image-only Section 5 pages; OCR not needed.")},
    }
    doc.close()
    return out


# ------------------------------------------------------------------------------- template boilerplate
def build_template_set(extracted: list[dict], min_share: float = 0.25, long_len: int = 40) -> dict:
    """Template (iPlan form guidance) detection from the sampled plans themselves.

    Long paragraphs (>= long_len chars) repeated verbatim in >= min_share of plans are template guidance.  Shorter frequent
    pieces count as template only when they are fragments of that guidance (wrapped direction lines); very short values
    such as "n/a" are never treated as template because they are school-entered content.
    """
    df = Counter()
    for d in extracted:
        df.update({normalize_for_match(p["text"]) for p in d["pieces"] if len(p["text"].strip()) > 5})
    n = len(extracted)
    thr = max(2, min_share * n)
    long_t = {t for t, c in df.items() if c >= thr and len(t) >= long_len}
    blob = " \u2016 ".join(sorted(long_t))
    short_t = {t for t, c in df.items() if c >= thr and 5 < len(t) < long_len and t in blob}
    tmpl = sorted(long_t | short_t)
    return {"min_share": min_share, "long_len": long_len, "n_documents": n, "n_template_paragraphs": len(tmpl), "texts": tmpl}


def mark_template(doc: dict, template: dict) -> dict:
    tset = set(template["texts"])
    for p in doc["pieces"]:
        p["template"] = normalize_for_match(p["text"]) in tset
    sec5 = [p for p in doc["pieces"] if p["section"] == "section5"]
    doc["quality"]["section5_school_chars"] = sum(len(p["text"]) for p in sec5 if not p["template"])
    for pid, info in doc["priorities"].items():
        if info["status"] == "PRESENT":
            info["school_content_chars"] = sum(len(p["text"]) for p in sec5 if p["priority"] == pid and not p["template"])
    return doc


# ------------------------------------------------------------------------------- canonical retrieval map
# Rubric-independent element -> source mapping (same for M1-M4 and every model).
RETRIEVAL_MAP_VERSION = "retrieval-v1"
RETRIEVAL_MAP = {
    "E01": {"primary": ["needs"], "secondary": []},
    "E02": {"primary": ["needs"], "secondary": []},
    "E03": {"primary": ["needs"], "secondary": []},
    "E04": {"primary": ["needs"], "secondary": ["goals"]},
    "E05": {"primary": ["goals"], "secondary": ["needs"]},
    "E06": {"primary": ["targets"], "secondary": ["goals"]},
    "E07": {"primary": ["action_strategy"], "secondary": ["needs"]},
    "E08": {"primary": ["action_steps", "action_strategy"], "secondary": []},
    "E09": {"primary": ["sig"], "secondary": ["action_strategy"]},
    "E10": {"primary": ["action_monitoring"], "secondary": ["targets"]},
    "E11": {"primary": ["family"], "secondary": ["action_strategy"]},
    "E12": {"primary": ["summary", "budget", "action_strategy", "goals"], "secondary": [], "whole_plan": True},
}
FIELD_LABELS = {"Target Population", "Baseline Data", "SMART Goal", "Start Date", "End Date", "Partners/CBOs Leveraged",
                "Human Resources", "Instructional Resources", "Schedule Adjustments", "Other Resources Needed", "Action Steps",
                "Detailed Description of Activities", "Evidence-Based Intervention Category",
                "Strategies to Support Family & Community Engagement"}
SHORT_LABEL_KEEP = 60  # template field labels shorter than this are kept as structure ("Baseline:", "Key Strategy 1 ...")


def collect_pieces(doc: dict, element_id: str, priority_id: str | None) -> tuple[list[dict], list[dict]]:
    spec = RETRIEVAL_MAP[element_id]

    def usable(p):
        # template guidance paragraphs are dropped; short template field labels ("Baseline:") are kept as structure
        if not p.get("template"):
            return True
        t = p["text"].strip()
        return len(t) < SHORT_LABEL_KEEP and (t.endswith(":") or t in FIELD_LABELS)

    if spec.get("whole_plan"):
        prim = []
        for sub in spec["primary"]:
            if sub == "summary":
                prim.extend(p for p in doc["pieces"] if p["subsection"] == "summary" and usable(p))
                continue
            # round-robin across priorities so no single priority dominates the whole-plan budget
            by_pr = OrderedDict((pid, [p for p in doc["pieces"] if p["priority"] == pid and p["subsection"] == sub and usable(p)])
                                for pid in doc["priorities"] if doc["priorities"][pid]["status"] == "PRESENT")
            k = 0
            while any(k < len(v) for v in by_pr.values()):
                for v in by_pr.values():
                    if k < len(v):
                        prim.append(v[k])
                k += 1
        return prim, []
    prim = [p for p in doc["pieces"] if p["priority"] == priority_id and p["subsection"] in spec["primary"] and usable(p)]
    sec = [p for p in doc["pieces"] if p["priority"] == priority_id and p["subsection"] in spec["secondary"] and usable(p)]
    return prim, sec


def _fmt_piece(p: dict) -> str:
    return (f"⟦{p['col_label']}⟧ " if p.get("col_label") else "") + p["text"]


def pack_evidence(doc: dict, element_id: str, priority_id: str | None, char_budget: int) -> dict:
    """Whole pieces only (never cut mid-passage); primary sources first, then secondary, in document order.

    Returns the delimited evidence text plus provenance/coverage metadata.
    """
    prim, sec = collect_pieces(doc, element_id, priority_id)
    chosen, excluded = [], []
    used = 0
    whole = RETRIEVAL_MAP[element_id].get("whole_plan")
    for group, plist in (("primary", prim), ("secondary", sec)):
        for p in plist:
            # header cost estimated generously
            cost = len(_fmt_piece(p)) + 60
            if used + cost <= char_budget:
                chosen.append((group, p))
                used += cost
            else:
                excluded.append({"piece_id": p["piece_id"], "group": group, "chars": len(p["text"])})
    if not whole:
        chosen.sort(key=lambda gp: (0 if gp[0] == "primary" else 1, gp[1]["piece_id"]))
    lines, last_hdr = [], None
    for group, p in chosen:
        pr = p["priority"] or ("plan" if p["subsection"] == "summary" else "-")
        hdr = f"[PDF page {p['page']}" + (f" (printed p. {p['printed_label']})" if p.get("printed_label") else "") + \
              f" | {pr} | {SUBSECTION_LABELS.get(p['subsection'], p['subsection'])}]"
        if hdr != last_hdr:
            lines.append(("\n" if lines else "") + hdr)
            last_hdr = hdr
        lines.append(_fmt_piece(p))
    text = "\n".join(lines).strip()
    prim_chars = sum(len(p["text"]) for p in prim)
    prim_in = sum(len(p["text"]) for g, p in chosen if g == "primary")
    meta = {
        "element_id": element_id, "priority_id": priority_id, "retrieval_map_version": RETRIEVAL_MAP_VERSION,
        "char_budget": char_budget, "chars_used": len(text), "n_pieces": len(chosen),
        "piece_ids": [p["piece_id"] for _, p in chosen], "pages": sorted({p["page"] for _, p in chosen}),
        "primary_chars_available": prim_chars, "primary_chars_included": prim_in,
        "primary_coverage": round(prim_in / prim_chars, 4) if prim_chars else None,
        "secondary_pieces_available": len(sec), "secondary_pieces_included": sum(1 for g, _ in chosen if g == "secondary"),
        "excluded_pieces": excluded, "truncated_primary": any(e["group"] == "primary" for e in excluded),
        "no_primary_evidence": prim_chars == 0,
    }
    return {"text": text, "meta": meta}


def cache_path(extracted_dir: str | Path, sha: str) -> Path:
    return Path(extracted_dir) / f"{sha[:16]}.json"


def extract_cached(pdf_path: str | Path, extracted_dir: str | Path, dbn: str | None = None, force: bool = False) -> dict:
    sha = sha256_file(pdf_path)
    cp = cache_path(extracted_dir, sha)
    if cp.exists() and not force:
        d = read_json(cp)
        if d.get("extraction_version") == EXTRACTION_VERSION:
            return d
    d = extract_document(pdf_path, dbn=dbn)
    write_json(cp, d, indent=None)
    return d
