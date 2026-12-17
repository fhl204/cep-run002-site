"""Response parsing and deterministic validation: schema, emitted field order, score bands, quotation and page checks,
plus heuristic failure flags.  Deterministic checks and heuristic flags are kept in separate fields."""
from __future__ import annotations

import json
import re
from collections import OrderedDict

from .common import normalize_for_match, strip_outer_quotes
from .prompts import ALLOW_ABSTENTION, RC_CHECKS, RC_STATUSES, SCORE_BANDS, STATUSES, expected_field_order, METHODS

VALIDATION_VERSION = "validate-v3"   # v2: verify against layout-ordered AND native PDF text (Run-1 CICP finding)
PLACEHOLDER_RE = re.compile(r"^(\.\.\.|…|<[^>]*>|n/?a|none|quote|text|exact words.*)$", re.I)
ELLIPSIS_SPLIT = re.compile(r"\s*(?:\.\.\.|…)\s*")


def parse_json(raw: str) -> tuple[OrderedDict | None, str | None]:
    if raw is None:
        return None, "empty response"
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        obj = json.loads(s, object_pairs_hook=OrderedDict)
    except json.JSONDecodeError as e:
        return None, f"json decode error: {e.msg} at char {e.pos}"
    if not isinstance(obj, dict):
        return None, "top-level JSON is not an object"
    return obj, None


def check_schema(obj: dict, method: str, sequence: str, ids: list[str]) -> list[str]:
    errs = []
    exp = expected_field_order(method, sequence)
    for k in exp:
        if k not in obj:
            errs.append(f"missing field {k}")
    for k in obj:
        if k not in exp:
            errs.append(f"unexpected field {k}")
    abst = ALLOW_ABSTENTION and obj.get("level", 0) is None and obj.get("score", 0) is None
    if ALLOW_ABSTENTION and (obj.get("level", 0) is None) != (obj.get("score", 0) is None):
        errs.append("abstention: level and score must both be null")
    elif not abst:
        if "level" in obj and obj["level"] not in (1, 2, 3, 4):
            errs.append("level not integer 1-4")
        if "score" in obj and not (isinstance(obj["score"], int) and not isinstance(obj["score"], bool) and 0 <= obj["score"] <= 100):
            errs.append("score not integer 0-100")
    if METHODS[method]["confidence"] and "confidence" in obj and not (isinstance(obj["confidence"], int) and 0 <= obj["confidence"] <= 100):
        errs.append("confidence not integer 0-100")
    crit = obj.get("criteria")
    if not isinstance(crit, dict):
        errs.append("criteria not an object")
    else:
        for i in ids:
            c = crit.get(i)
            if not isinstance(c, dict):
                errs.append(f"criterion {i} missing")
                continue
            if c.get("status") not in STATUSES:
                errs.append(f"criterion {i} bad status")
            if METHODS[method]["rubric"] == "detailed" and c.get("level") not in (1, 2, 3, 4):
                errs.append(f"criterion {i} bad level")
            if not isinstance(c.get("evidence"), list):
                errs.append(f"criterion {i} evidence not list")
        for k in crit:
            if k not in ids:
                errs.append(f"unexpected criterion {k}")
    return errs


def band_ok(level, score) -> bool | None:
    if level not in SCORE_BANDS or not isinstance(score, int):
        return None
    a, b = SCORE_BANDS[level]
    return a <= score <= b


# --------------------------------------------------------------------------------------- quotation checks
class DocIndex:
    """Normalised per-page text of one extracted document, for quotation verification.

    Two readings of every page are indexed: the layout-ordered text used to build evidence packets (tables read in
    column order, field labels added) and PyMuPDF's native page text (as the PDF stores it). A quotation is verbatim if
    it occurs in either reading. Run 1 showed that 6% of quotations present verbatim in the native text failed against the
    layout text alone, which made the verifier understate the models' evidence quality."""

    def __init__(self, doc: dict):
        self.pages: dict[int, str] = {}
        self.native: dict[int, str] = {}
        self.page_priority: dict[int, str | None] = {}
        self.page_section: dict[int, str] = {}
        buf: dict[int, list[str]] = {}
        for p in doc["pieces"]:
            buf.setdefault(p["page"], []).append(p["text"])
        for pg in doc["pages"]:
            n = pg["page"]
            self.pages[n] = normalize_for_match(" ".join(buf.get(n, [])))
            if pg.get("native_text"):
                self.native[n] = normalize_for_match(pg["native_text"])
            self.page_priority[n] = pg.get("priority")
            self.page_section[n] = pg.get("section")
        self.n = max(self.pages) if self.pages else 0
        self.shingles = None
        self.last_source = None

    def _find_in(self, src: dict, q: str) -> list[int]:
        hits = [n for n, t in src.items() if q in t]
        if hits:
            return hits
        for n in range(1, self.n):  # quote spanning a page break
            if q in (src.get(n, "") + " " + src.get(n + 1, "")):
                return [n, n + 1]
        return []

    def find(self, q: str) -> list[int]:
        a = self._find_in(self.pages, q)
        b = self._find_in(self.native, q) if self.native else []
        self.last_source = "both" if a and b else "layout" if a else "native" if b else None
        return sorted(set(a) | set(b))

    def coverage(self, q: str, k: int = 4) -> float:
        toks = q.split()
        if len(toks) < k:
            return 0.0
        if self.shingles is None:
            self.shingles = set()
            for t in list(self.pages.values()) + list(self.native.values()):
                w = t.split()
                self.shingles.update(" ".join(w[i:i + k]) for i in range(len(w) - k + 1))
        grams = [" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)]
        return sum(g in self.shingles for g in grams) / len(grams)


def verify_quote(quote: str, cited_page, idx: DocIndex, packet_norm: str, unit_priority: str | None,
                 whole_plan: bool) -> dict:
    q_raw = quote if isinstance(quote, str) else ""
    q = normalize_for_match(strip_outer_quotes(q_raw))
    out = {"quote": q_raw, "cited_page": cited_page, "match": None, "found_pages": [], "page_status": None,
           "in_packet": None, "priority_status": None, "coverage": None}
    if not q or PLACEHOLDER_RE.match(q) or len(q) < 6:
        out.update(match="PLACEHOLDER_OR_EMPTY", page_status="NOT_APPLICABLE")
        return out
    segs = [s for s in ELLIPSIS_SPLIT.split(q) if len(s) >= 4] if ("..." in q or "…" in q) else [q]
    if len(segs) > 1:
        pages_sets = [set(idx.find(s)) for s in segs]
        found = sorted(set.intersection(*pages_sets)) if all(pages_sets) else []
        match = "MATCHED_WITH_ELLIPSIS" if found else None
        in_packet = all(s in packet_norm for s in segs)
    else:
        found = idx.find(q)
        match = "MATCHED" if found else None
        in_packet = q in packet_norm
    if not match:
        cov = idx.coverage(q)
        out["coverage"] = round(cov, 3)
        match = "NEAR_MATCH" if cov >= 0.8 else ("PARTIAL_OR_SPLICED" if cov >= 0.3 else "UNMATCHED")
    out.update(match=match, found_pages=found, in_packet=in_packet,
               match_source=idx.last_source if len(segs) == 1 else ("ellipsis" if found else None))
    if found:
        try:
            cp = int(cited_page)
        except (TypeError, ValueError):
            cp = None
        out["page_status"] = "CORRECT" if cp in found else ("WRONG_PAGE" if cp is not None else "NO_PAGE")
        if whole_plan or unit_priority is None:
            out["priority_status"] = "NOT_CHECKED_WHOLE_PLAN"
        else:
            prs = {idx.page_priority.get(p) for p in found}
            out["priority_status"] = "SAME_PRIORITY" if unit_priority in prs else (
                "OTHER_PRIORITY" if prs - {None} else "OUTSIDE_SECTION5")
    else:
        out["page_status"] = "NOT_FOUND"
    return out


VERIFIED = {"MATCHED", "MATCHED_WITH_ELLIPSIS"}


def verify_criteria(obj: dict, idx: DocIndex, packet_text: str, unit_priority, whole_plan: bool) -> list[dict]:
    packet_norm = normalize_for_match(packet_text)
    out = []
    crit = obj.get("criteria") or {}
    for cid, c in crit.items():
        if not isinstance(c, dict):
            continue
        quotes = []
        for ev in (c.get("evidence") or []):
            if isinstance(ev, dict):
                quotes.append(verify_quote(ev.get("quote"), ev.get("page"), idx, packet_norm, unit_priority, whole_plan))
        out.append({"criterion_id": cid, "status": c.get("status"), "level": c.get("level"), "note": c.get("note"),
                    "quotes": quotes})
    return out


def evidence_summary(crit_checks: list[dict]) -> dict:
    qs = [q for c in crit_checks for q in c["quotes"]]
    real = [q for q in qs if q["match"] != "PLACEHOLDER_OR_EMPTY"]
    ver = [q for q in real if q["match"] in VERIFIED]
    return {
        "n_quotes": len(qs), "n_placeholder": len(qs) - len(real), "n_substantive_quotes": len(real),
        "n_verified": len(ver), "n_near": sum(q["match"] == "NEAR_MATCH" for q in real),
        "n_partial": sum(q["match"] == "PARTIAL_OR_SPLICED" for q in real),
        "n_unmatched": sum(q["match"] == "UNMATCHED" for q in real),
        "n_page_correct": sum(q["page_status"] == "CORRECT" for q in ver),
        "n_other_priority": sum(q["priority_status"] == "OTHER_PRIORITY" for q in ver),
        "n_outside_packet": sum(q["in_packet"] is False for q in ver),
        "quote_verified_rate": round(len(ver) / len(real), 4) if real else None,
        "page_correct_rate": round(sum(q["page_status"] == "CORRECT" for q in ver) / len(ver), 4) if ver else None,
        "criteria_with_verified_evidence": sum(any(q["match"] in VERIFIED for q in c["quotes"]) for c in crit_checks),
        "n_criteria": len(crit_checks),
    }


def validate_response(raw: str, method: str, sequence: str, ids: list[str], idx: DocIndex, packet_text: str,
                      unit_priority, whole_plan: bool) -> dict:
    obj, perr = parse_json(raw)
    res = {"validation_version": VALIDATION_VERSION, "parsed": obj is not None, "parse_error": perr}
    if obj is None:
        res.update(valid=False, schema_errors=[perr], order_ok=None, emitted_order=None, band_ok=None)
        return res
    errs = check_schema(obj, method, sequence, ids)
    emitted = list(obj.keys())
    order_ok = emitted == expected_field_order(method, sequence)
    crit_checks = verify_criteria(obj, idx, packet_text, unit_priority, whole_plan)
    res.update(
        valid=not errs, schema_errors=errs, emitted_order=emitted, order_ok=order_ok,
        level=obj.get("level"), score=obj.get("score"), confidence=obj.get("confidence"),
        band_ok=band_ok(obj.get("level"), obj.get("score")), criteria=crit_checks,
        abstained=bool(not errs and obj.get("level") is None and obj.get("score") is None),
        missing_evidence=obj.get("missing_evidence"), explanation=obj.get("explanation"),
        evidence=evidence_summary(crit_checks),
    )
    res["heuristic_flags"] = heuristic_flags(res, method)
    return res


def heuristic_flags(v: dict, method: str) -> list[str]:
    """Heuristic (non-adjudicated) flags.  Deterministic failures are derived separately in deterministic_flags()."""
    flags = []
    crit = v.get("criteria") or []
    lvl = v.get("level")
    st = [c["status"] for c in crit]
    if lvl in (3, 4) and st and sum(s in ("NOT_SATISFIED", "INSUFFICIENT_EVIDENCE") for s in st) > len(st) / 2:
        flags.append("SCORE_EXPLANATION_INCONSISTENCY:high_level_with_mostly_unmet_criteria")
    if lvl == 1 and st and all(s == "SATISFIED" for s in st):
        flags.append("SCORE_EXPLANATION_INCONSISTENCY:level1_with_all_criteria_satisfied")
    expl = v.get("explanation") or ""
    m = re.findall(r"\blevel\s*([1-4])\b", expl, re.I)
    if m and lvl in (1, 2, 3, 4) and all(int(x) != lvl for x in m):
        flags.append("SCORE_EXPLANATION_INCONSISTENCY:explanation_names_other_level")
    ev = v.get("evidence") or {}
    if lvl in (2, 3, 4) and ev.get("n_verified", 0) == 0:
        flags.append("UNSUPPORTED_SCORING:no_verified_quotation")
    if any(c["status"] == "SATISFIED" and not any(q["match"] in VERIFIED for q in c["quotes"]) for c in crit):
        flags.append("UNSUPPORTED_SCORING:criterion_satisfied_without_verified_quote")
    if v.get("abstained") and ev.get("criteria_with_verified_evidence", 0) >= max(2, (ev.get("n_criteria") or 0) // 2):
        flags.append("QUESTIONABLE_ABSTENTION:verified_evidence_for_most_criteria")
    if crit and all(s == "NOT_APPLICABLE" for s in st):
        flags.append("APPLICABILITY_ERROR:all_criteria_marked_not_applicable")
    if METHODS[method]["rubric"] == "detailed" and lvl in (1, 2, 3, 4):
        clv = [c.get("level") for c in crit if c.get("level") in (1, 2, 3, 4)]
        if clv and (lvl > max(clv) or lvl < min(clv)):
            flags.append("RUBRIC_MISAPPLICATION:element_level_outside_subcriterion_levels")
    conf = v.get("confidence")
    if isinstance(conf, int) and conf >= 90 and (ev.get("n_unmatched", 0) > 0 or v.get("band_ok") is False or ev.get("n_verified", 0) == 0):
        flags.append("EXCESSIVE_CONFIDENCE:high_confidence_with_verifiable_problems")
    return flags


def deterministic_flags(v: dict) -> list[str]:
    flags = []
    if not v.get("parsed"):
        flags.append("INVALID_RESPONSE:unparseable")
        return flags
    if v.get("schema_errors"):
        flags.append("INVALID_RESPONSE:schema")
    if v.get("order_ok") is False:
        flags.append("RESPONSE_ORDER_VIOLATION")
    if v.get("band_ok") is False:
        flags.append("SCORE_BAND_INCONSISTENT")
    ev = v.get("evidence") or {}
    if ev.get("n_unmatched", 0) > 0:
        flags.append("FABRICATED_EVIDENCE:quotation_not_in_plan")
    if ev.get("n_partial", 0) > 0 or ev.get("n_near", 0) > 0:
        flags.append("ALTERED_QUOTATION:near_or_partial_match")
    if ev.get("n_placeholder", 0) > 0:
        flags.append("PLACEHOLDER_QUOTATION")
    if ev.get("n_verified", 0) and ev.get("n_page_correct", 0) < ev.get("n_verified", 0):
        flags.append("INCORRECT_ATTRIBUTION:wrong_page")
    if ev.get("n_other_priority", 0) > 0:
        flags.append("INCORRECT_ATTRIBUTION:other_priority_section")
    return flags


# ------------------------------------------------------------------------------------------- root cause
def validate_rc(raw: str, idx: DocIndex, packet_text: str, unit_priority) -> dict:
    obj, perr = parse_json(raw)
    if obj is None:
        return {"parsed": False, "valid": False, "parse_error": perr}
    errs = []
    if obj.get("root_cause_stated") not in ("YES", "NO", "UNCLEAR"):
        errs.append("bad root_cause_stated")
    checks = obj.get("checks") if isinstance(obj.get("checks"), dict) else {}
    packet_norm = normalize_for_match(packet_text)
    out = {}
    for k in RC_CHECKS:
        c = checks.get(k)
        if not isinstance(c, dict) or c.get("status") not in RC_STATUSES:
            errs.append(f"{k} missing/bad status")
            continue
        qs = [verify_quote(e.get("quote"), e.get("page"), idx, packet_norm, unit_priority, False)
              for e in (c.get("evidence") or []) if isinstance(e, dict)]
        out[k] = {"status": c["status"], "justification": c.get("justification"), "quotes": qs,
                  "has_verified_quote": any(q["match"] in VERIFIED for q in qs)}
    supported = sum(1 for v in out.values() if v["status"] == "SUPPORTED")
    unassess = sum(1 for v in out.values() if v["status"] == "UNASSESSABLE")
    return {"parsed": True, "valid": not errs, "schema_errors": errs, "root_cause_stated": obj.get("root_cause_stated"),
            "root_cause": obj.get("root_cause"), "checks": out, "rc_total_supported": supported,
            "rc_unassessable": unassess, "rc_not_demonstrated": sum(1 for v in out.values() if v["status"] == "NOT_DEMONSTRATED"),
            "rc_supported_with_verified_quote": sum(1 for v in out.values() if v["status"] == "SUPPORTED" and v["has_verified_quote"]),
            "complete": not errs and unassess == 0}
