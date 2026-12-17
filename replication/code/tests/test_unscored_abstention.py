"""Unscored-evaluation accounting (abstentions, invalid reasons, below-threshold) and the prompt-v2 schema."""
import pandas as pd

from utils import analysis as A
from utils import prompts as PR
from utils import validation as V


def _row(status, method="M3", q=False, reason=None):
    return {"status": status, "method": method, "scored": status in A.SCORED, "abstained": status == A.ABSTAINED,
            "invalid_reason": reason, "any_unverified_quote": q, "model_id": "qwen"}


def test_breakdown_counts_and_sentence():
    rows = ([_row("INVALID_RESPONSE", q=True, reason="schema: required field or criterion missing")] * 15 +
            [_row("INVALID_RESPONSE", q=False, reason="output token limit (JSON cut off)")] +
            [_row(A.ABSTAINED)] * 4 + [_row("COMPLETED_VALID")] * 12 + [_row("UNRESOLVED_LOW_CONFIDENCE")] * 2)
    b = A.nonscored_breakdown(pd.DataFrame(rows)).iloc[0]
    assert (b.evaluations, b.not_scored, b.invalid, b.abstained, b.scored, b.scored_below_threshold) == (34, 20, 16, 4, 14, 2)
    assert b.invalid_with_unverified_quote == 15
    s = b.summary
    assert "Of the 20 qwen evaluations without scores, 16 failed validation and four were abstentions." in s
    assert "In 15 of the 16 invalid responses, at least one quotation could not be verified" in s
    assert "too little evidence to assign a rating" in s
    assert "Of the 14 scored responses under the confidence methods (M3, M4), two ended below" in s


def test_all_scored_sentence():
    b = A.nonscored_breakdown(pd.DataFrame([_row("COMPLETED_VALID", method="M1")] * 3)).iloc[0]
    assert b.summary == "All three qwen evaluations produced a score."


def test_schema_enforces_bands_and_abstention():
    s = PR.output_schema("M2", "A", ["E01.1"])
    if PR.ENFORCE_SCORE_BANDS:
        sc = [(v["properties"]["level"], v["properties"]["score"]) for v in s["oneOf"]]
        assert ({"type": "integer", "enum": [2]}, {"type": "integer", "minimum": 25, "maximum": 49}) in sc
        assert ({"type": "null"}, {"type": "null"}) in sc if PR.ALLOW_ABSTENTION else True
    base = {"level": None, "score": None, "criteria": {}, "missing_evidence": "garbled", "explanation": "x"}
    assert V.check_schema(base, "M2", "A", []) == ([] if PR.ALLOW_ABSTENTION else V.check_schema(base, "M2", "A", []))
    assert V.check_schema({**base, "score": 30}, "M2", "A", []) == (["abstention: level and score must both be null"]
                                                                   if PR.ALLOW_ABSTENTION else ["level not integer 1-4"])
    assert V.check_schema({**base, "level": 2, "score": True}, "M2", "A", []) == ["score not integer 0-100"]
