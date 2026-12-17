"""A contradiction flag passes a holdout test only if the base rating did not already carry it."""
from utils import fixtures as FX


def _rec(dbn, level, score, statuses, eval_id):
    return {"kind": "evaluation", "dbn": dbn, "element_id": EL, "model_id": "m", "model_wave": 3, "method": "M2",
            "sequence": "A", "status": "COMPLETED_VALID", "eval_id": eval_id,
            "final": {"level": level, "score": score, "criterion_statuses": statuses}}


TEST = next(t for t in FX.HOLDOUT_TESTS if t[4] == "LOWER_OR_CONTRADICTION")
EL, VDBN = TEST[1], f"SYN-{TEST[0][:3]}"


def _result(base_statuses, variant_statuses):
    rows = FX.score_holdout_tests([_rec(FX.HOLDOUT_BASE_DBN, 2, 50, base_statuses, "b"),
                                   _rec(VDBN, 2, 50, variant_statuses, "v")])
    return rows[0]


def test_new_contradiction_flag_passes():
    r = _result({"c1": "MET"}, {"c1": "CONTRADICTORY_EVIDENCE"})
    assert r["result"] == "PASS" and not r["base_flagged_contradiction"]


def test_flag_already_in_base_does_not_pass():
    r = _result({"c1": "CONTRADICTORY_EVIDENCE"}, {"c1": "CONTRADICTORY_EVIDENCE"})
    assert r["result"] == "FAIL" and r["base_flagged_contradiction"]
    assert "already flagged in base" in r["result_detail"]


def test_lower_level_still_passes():
    rows = FX.score_holdout_tests([_rec(FX.HOLDOUT_BASE_DBN, 3, 70, {"c1": "CONTRADICTORY_EVIDENCE"}, "b"),
                                   _rec(VDBN, 2, 50, {"c1": "CONTRADICTORY_EVIDENCE"}, "v")])
    assert rows[0]["result"] == "PASS"
