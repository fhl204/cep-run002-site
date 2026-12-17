"""Deterministic validator checks against synthetic text with known answers."""
from utils.fixtures import run_validator_cases
from utils.validation import DocIndex, band_ok, check_schema, validate_response
from utils.prompts import expected_field_order
from tests.conftest import fake_response


def test_quote_verification_cases():
    rows = run_validator_cases()
    failed = [r for r in rows if not r["pass"]]
    assert not failed, failed


def test_score_bands():
    assert band_ok(1, 0) and band_ok(1, 24) and not band_ok(1, 25)
    assert band_ok(2, 25) and band_ok(2, 49) and band_ok(3, 50) and band_ok(3, 74) and band_ok(4, 75) and band_ok(4, 100)
    assert band_ok(3, 80) is False and band_ok(None, 50) is None


def test_order_and_schema(syn_doc):
    ids = ["E05-L2", "E05-L3", "E05-L4"]
    idx = DocIndex(syn_doc)
    for seq in "AB":
        raw = fake_response(expected_field_order("M1", seq), ids, detailed=False)
        v = validate_response(raw, "M1", seq, ids, idx, "", "P1", False)
        assert v["valid"] and v["order_ok"] and v["band_ok"]
    # B-order output checked against A expectation -> order violation (but still schema-valid)
    raw = fake_response(expected_field_order("M1", "B"), ids, detailed=False)
    v = validate_response(raw, "M1", "A", ids, idx, "", "P1", False)
    assert v["order_ok"] is False
    # missing criterion and out-of-range score are schema errors
    bad = fake_response(expected_field_order("M2", "A"), ids[:2], detailed=True)
    assert any("missing" in e for e in check_schema(__import__("json").loads(bad), "M2", "A", ids))
    v = validate_response('{"level": 5}', "M2", "A", ids, idx, "", "P1", False)
    assert not v["valid"]
    v = validate_response("not json", "M2", "A", ids, idx, "", "P1", False)
    assert not v["parsed"] and not v["valid"]
