"""CICP change detection across runs."""
import json

from utils import cicp as CICP


def kf(ex_ab, ci_ab):
    return {"preliminary": True, "A_vs_B": {"n_pairs": 50, "exact_agreement": ex_ab, "mean_level_diff_ci95": ci_ab},
            "M1_vs_M2": {}, "alpha": [], "valid_by_model": {}, "failure_top": {}, "element_means": {}}


def test_cicp_detects_changed_answer(tmp_path):
    CICP.snapshot(tmp_path, "r1", kf(0.9, "[-0.050, 0.040]"), {"scope": "t"})
    CICP.snapshot(tmp_path, "r2", kf(0.5, "[0.100, 0.300]"), {"scope": "t"})
    (tmp_path / "changes.json").write_text(json.dumps([{"run_id": "r2", "area": "test", "issue": "i", "change": "c"}]))
    md = CICP.write_report(tmp_path, tmp_path / "changes.json", tmp_path / "r.md").read_text()
    row = next(l for l in md.splitlines() if l.startswith("| RQ3 |"))
    assert "YES" in row and "systematically higher" in row


def test_cicp_same_answer_reports_numeric_drift(tmp_path):
    CICP.snapshot(tmp_path, "r1", kf(0.90, "[-0.050, 0.040]"), {"scope": "t"})
    CICP.snapshot(tmp_path, "r2", kf(0.80, "[-0.060, 0.050]"), {"scope": "t"})
    md = CICP.write_report(tmp_path, tmp_path / "none.json", tmp_path / "r.md").read_text()
    row = next(l for l in md.splitlines() if l.startswith("| RQ3 |"))
    assert "YES" not in row and "numbers moved" in row
