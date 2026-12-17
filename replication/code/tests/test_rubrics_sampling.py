"""Rubric parsing/traceability (files untouched) and nested reproducible sampling."""
import pandas as pd

from tests.conftest import ROOT
from utils.common import sha256_file
from utils.rubric import ELEMENTS, validate_rubrics
from utils.sampling import check_nested, draw_nested_samples

ORIG_SHA = "ae224db5"
DET_SHA = "04006c25"


def test_rubric_files_unchanged():
    assert sha256_file(ROOT / "original_rubric.pdf").startswith(ORIG_SHA)
    assert sha256_file(ROOT / "detailed_rubric.xlsx").startswith(DET_SHA)


def test_rubrics_parse_and_trace(rubrics):
    orig, det = rubrics
    assert set(orig["criteria"]) == set(ELEMENTS)
    for e, c in orig["criteria"].items():
        assert all(c["levels"].get(str(k)) for k in (1, 2, 3, 4)), e
    rep = validate_rubrics(orig, det)
    assert all(c["passed"] for c in rep["checks"]) and not rep["issues"], rep["issues"]


def _elig(n=300):
    return pd.DataFrame({"dbn": [f"{i:02d}X{i:03d}" for i in range(n)], "path": [f"/x/{i}.pdf" for i in range(n)],
                         "sha256": [f"{i:064d}" for i in range(n)], "school_year": "2025-2026",
                         "file_name": [f"{i}.pdf" for i in range(n)], "eligible": True})


def test_nested_and_reproducible():
    a = draw_nested_samples(_elig(), (25, 50, 100), 42)
    b = draw_nested_samples(_elig().sample(frac=1, random_state=1), (25, 50, 100), 42)  # input order must not matter
    assert list(a["dbn"]) == list(b["dbn"])
    assert a["dbn"].is_unique and len(a) == 100
    s25 = set(a.loc[a["in_sample_025"], "dbn"])
    s50 = set(a.loc[a["in_sample_050"], "dbn"])
    assert len(s25) == 25 and len(s50) == 50 and s25 < s50
    chk = check_nested(a)
    assert chk["nested"] and chk["unique_dbn"] and chk["size_100"] == 100
