"""Keys, resume/deduplication, technical retries vs reassessment, thresholds, and wave growth - with a fake backend."""
import copy

import pandas as pd
import pytest

from tests.conftest import FakeCli
from utils.analysis import evals_table, load_records
from utils.common import Logger, read_jsonl
from utils.model_runner import Study, build_packets, plan_units
from utils.reporting import school_wide

CFG = {"OLLAMA_URL": "http://127.0.0.1:1", "EXPERIMENT_VERSION": "test", "MAX_TECHNICAL_RETRIES": 2,
       "REQUEST_TIMEOUT_S": 5, "CONFIDENCE_THRESHOLDS": {"M3": 75, "M4": 90}, "MAX_REASSESSMENTS": 2}
INFER = {"options": {"temperature": 0, "top_k": 1, "num_ctx": 8192}, "num_predict_initial": 2048, "min_reassess_predict": 1024}
PROTO = {"methodology_hash": "m1", "evidence_config_hash": "e1", "rc_spec_hash": "r1", "inference": INFER}
POLICY = {"chars_per_token_worst": 3.6, "prompt_token_target": 5350, "template_overhead_tokens": 60}


def models(n, wave=1):
    return [{"model_id": f"MOD{i}", "ollama_tag": f"mod{i}:x", "digest": f"d{i}", "wave": wave if i < 2 else 2,
             "available": True} for i in range(n)]


@pytest.fixture()
def setup(rubrics, syn_doc, tmp_path):
    orig, det = rubrics
    units = [u for u in plan_units(syn_doc) if u["element_id"] in ("E05", "E12")]
    packets = build_packets(syn_doc, units, orig, det, POLICY)
    return orig, det, {syn_doc["dbn"]: syn_doc}, {syn_doc["dbn"]: units}, {syn_doc["dbn"]: packets}, tmp_path


def make_study(setup, mods, cli, label="t"):
    orig, det, docs, units, packets, store = setup
    s = Study(CFG, PROTO, orig, det, mods, docs, units, packets, store, Logger(store / "log.txt", echo=False), run_label=label)
    s.cli = cli
    return s


def run(s, mids, methods=("M1", "M2", "M3", "M4"), seqs=("A", "B")):
    dbns = list(s.docs)
    tasks = s.eval_tasks(dbns, mids, list(methods), list(seqs))
    out = s.run_tasks(tasks, mids, max_workers=2, slots=2, progress_every=10_000)
    s.writer.flush()
    return tasks, out


def test_keys_ignore_wave_and_registry(setup):
    a = make_study(setup, models(2), FakeCli())
    m = models(4)
    for x in m:
        x["wave"] = 3
    b = make_study(setup, m, FakeCli())
    ka = {t["eval_id"] for t in a.eval_tasks(list(a.docs), ["MOD0"], ["M2"], ["A"])}
    kb = {t["eval_id"] for t in b.eval_tasks(list(b.docs), ["MOD0"], ["M2"], ["A"])}
    assert ka == kb and len(ka) == 2  # E05-P1 and E12
    # a different model digest (real input change) gives different keys
    m2 = models(2)
    m2[0]["digest"] = "other"
    c = make_study(setup, m2, FakeCli())
    assert {t["eval_id"] for t in c.eval_tasks(list(c.docs), ["MOD0"], ["M2"], ["A"])}.isdisjoint(ka)


def test_resume_no_duplicates_and_wave_growth(setup):
    orig, det, docs, units, packets, store = setup
    s1 = make_study(setup, models(2), FakeCli())
    tasks, out = run(s1, ["MOD0", "MOD1"])
    s1.close()
    assert sum(out["ran"].values()) == len(tasks) == 2 * 2 * 4 * 2
    before = {p.name: p.read_text() for p in (store / "evaluation_results").glob("*.jsonl")}
    raw_before = {p.name: p.read_text() for p in (store / "raw_responses").glob("*.jsonl")}
    # "Wave 2": add a model; earlier keys are reused, earlier files untouched
    cli = FakeCli()
    s2 = make_study(setup, models(3), cli)
    tasks2, out2 = run(s2, ["MOD0", "MOD1", "MOD2"])
    s2.close()
    assert sum(out2["reused"].values()) == len(tasks)
    assert sum(out2["ran"].values()) == len(tasks2) - len(tasks)
    assert all(c["model"] == "mod2:x" for c in cli.calls)
    for name, txt in before.items():
        assert (store / "evaluation_results" / name).read_text() == txt
    for name, txt in raw_before.items():
        assert (store / "raw_responses" / name).read_text() == txt
    ev, _ = load_records(store)
    assert len({r["eval_id"] for r in ev}) == len(ev) == len(tasks2)
    df = evals_table(ev)
    man = pd.DataFrame({"dbn": list(docs), "selection_order": [1], "sample_membership": ["25,50,100"]})
    u = pd.DataFrame(units[list(docs)[0]])
    conds = sorted(df["condition"].unique())
    w1 = school_wide(df[df["model_id"].isin(["MOD0", "MOD1"])], [c for c in conds if not c.startswith("MOD2")], man, u)
    w2 = school_wide(df, conds, man, u)
    assert sum(c.startswith("pct|") for c in w1.columns) == 16 and sum(c.startswith("pct|") for c in w2.columns) == 24
    shared = [c for c in w1.columns if c.startswith("pct|")]
    pd.testing.assert_frame_equal(w1[shared].reset_index(drop=True), w2[shared].reset_index(drop=True))


def test_reassessment_and_thresholds(setup):
    # confidence 80 then 80: M3 (75) accepts initial; M4 (90) reassesses twice -> UNRESOLVED
    s = make_study(setup, models(1), FakeCli(conf_seq=(80, 80, 80)))
    run(s, ["MOD0"], methods=("M3", "M4"), seqs=("A",))
    s.close()
    ev, _ = load_records(s.store)
    r3 = [r for r in ev if r["method"] == "M3"]
    r4 = [r for r in ev if r["method"] == "M4"]
    assert all(r["status"] == "COMPLETED_VALID" and r["n_reassessments"] == 0 for r in r3)
    assert all(r["status"] == "UNRESOLVED_LOW_CONFIDENCE" and r["n_reassessments"] == 2 for r in r4)
    assert all(len(r["attempt_validations"]) == 3 and r["initial"]["confidence"] == 80 for r in r4)


def test_reassessment_stops_when_threshold_met(setup):
    s = make_study(setup, models(1), FakeCli(conf_seq=(50, 95)))
    run(s, ["MOD0"], methods=("M4",), seqs=("B",))
    s.close()
    ev, _ = load_records(s.store)
    assert all(r["status"] == "COMPLETED_VALID" and r["n_reassessments"] == 1 and r["final"]["confidence"] == 95 for r in ev)


def test_technical_retry_distinct_from_reassessment(setup):
    s = make_study(setup, models(1), FakeCli(fail_first=1))
    run(s, ["MOD0"], methods=("M2",), seqs=("A",))
    s.close()
    ev, _ = load_records(s.store)
    assert sum(r["n_technical_retries"] for r in ev) == 1 and all(r["n_reassessments"] == 0 for r in ev)
    raw = read_jsonl(s.store / "raw_responses" / "MOD0.jsonl")
    assert sum(1 for a in raw if a["error"]) == 1
    assert sum(1 for a in raw if a["kind"] == "technical_retry") == 1


def test_format_repair_rescues_invalid_response(setup):
    """A response cut off at the token limit gets one format-repair request; if that is valid the evaluation is scored."""
    s = make_study(setup, models(1), FakeCli(invalid_calls=1))
    tasks, out = run(s, ["MOD0"], methods=("M2",), seqs=("A",))
    s.close()
    ev, _ = load_records(setup[-1])
    assert ev and all(r["status"] == "COMPLETED_VALID" for r in ev)
    assert all(r["n_format_repairs"] == 1 and "FORMAT_REPAIRED" in r["process_flags"] for r in ev)
    assert all(r["initial"]["valid"] for r in ev)               # the repaired answer is the initial answer for analysis
    raw = read_jsonl(next((setup[-1] / "raw_responses").glob("*.jsonl")))
    assert sum(a["kind"] == "format_repair" for a in raw) == len(ev)


def test_still_invalid_after_repair_is_unscored(setup):
    s = make_study(setup, models(1), FakeCli(invalid_calls=5))
    tasks, out = run(s, ["MOD0"], methods=("M3",), seqs=("B",))
    s.close()
    ev, _ = load_records(setup[-1])
    df = evals_table(ev)
    assert (df["status"] == "INVALID_RESPONSE").all() and df["final_score"].isna().all()
    assert (df["n_format_repairs"] == 1).all() and (df["n_reassessments"] == 0).all()
