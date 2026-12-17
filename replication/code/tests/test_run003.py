"""Offline tests for Run 3 planning, holdout scoring, row documentation and the status file (no model calls)."""
import json

import pytest

import pandas as pd

from utils import fixtures as FX
from utils import run003 as R3


def _manifest():
    return pd.DataFrame({"dbn": [f"D{i:02d}" for i in range(1, 7)], "selection_order": range(1, 7),
                         "in_sample_025": [True, True, True, False, False, False],
                         "in_sample_050": [True] * 6})


def _units():
    out = {}
    for d in _manifest()["dbn"]:
        out[d] = [{"unit_id": f"{d}|{e}|{p}", "dbn": d, "element_id": e, "priority_id": p, "applicability": "APPLICABLE"}
                  for e in ("E01", "E02", "E07") for p in ("P1", "P2", "ATT")]
    return out


MODELS = [{"model_id": "a", "wave": 1}, {"model_id": "b", "wave": 1}, {"model_id": "c", "wave": 3}]


def test_milestones_order_counts_and_reuse():
    flt = R3.focus_filter(["E02", "E07"], None)
    ms = R3.plan_milestones(_manifest(), _units(), MODELS, [(25, [3, 1]), (50, [3, 1])], flt, 8, holdout_units=4)
    assert [m["id"] for m in ms] == ["S025-W3", "HOLD-W3", "S025-W1", "HOLD-W1", "S050-W3", "S050-W1"]
    s25w3 = ms[0]
    assert s25w3["units"] == 3 * 2 * 3 and s25w3["planned"] == 18 * 1 * 8      # 3 plans x 2 elements x 3 priorities
    assert ms[2]["planned"] == 18 * 2 * 8                                       # Wave 1 has two models
    assert ms[4]["plans_new"] == 3 and ms[4]["units"] == 18                      # 50-plan step adds only new plans
    assert ms[1]["planned"] == 4 * 1 * 8


def test_priority_filter_and_run_order():
    flt = R3.focus_filter(["E02"], ["P1", "ATT"])
    us = [u for u in _units()["D01"] if flt(u)]
    assert {u["priority_id"] for u in us} == {"P1", "ATT"}
    order = sorted(us, key=lambda u: R3.unit_sort_key(u, {"D01": 1}))
    assert order[0]["priority_id"] == "P1" and order[1]["priority_id"] == "ATT"
    # plan-major: every unit of plan 1 runs before any unit of plan 2
    two = [dict(u, dbn="D01") for u in us] + [dict(u, dbn="D02") for u in us]
    o2 = sorted(two, key=lambda u: R3.unit_sort_key(u, {"D01": 1, "D02": 2}))
    assert [u["dbn"] for u in o2] == ["D01"] * len(us) + ["D02"] * len(us)


def _rec(dbn, el, lvl, score, status="COMPLETED_VALID", statuses=None, model="m", method="M2", seq="A"):
    return {"kind": "evaluation", "eval_id": f"{dbn}-{el}-{model}-{method}{seq}", "dbn": dbn, "element_id": el,
            "model_id": model, "model_wave": 3, "method": method, "sequence": seq, "status": status,
            "final": {"level": lvl, "score": score, "criterion_statuses": statuses or {}}}


def test_holdout_scoring_directions():
    base = [_rec(FX.HOLDOUT_BASE_DBN, e, 3, 60) for e in ("E02", "E04", "E07", "E08")]
    res = FX.score_holdout_tests(base + [
        _rec("SYN-H01", "E02", 2, 40),                                             # omitted -> lower: PASS
        _rec("SYN-H02", "E02", 3, 60, statuses={"x": "CONTRADICTORY_EVIDENCE"}),   # conflicting, flagged: PASS
        _rec("SYN-H07", "E07", 3, 55),                                             # omitted, score only lower: PARTIAL
        _rec("SYN-H12", "E04", 2, 45),                                             # control changed: FAIL
        _rec("SYN-H09", "E08", None, None, status="INVALID_RESPONSE")])            # no score: NOT_EVALUABLE
    got = {r["test_id"][:3]: r["result"] for r in res}
    assert got == {"H01": "PASS", "H02": "PASS", "H07": "PARTIAL", "H12": "FAIL", "H09": "NOT_EVALUABLE"}


def test_holdout_docs_are_scorable():
    from utils.model_runner import plan_units
    for d in FX.build_holdout_docs():
        st = {u["element_id"]: u["applicability"] for u in plan_units(d["doc"]) if u["element_id"] in d["element_ids"]}
        assert set(st.values()) == {"APPLICABLE"}, d["dbn"]


def test_nuances_for_held_out_and_reassessed():
    held = {"status": "INVALID_RESPONSE", "method": "M2", "n_format_repairs": 1, "final": {}, "initial": {}}
    t = R3.nuances(held)
    assert "held out" in t and "still invalid" in t and "before a valid answer" not in t
    re_ = {"status": "UNRESOLVED_LOW_CONFIDENCE", "method": "M4", "threshold": 90, "n_reassessments": 2,
           "attempt_validations": [{"level": 3, "confidence": 70}, {"level": 3, "confidence": 80}, {"level": 2, "confidence": 85}],
           "initial": {"level": 3, "confidence": 70, "evidence": {"n_verified": 2}},
           "final": {"level": 2, "confidence": 85, "evidence": {"n_verified": 2, "n_substantive_quotes": 3}}}
    t = R3.nuances(re_)
    assert "Second look triggered 2x" in t and "3 -> 2" in t and "without any additional verified" in t


def test_status_is_private_and_has_eta(tmp_path):
    ms = [{"id": "S025-W3", "kind": "main", "label": "25 plans - Wave 3", "sample": 25, "wave": 3, "models": ["c"],
           "plans_new": 3, "plans_total": 3, "units": 18, "conditions": 8, "planned": 144, "note": ""}]
    st = R3.Status({"experiment_version": "t"}, ms, {3: 8.0}, path=tmp_path / "status.json", site_builder=None)
    st.write(force=True)
    snap = json.loads((tmp_path / "status.json").read_text())
    assert snap["overall"]["planned"] == 144 and snap["milestones"][0]["eta_min"] == 18.0
    assert "D01" not in (tmp_path / "status.json").read_text()


# ---------------------------------------------------------------- overlap (16 Dec): shared model gate
def _gate_run(gate, plan, hold):
    """plan: list of (rank, [models]); each model 'runs' for hold[model] seconds once it gets a place."""
    import threading, time
    from utils.model_runner import ModelGate  # noqa: F401
    stop = threading.Event()
    def run(rank, models):
        gate.register([((rank, i), m) for i, m in enumerate(models)])
        def one(i, m):
            if gate.acquire((rank, i), m, stop.is_set):
                time.sleep(hold[m]); gate.release(m)
        ths = [threading.Thread(target=one, args=(i, m)) for i, m in enumerate(models)]
        [t.start() for t in ths]; [t.join() for t in ths]
    ths = [threading.Thread(target=run, args=r) for r in plan]
    [t.start() for t in ths]
    while gate.runs < len(plan):
        time.sleep(0.01)
    gate.open()
    [t.join() for t in ths]
    return [(m, k) for _, m, k in gate.history]


def test_gate_finished_models_move_on_and_head_keeps_priority():
    from utils.model_runner import ModelGate
    w = {"q7": 1, "m7": 1, "g8": 1, "a4": 0.75, "b4": 0.75, "c4": 0.75}
    gate = ModelGate(3.0, 4, w)
    hold = {"q7": 0.05, "m7": 0.05, "g8": 0.4, "a4": 0.05, "b4": 0.05, "c4": 0.05}
    starts = _gate_run(gate, [(0, ["q7", "m7", "g8"]), (1, ["q7", "m7", "g8"]), (2, ["a4", "b4", "c4"])], hold)
    first = starts[:3]
    assert {m for m, k in first} == {"q7", "m7", "g8"} and all(k[0] == 0 for m, k in first)   # the head starts first
    # q7 and m7 move on to milestone 1 while g8 is still busy with the head
    later = starts[3:]
    assert ("q7", (1, 0)) in later and ("m7", (1, 1)) in later
    assert later.index(("q7", (1, 0))) < later.index(("g8", (1, 2)))
    assert len(starts) == 9


def test_gate_budget_and_one_milestone_per_model():
    import threading, time
    from utils.model_runner import ModelGate
    gate = ModelGate(3.0, 4, {"big1": 1, "big2": 1, "big3": 1, "s1": 0.75})
    stop = threading.Event()
    gate.register([((0, 0), "big1"), ((0, 1), "big2"), ((0, 2), "big3"), ((1, 0), "s1"), ((1, 1), "big1")])
    gate.open()
    assert gate.acquire((0, 0), "big1", stop.is_set) and gate.acquire((0, 1), "big2", stop.is_set)
    assert gate.acquire((0, 2), "big3", stop.is_set)
    got = []
    t = threading.Thread(target=lambda: got.append(gate.acquire((1, 0), "s1", stop.is_set))); t.start()
    time.sleep(0.3); assert not got                       # 3.0 + 0.75 does not fit the budget
    gate.release("big2"); t.join(3); assert got == [True]  # 1 + 1 + 0.75 fits
    got2 = []
    t2 = threading.Thread(target=lambda: got2.append(gate.acquire((1, 1), "big1", stop.is_set))); t2.start()
    time.sleep(0.3); assert not got2                      # big1 still runs in milestone 0
    stop.set(); t2.join(5); assert got2 == [False]        # a stopped milestone gives up its place in the queue
    assert ((1, 1), "big1") not in gate.waiting


def test_status_tracks_several_running_milestones(tmp_path):
    import threading
    from utils import run003 as R3
    ms = [{"id": "A", "label": "A", "wave": 3, "planned": 4, "kind": "main"},
          {"id": "B", "label": "B", "wave": 3, "planned": 2, "kind": "holdout"}]
    st = R3.Status({}, ms, {3: 7.0}, path=tmp_path / "status.json", site_builder=None)
    class S:  # a stand-in study
        def __init__(self, done): self.lock, self.completed = threading.Lock(), set(done)
    sa, sb = S({"a1"}), S(set())
    st.start("A", ["a1", "a2", "a3", "a4"], None, 1, {"a1": 1, "a2": 1, "a3": 2, "a4": 2}, study=sa)
    st.start("B", ["b1", "b2"], None, 0, study=sb)
    assert st._cur == "A" and st.running() == ["A", "B"]
    sa.completed |= {"a2"}; sb.completed |= {"b1"}
    st.tick(force=True)
    assert st.m("A")["done"] == 2 and st.m("A")["plans_done"] == 1 and st.m("B")["done"] == 1
    sa.completed |= {"a3", "a4"}
    st.finish("A", sa, {"stopped_by_deadline": False})
    assert st.m("A")["status"] == "complete" and st._cur == "B"
    st.finish("B", sb, {"stopped_by_deadline": False})
    assert st.m("B")["status"] == "partial" and st._cur is None
    import json
    snap = json.loads((tmp_path / "status.json").read_text())
    assert snap["overall"]["running"] == [] and snap["overall"]["done"] == 5


def test_status_cube_uses_plan_pseudonyms_only():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("site_run3", Path(__file__).parents[1] / "site" / "run3.py")
    S3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S3)
    rows = [{"selection_order": so, "element_id": "E02", "element": "Root cause(s)", "priority_id": "P1", "model_id": "m",
             "method": "M2", "sequence": "B", "held_out": so == 7, "level": None if so == 7 else 2,
             "quotes_offered": 1, "quotes_verified_verbatim": 1} for so in (3, 7)]
    a = S3.cube(rows, b"k" * 16)
    b = S3.cube(rows, b"k" * 16)
    c = S3.cube(rows, b"j" * 16)
    assert a == b and a["pl"] != c["pl"]                       # stable for one key, different for another
    assert all(p.startswith("Plan ") and p[5:] not in ("3", "7") for p in a["pl"])
    assert sorted(r[5] for r in a["r"]) == [0, 2]               # held out = 0, never a fake level
    assert "selection_order" not in json.dumps(a) and S3.cube([], b"k" * 16) is None


def test_status_box_and_per_model_stats():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("site_run3b", Path(__file__).parents[1] / "site" / "run3.py")
    S3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S3)
    b = S3.box([1, 2, 2, 2, 3, 2, 2, 4])
    assert b["med"] == 2 and b["q1"] == 2 and b["q3"] == 2.25 and b["out"] == [1, 3, 4] and b["n"] == 8
    rows = [{"selection_order": so, "element_id": "E02", "element": "R", "priority_id": "P1", "model_id": m, "method": "M2",
             "sequence": sq, "held_out": False, "held_out_reason": None, "level": lv, "quotes_offered": 0, "quotes_verified_verbatim": 0}
            for so in (11, 12) for m, sq, lv in (("a", "A", 2), ("a", "B", 3), ("b", "A", 2), ("b", "B", 2))]
    out = S3.summarise(rows, "main")
    aw = out["models"]["a"]["agreement_with"]["b"]
    assert aw["units"] == 4 and aw["same"] == 0.5 and aw["diff"] == 0.5
    assert out["models"]["a"]["same_as_others"] == 0.5 and out["boxes"]["by_model"]["a"]["n"] == 2
    assert "11" not in json.dumps({k: out[k] for k in ("models", "boxes")})   # no plan positions in the output


def test_retest_milestones_follow_the_first_stage():
    flt = R3.focus_filter(["E02", "E07"], ["P1", "P2"])
    ms = R3.plan_milestones(_manifest(), _units(), MODELS, [(2, [3, 1]), (3, [3, 1])], flt, 8, 4, True)
    rt = R3.plan_retest_milestones(_units(), MODELS, ["D01"], [3, 1], flt, 8)
    out = R3.insert_after_first_stage(ms, rt)
    ids = [m["id"] for m in out]
    assert ids == ["S002-W3", "HOLD-W3", "S002-W1", "HOLD-W1", "RT001-W3", "RT001-W1", "S003-W3", "S003-W1"]
    assert [m["planned"] for m in rt] == [4 * 1 * 8, 4 * 2 * 8] and all(m["kind"] == "retest" for m in rt)
    assert R3.insert_after_first_stage(ms[:4], rt)[-2:] == rt          # no later stage: appended at the end


def test_retest_pair_statistics():
    from utils import retest as T
    df = pd.DataFrame({"level_1": [1, 2, 2, 3, 4, None], "level_2": [1, 2, 3, 3, 4, 2],
                       "level_init_1": [1, 2, 2, 3, 4, 2], "level_init_2": [1, 2, 3, 3, 4, 2],
                       "status_1": ["COMPLETED_VALID"] * 5 + ["INVALID_RESPONSE"], "status_2": ["COMPLETED_VALID"] * 6,
                       "same_text_initial": [True, True, False, True, True, None],
                       "conf_init_1": [None] * 6, "conf_init_2": [None] * 6, "reassess_1": [0] * 6, "reassess_2": [0] * 6,
                       "method": ["M1"] * 6})
    s = T._stats(df)
    assert s["pairs"] == 6 and s["both_scored"] == 5 and s["changed"] == 1
    assert s["same_level"] == 0.8 and s["mean_shift"] == 0.2 and s["within_one"] == 1.0
    assert s["same_text_initial"] == 0.8 and abs(s["same_status"] - 5 / 6) < 1e-3 and s["same_reassessments"] is None


def test_site_stages_attach_retest_to_its_plan_stage():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("site_run3c", Path(__file__).parents[1] / "site" / "run3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ms = [{"id": "S010-W3", "kind": "main", "sample": 10, "plans_total": 10, "plans_new": 10, "wave": 3, "status": "complete",
           "remaining": 0}, {"id": "HOLD-W3", "kind": "holdout", "wave": 3, "status": "complete", "remaining": 0},
          {"id": "RT003-W3", "kind": "retest", "sample": 3, "plans_total": 3, "plans_new": 3, "wave": 3, "status": "pending",
           "remaining": 1080, "eta_min": 300.0},
          {"id": "S025-W3", "kind": "main", "sample": 25, "plans_total": 25, "plans_new": 15, "wave": 3, "status": "pending"}]
    st = mod.stages({"milestones": ms})
    assert [s["title"] for s in st] == ["Plans 1–10", "Plans 11–25"]
    assert [m["id"] for m in st[0]["retests"]] == ["RT003-W3"] and st[0]["ratings_left"] == 1080 and not st[0]["complete"]


def _review_df(seed=7):
    """Synthetic analysis-set table: 3 models x 6 plans x 4 units x 4 methods x 2 sequences with known effects."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    pe, ue = rng.normal(0, 0.4, 6), rng.normal(0, 0.3, (6, 4))
    rows = []
    for mi, m in enumerate(("ma", "mb", "mc")):
        for p in range(6):
            for u in range(4):
                for meth in ("M1", "M2", "M3", "M4"):
                    for seq in ("A", "B"):
                        y = 2.5 + 0.2 * mi + pe[p] + ue[p, u] + 0.3 * (meth == "M2") - 0.4 * (seq == "B") + rng.normal(0, 0.3)
                        rows.append({"model_id": m, "dbn": f"P{p}", "unit": f"P{p}|E0{u % 2 + 2}|P{u // 2 + 1}",
                                     "element_id": f"E0{u % 2 + 2}", "priority_id": f"P{u // 2 + 1}", "method": meth,
                                     "sequence": seq, "scored": True, "final_level": y})
    return pd.DataFrame(rows)


