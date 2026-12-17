"""Shared fixtures: real rubric files (read-only), a synthetic plan, and a fake local backend (no model calls)."""
import json
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.fixtures import BASE, plan_to_doc  # noqa: E402
from utils.prompts import METHODS, expected_field_order  # noqa: E402
from utils.rubric import parse_detailed_rubric, parse_original_rubric  # noqa: E402


@pytest.fixture(scope="session")
def rubrics():
    return parse_original_rubric(ROOT / "original_rubric.pdf"), parse_detailed_rubric(ROOT / "detailed_rubric.xlsx")


@pytest.fixture()
def syn_doc():
    return plan_to_doc(BASE, "SYN-TEST-B")


def fake_response(order, ids, detailed=True, level=3, score=60, confidence=95, quote=None, page=3):
    """A schema-valid response with fields in `order`."""
    q = quote or BASE["goals"][0][:70]
    crit = OrderedDict()
    for i in ids:
        c = OrderedDict([("evidence", [{"quote": q, "page": page}]), ("status", "SATISFIED")])
        if detailed:
            c["level"] = level
        c["note"] = "ok"
        crit[i] = c
    vals = {"level": level, "score": score, "criteria": crit, "missing_evidence": "none", "explanation": "test",
            "confidence": confidence}
    return json.dumps(OrderedDict((k, vals[k]) for k in order))


class FakeCli:
    """Stands in for Ollama.chat. `conf_seq[i]` is the confidence returned on the i-th call for one evaluation."""

    def __init__(self, conf_seq=(95,), fail_first=0, invalid_calls=0):
        self.calls = []
        self.conf_seq = list(conf_seq)
        self.fail_first = fail_first
        self.invalid_calls = invalid_calls      # the first N calls of every evaluation return JSON cut off at the token limit
        self.per_eval = {}

    def chat(self, model, messages, schema, options, timeout, keep_alive="30m"):
        from utils.model_runner import TechnicalError

        self.calls.append({"model": model, "n_messages": len(messages), "options": options})
        if self.fail_first > 0:
            self.fail_first -= 1
            raise TechnicalError("simulated timeout")
        schema = schema["oneOf"][0] if "oneOf" in schema else schema      # band-enforced schema: one variant per level
        order = list(schema["properties"])
        ids = list(schema["properties"]["criteria"]["properties"])
        detailed = "level" in schema["properties"]["criteria"]["properties"][ids[0]]["properties"]
        k = model + messages[1]["content"].split("\n\nFORMAT REPAIR")[0]   # a repair request shares the evaluation counter
        n = self.per_eval.get(k, 0)
        self.per_eval[k] = n + 1
        raw = fake_response(order, ids, detailed, confidence=self.conf_seq[min(n, len(self.conf_seq) - 1)])
        cut = n < self.invalid_calls
        if cut:
            raw = raw[: len(raw) // 2]
        return {"raw": raw, "done_reason": "length" if cut else "stop", "prompt_eval_count": 3000, "eval_count": 400, "total_duration_s": 0.01,
                "load_duration_s": 0.0, "prompt_eval_duration_s": 0.0, "eval_duration_s": 0.0, "wall_s": 0.01,
                "started_at": 0.0, "finished_at": 0.01}
