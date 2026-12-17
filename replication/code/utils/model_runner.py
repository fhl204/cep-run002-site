"""Local inference (Ollama), evaluation planning, keyed checkpointing, bounded-concurrency workers,
technical retries and confidence-based reassessment.

Persistence layout (append-only JSONL, single writer thread):
  <store>/raw_responses/<MODEL>.jsonl        every model call (initial, reassessment, technical retry, root cause)
  <store>/evaluation_results/<MODEL>.jsonl   one final record per evaluation key (latest record wins on resume)
  <store>/evaluation_results/rootcause_<MODEL>.jsonl  supplementary Five Whys checks
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import threading
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import requests

from .common import JsonlWriter, Logger, hash_obj, now_iso, read_json, read_jsonl, sha256_text, write_json
from .extraction import RETRIEVAL_MAP, collect_pieces, pack_evidence
from .prompts import (MAX_FORMAT_REPAIRS_DEFAULT, METHODS, PROMPT_VERSION, repair_messages, RC_PROMPT_VERSION, build_messages, output_schema, rc_messages, rc_schema,
                      reassessment_messages)
from .rubric import ELEMENTS
from .validation import DocIndex, deterministic_flags, validate_rc, validate_response

ABSTAINED = "ABSTAINED_INSUFFICIENT_EVIDENCE"


def repair_reason(v: dict, res: dict) -> tuple[str, str]:
    """(flag code, reason shown to the model) for a format-repair request."""
    if res.get("done_reason") == "length":
        return "output_token_limit", "it ran out of output tokens before the JSON was complete (be more concise)"
    if not v.get("parsed"):
        return "unparseable", "it was not valid JSON"
    errs = "; ".join(map(str, (v.get("schema_errors") or [])[:3]))
    return "schema", f"it did not match the required format ({errs})" if errs else "it did not match the required format"
FINAL_STATUSES = {"COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE", "INVALID_RESPONSE", ABSTAINED}
PER_PRIORITY = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E10", "E11"]
SIG_STATUSES = {"TSI", "ATSI", "CSI"}


# ============================================================================== Ollama backend
class TechnicalError(Exception):
    pass


class Ollama:
    def __init__(self, url: str = "http://127.0.0.1:11434"):
        self.url = url.rstrip("/")

    def version(self) -> str | None:
        try:
            return requests.get(self.url + "/api/version", timeout=5).json().get("version")
        except Exception:
            return None

    def tags(self) -> dict:
        r = requests.get(self.url + "/api/tags", timeout=30).json()
        return {m["name"]: m for m in r.get("models", [])}

    def show(self, model: str) -> dict:
        return requests.post(self.url + "/api/show", json={"model": model}, timeout=60).json()

    def ps(self) -> list[dict]:
        try:
            return requests.get(self.url + "/api/ps", timeout=10).json().get("models", [])
        except Exception:
            return []

    def unload(self, model: str) -> None:
        try:
            requests.post(self.url + "/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except Exception:
            pass

    def chat(self, model: str, messages: list[dict], schema: dict | None, options: dict, timeout: float,
             keep_alive: str = "30m") -> dict:
        payload = {"model": model, "messages": messages, "stream": False, "options": options, "keep_alive": keep_alive}
        if schema is not None:
            payload["format"] = schema
        t0 = time.time()
        mono0 = time.monotonic()
        try:
            r = requests.post(self.url + "/api/chat", json=payload, timeout=timeout)
        except requests.exceptions.Timeout as e:
            raise TechnicalError(f"timeout after {timeout}s") from e
        except requests.exceptions.RequestException as e:
            raise TechnicalError(f"request error: {e}") from e
        if r.status_code != 200:
            raise TechnicalError(f"HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        content = (j.get("message") or {}).get("content", "")
        if not content.strip():
            raise TechnicalError("empty response content")
        ns = 1e9
        return {"raw": content, "done_reason": j.get("done_reason"), "prompt_eval_count": j.get("prompt_eval_count"),
                "eval_count": j.get("eval_count"), "total_duration_s": (j.get("total_duration") or 0) / ns,
                "load_duration_s": (j.get("load_duration") or 0) / ns,
                "prompt_eval_duration_s": (j.get("prompt_eval_duration") or 0) / ns,
                "eval_duration_s": (j.get("eval_duration") or 0) / ns, "wall_s": round(time.monotonic() - mono0, 3),
                "started_at": t0, "finished_at": time.time()}


def ensure_server(url: str, env: dict, log_path: Path, wait_s: int = 60) -> dict:
    """Start `ollama serve` with the documented environment if no server answers. Returns status info."""
    cli = Ollama(url)
    v = cli.version()
    if v:
        return {"running": True, "started_by_notebook": False, "version": v}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ, **{k: str(v) for k, v in env.items()})
    subprocess.Popen(["ollama", "serve"], env=full_env, stdout=open(log_path, "a"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    for _ in range(wait_s):
        time.sleep(1)
        v = cli.version()
        if v:
            return {"running": True, "started_by_notebook": True, "version": v, "env": env}
    return {"running": False, "started_by_notebook": True, "version": None, "env": env}


def resolve_models(cli: Ollama, registry: list[dict]) -> list[dict]:
    """Resolve each requested model identity to an installed Ollama tag + digest + metadata. No substitution."""
    tags = cli.tags()
    out = []
    for m in registry:
        rec = dict(m)
        t = tags.get(m["ollama_tag"])
        if not t:
            rec.update(available=False, blocker=f"Ollama tag {m['ollama_tag']} not installed (run: ollama pull {m['ollama_tag']})")
            out.append(rec)
            continue
        sh = cli.show(m["ollama_tag"])
        info = sh.get("model_info", {}) or {}
        ctx = next((v for k, v in info.items() if k.endswith(".context_length")), None)
        det = t.get("details", {})
        lic = sh.get("license") or ""
        rec.update(available=True, blocker=None, digest=t.get("digest"), size_bytes=t.get("size"),
                   family=det.get("family"), parameter_size=det.get("parameter_size"),
                   quantization=det.get("quantization_level"), format=det.get("format"),
                   native_context_length=ctx, template_sha256=sha256_text(sh.get("template") or ""),
                   modelfile_parameters=sh.get("parameters"), license_head=lic.strip().splitlines()[0][:160] if lic.strip() else None,
                   license_sha256=sha256_text(lic) if lic else None, capabilities=sh.get("capabilities"))
        out.append(rec)
    return out


def model_identity(m: dict, inference: dict) -> dict:
    return {"model_id": m["model_id"], "ollama_tag": m["ollama_tag"], "digest": m.get("digest"), "inference": inference}


# ============================================================================== planning
def plan_units(doc: dict) -> list[dict]:
    """All document-element-scope units with applicability status (no model calls)."""
    units = []
    dbn, sha = doc["dbn"], doc["sha256"]

    def unit(e, pid, status, rationale, label=None):
        uid = f"{dbn}|{e}|{pid or 'PLAN'}"
        units.append({"unit_id": uid, "dbn": dbn, "doc_sha256": sha, "element_id": e, "element_name": ELEMENTS[e],
                      "priority_id": pid, "scope": "whole_plan" if e == "E12" else "priority", "source_label": label,
                      "applicability": status, "rationale": rationale})

    pr = doc["priorities"]
    acc = (doc.get("accountability_status") or "").upper().strip()
    for pid, info in pr.items():
        for e in PER_PRIORITY:
            if info["status"] == "PRESENT":
                prim = RETRIEVAL_MAP[e]["primary"]
                found = set(info.get("subsections_found", []))
                if not (found & set(prim)):
                    unit(e, pid, "EXTRACTION_FAILURE", f"Mapped plan section(s) {prim} not located for this priority; not scored.",
                         info.get("source_label"))
                else:
                    unit(e, pid, "APPLICABLE", "Priority present in plan; element evaluated per priority.", info.get("source_label"))
            elif info["status"] == "NOT_IN_PLAN_TEMPLATE":
                unit(e, pid, "NOT_APPLICABLE", info["rationale"])
            else:
                unit(e, pid, "EXPECTED_SECTION_MISSING", info["rationale"], info.get("toc_label"))
    # E09 SIG
    sig_prs = [pid for pid, i in pr.items() if i["status"] == "PRESENT" and i.get("has_sig")]
    if acc in SIG_STATUSES:
        for pid in sig_prs:
            unit("E09", pid, "APPLICABLE", f"Accountability status {acc}; SIG expenditures section present for this priority.",
                 pr[pid].get("source_label"))
        if not sig_prs:
            unit("E09", None, "APPLICABILITY_UNKNOWN", f"Accountability status {acc} but no SIG expenditures section located; "
                 "SIG funding cannot be confirmed or excluded.")
    elif acc.startswith("LSI") or acc == "LOCAL SUPPORT AND IMPROVEMENT":
        if sig_prs:
            unit("E09", None, "APPLICABILITY_UNKNOWN", "LSI plan containing a SIG section; eligibility ambiguous - flagged for review.")
        else:
            unit("E09", None, "NOT_APPLICABLE", "Accountability status LSI (not TSI/ATSI/CSI); no SIG expenditures section.")
    else:
        unit("E09", None, "APPLICABILITY_UNKNOWN", f"Accountability status not determined ({acc or 'missing'}).")
    if any(i["status"] == "PRESENT" for i in pr.values()):
        unit("E12", None, "APPLICABLE", "Whole-plan Overall criterion; evaluated once per document and condition.")
    else:
        unit("E12", None, "EXTRACTION_FAILURE", "No Section 5 priority located; whole plan cannot be assessed.")
    return units


def evidence_budget_chars(unit: dict, orig: dict, det: dict, policy: dict) -> int:
    """Identical evidence for every model/method/sequence: budget derived from the longest method prompt for the unit."""
    longest = 0
    for m in METHODS:
        for s in ("A", "B"):
            msgs, _, _ = build_messages(m, s, orig=orig, det=det, dbn=unit["dbn"], element_id=unit["element_id"],
                                        priority_id=unit["priority_id"], source_label=unit.get("source_label"), evidence_text="")
            longest = max(longest, sum(len(x["content"]) for x in msgs))
    cpt = policy["chars_per_token_worst"]
    tokens_free = policy["prompt_token_target"] - policy["template_overhead_tokens"] - longest / cpt
    return max(0, int(tokens_free * cpt))


def build_packets(doc: dict, units: list[dict], orig: dict, det: dict, policy: dict) -> dict:
    packets = {}
    for u in units:
        if u["applicability"] != "APPLICABLE":
            continue
        budget = evidence_budget_chars(u, orig, det, policy)
        pk = pack_evidence(doc, u["element_id"], u["priority_id"], budget)
        pk["packet_id"] = hash_obj({"unit": u["unit_id"], "text": pk["text"]}, 16)
        packets[u["unit_id"]] = pk
    return packets


def evaluation_key(*, exp_version, methodology_hash, doc_sha, identity, method, sequence, element_id, priority_id,
                   rubric_sha, evidence_config_hash) -> str:
    return hash_obj({"experiment_version": exp_version, "methodology_hash": methodology_hash, "doc_sha256": doc_sha,
                     "model": identity, "method": method, "sequence": sequence, "element_id": element_id,
                     "priority_id": priority_id, "rubric_sha256": rubric_sha, "prompt_version": PROMPT_VERSION,
                     "evidence_config_hash": evidence_config_hash}, 32)


def rc_key(*, exp_version, methodology_hash, doc_sha, identity, priority_id, evidence_config_hash, rc_spec_hash) -> str:
    return hash_obj({"experiment_version": exp_version, "methodology_hash": methodology_hash, "doc_sha256": doc_sha,
                     "model": identity, "priority_id": priority_id, "rc_prompt_version": RC_PROMPT_VERSION,
                     "evidence_config_hash": evidence_config_hash, "rc_spec_hash": rc_spec_hash, "kind": "root_cause"}, 32)


# ============================================================================== execution
class ModelGate:
    """Shared by milestones that run at the same time (Run 3, update of 16 Dec):
    - the models running at once must fit a GPU budget (a 7-8B model counts 1, smaller ones less);
    - a model runs in one milestone at a time;
    - a free place goes to the earliest waiting milestone, then the model order within it. Strict order: a later, smaller
      model never jumps ahead of an earlier one that does not fit yet, so the earliest milestone is never starved.
    Every run registers its models before the gate opens, so the order does not depend on which thread starts first."""

    def __init__(self, budget: float, places: int, weight: dict | None = None):
        self.budget, self.places, self.weight = float(budget), max(1, int(places)), dict(weight or {})
        self.cv = threading.Condition()
        self.busy: dict[str, float] = {}
        self.waiting: list[tuple] = []
        self.runs = 0
        self.is_open = False
        self.history: list[tuple] = []       # (time, model, key) of every start, for the log and tests

    def w(self, mid):
        return float(self.weight.get(mid, 1.0))

    def register(self, entries: list[tuple]):
        """entries: (key, model_id), key = (milestone rank, model position)."""
        with self.cv:
            self.waiting.extend(entries)
            self.runs += 1
            self.cv.notify_all()

    def open(self):
        with self.cv:
            self.is_open = True
            self.cv.notify_all()

    def _fits(self, mid):
        load = sum(self.busy.values())
        return len(self.busy) < self.places and (not self.busy or load + self.w(mid) <= self.budget + 1e-9)

    def acquire(self, key, mid, stop) -> bool:
        entry = (key, mid)
        with self.cv:
            try:
                while not stop():
                    if self.is_open and mid not in self.busy:
                        elig = [e for e in self.waiting if e[1] not in self.busy]
                        if elig and min(elig) == entry and self._fits(mid):
                            self.busy[mid] = self.w(mid)
                            self.history.append((time.time(), mid, key))
                            return True
                    self.cv.wait(timeout=2)
                return False
            finally:
                if entry in self.waiting:
                    self.waiting.remove(entry)
                self.cv.notify_all()

    def release(self, mid):
        with self.cv:
            self.busy.pop(mid, None)
            self.cv.notify_all()


class Study:
    """Holds frozen inputs + the store; executes evaluation tasks with keyed resume."""

    def __init__(self, cfg: dict, protocol: dict, orig: dict, det: dict, models: list[dict], docs: dict, units: dict,
                 packets: dict, store: Path, log: Logger, run_label: str = "production"):
        self.cfg, self.protocol, self.orig, self.det = cfg, protocol, orig, det
        self.models = {m["model_id"]: m for m in models}
        self.docs, self.units, self.packets = docs, units, packets  # keyed by dbn
        self.store = Path(store)
        self.log = log
        self.run_label = run_label
        self.cli = Ollama(cfg["OLLAMA_URL"])
        self.writer = JsonlWriter()
        self.session_id = uuid.uuid4().hex[:10]
        self.inference = protocol["inference"]
        self.idx_cache: dict[str, DocIndex] = {}
        self.stop_flag = threading.Event()
        self.deadline = None
        self.counters: dict[str, Counter] = defaultdict(Counter)
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight_seen = 0
        self.completed = self._load_completed()

    # ---------------------------------------------------------------- store helpers
    def _eval_path(self, model_id):
        return self.store / "evaluation_results" / f"{model_id}.jsonl"

    def _rc_path(self, model_id):
        return self.store / "evaluation_results" / f"rootcause_{model_id}.jsonl"

    def _raw_path(self, model_id):
        return self.store / "raw_responses" / f"{model_id}.jsonl"

    def _load_completed(self) -> set:
        done = set()
        for p in (self.store / "evaluation_results").glob("*.jsonl"):
            for r in read_jsonl(p):
                if r.get("status") in FINAL_STATUSES or (r.get("kind") == "root_cause" and r.get("status") in ("COMPLETED_VALID", "INVALID_RESPONSE")):
                    done.add(r["eval_id"])
        return done

    def index(self, dbn) -> DocIndex:
        if dbn not in self.idx_cache:
            self.idx_cache[dbn] = DocIndex(self.docs[dbn])
        return self.idx_cache[dbn]

    def identity(self, model_id):
        return model_identity(self.models[model_id], self.inference)

    # ---------------------------------------------------------------- task lists
    def eval_tasks(self, dbns, model_ids, methods, sequences, unit_filter=None) -> list[dict]:
        tasks = []
        for dbn in dbns:
            for u in self.units[dbn]:
                if u["applicability"] != "APPLICABLE" or (unit_filter and not unit_filter(u)):
                    continue
                for mid in model_ids:
                    for meth in methods:
                        for seq in sequences:
                            rsha = self.orig["sha256"] if METHODS[meth]["rubric"] == "original" else self.det["sha256"]
                            key = evaluation_key(exp_version=self.cfg["EXPERIMENT_VERSION"],
                                                 methodology_hash=self.protocol["methodology_hash"],
                                                 doc_sha=u["doc_sha256"], identity=self.identity(mid), method=meth,
                                                 sequence=seq, element_id=u["element_id"], priority_id=u["priority_id"],
                                                 rubric_sha=rsha, evidence_config_hash=self.protocol["evidence_config_hash"])
                            tasks.append({"kind": "evaluation", "eval_id": key, "unit": u, "model_id": mid, "method": meth,
                                          "sequence": seq})
        return tasks

    def rc_tasks(self, dbns, model_ids, unit_filter=None) -> list[dict]:
        tasks = []
        for dbn in dbns:
            for u in self.units[dbn]:
                if u["element_id"] != "E02" or u["applicability"] != "APPLICABLE" or (unit_filter and not unit_filter(u)):
                    continue
                for mid in model_ids:
                    key = rc_key(exp_version=self.cfg["EXPERIMENT_VERSION"], methodology_hash=self.protocol["methodology_hash"],
                                 doc_sha=u["doc_sha256"], identity=self.identity(mid), priority_id=u["priority_id"],
                                 evidence_config_hash=self.protocol["evidence_config_hash"],
                                 rc_spec_hash=self.protocol["rc_spec_hash"])
                    tasks.append({"kind": "root_cause", "eval_id": key, "unit": u, "model_id": mid})
        return tasks

    # ---------------------------------------------------------------- model calls
    def _call(self, task, messages, schema, kind, attempt_index, reassess_index, num_predict) -> tuple[dict | None, list[dict]]:
        """One substantive attempt with bounded technical retries. Returns (result|None, attempt records)."""
        m = self.models[task["model_id"]]
        opts = dict(self.inference["options"])
        opts["num_predict"] = num_predict
        opts["seed"] = int(task["eval_id"][:8], 16) % (2 ** 31)
        recs = []
        for retry in range(self.cfg["MAX_TECHNICAL_RETRIES"] + 1):
            att_id = f"{task['eval_id'][:16]}-{self.session_id}-{attempt_index}-{retry}"
            rec = {"attempt_id": att_id, "eval_id": task["eval_id"], "kind": kind if retry == 0 else "technical_retry",
                   "substantive_kind": kind, "attempt_index": attempt_index, "reassessment_index": reassess_index,
                   "technical_retry_index": retry, "model_id": m["model_id"], "ollama_tag": m["ollama_tag"],
                   "digest": m.get("digest"), "messages_sha": hash_obj(messages, 16), "schema_sha": hash_obj(schema, 16),
                   "options": opts, "session_id": self.session_id, "run_label": self.run_label}
            with self.lock:
                self.inflight += 1
                self.max_inflight_seen = max(self.max_inflight_seen, self.inflight)
            try:
                res = self.cli.chat(m["ollama_tag"], messages, schema, opts, self.cfg["REQUEST_TIMEOUT_S"])
                rec.update(res, error=None, inflight_at_start=self.inflight)
                self.writer.put(self._raw_path(m["model_id"]), rec)
                recs.append(rec)
                return res, recs
            except TechnicalError as e:
                rec.update(raw=None, error=str(e), finished_at=time.time())
                self.writer.put(self._raw_path(m["model_id"]), rec)
                recs.append(rec)
                time.sleep(min(30, 3 * (retry + 1)))
            finally:
                with self.lock:
                    self.inflight -= 1
        return None, recs

    def run_evaluation(self, task: dict) -> dict:
        u, meth, seq, mid = task["unit"], task["method"], task["sequence"], task["model_id"]
        pk = self.packets[u["dbn"]][u["unit_id"]]
        msgs, ids, comp = build_messages(meth, seq, orig=self.orig, det=self.det, dbn=u["dbn"], element_id=u["element_id"],
                                         priority_id=u["priority_id"], source_label=u.get("source_label"),
                                         evidence_text=pk["text"])
        schema = output_schema(meth, seq, ids)
        idx = self.index(u["dbn"])
        whole = u["element_id"] == "E12"
        t0 = time.monotonic()
        attempts, validations = [], []
        flags = []
        res, recs = self._call(task, msgs, schema, "initial", 0, 0, self.inference["num_predict_initial"])
        attempts.extend(recs)
        status = None
        final_v = None
        if res is None:
            status = "TECHNICAL_ERROR"
        else:
            v0 = validate_response(res["raw"], meth, seq, ids, idx, pk["text"], u["priority_id"], whole)
            v0["attempt_id"] = recs[-1]["attempt_id"]
            v0["done_reason"] = res["done_reason"]
            validations.append(v0)
            # format repair: an invalid response gets up to MAX_FORMAT_REPAIRS fresh requests before it counts as unscored
            n_rep = 0
            while not v0["valid"] and n_rep < self.cfg.get("MAX_FORMAT_REPAIRS", MAX_FORMAT_REPAIRS_DEFAULT):
                n_rep += 1
                code, reason = repair_reason(v0, res)
                flags.append("FORMAT_REPAIR_ATTEMPTED:" + code)
                spare = self.inference["options"]["num_ctx"] - (res.get("prompt_eval_count") or 0) - 64
                npred = max(self.inference["num_predict_initial"], min(spare, int(self.inference["num_predict_initial"] * 1.5)))
                r2, recs2 = self._call(task, repair_messages(msgs, reason), schema, "format_repair", 100 + n_rep, 0, npred)
                attempts.extend(recs2)
                if r2 is None:
                    flags.append("FORMAT_REPAIR_TECHNICAL_ERROR")
                    break
                v2 = validate_response(r2["raw"], meth, seq, ids, idx, pk["text"], u["priority_id"], whole)
                v2["attempt_id"] = recs2[-1]["attempt_id"]
                v2["done_reason"] = r2["done_reason"]
                v2["format_repair"] = n_rep
                validations.append(v2)
                if v2["valid"]:
                    flags.append("FORMAT_REPAIRED")
                v0, res = v2, r2
            if not v0["valid"]:
                status, final_v = "INVALID_RESPONSE", v0
                if res.get("done_reason") == "length":
                    flags.append("INVALID_RESPONSE:output_token_limit")
            elif v0.get("abstained"):          # explicit abstention: final, not scored, never zero; no reassessment
                status, final_v = ABSTAINED, v0
            elif METHODS[meth]["confidence"]:
                thr = self.cfg["CONFIDENCE_THRESHOLDS"][meth]
                cur, cur_res, n_re = v0, res, 0
                while cur["confidence"] < thr and not cur.get("abstained") and n_re < self.cfg["MAX_REASSESSMENTS"]:
                    prev = json.dumps(json.loads(cur_res["raw"]), ensure_ascii=False, separators=(", ", ": "))
                    re_msgs = reassessment_messages(msgs, prev)
                    est = (cur_res.get("prompt_eval_count") or 0) + (cur_res.get("eval_count") or 0) + 160
                    npred = min(self.inference["num_predict_initial"], self.inference["options"]["num_ctx"] - est - 32)
                    if npred < self.inference["min_reassess_predict"]:
                        flags.append("REASSESSMENT_CONTEXT_LIMIT")
                        break
                    n_re += 1
                    r2, recs2 = self._call(task, re_msgs, schema, "reassessment", n_re, n_re, npred)
                    attempts.extend(recs2)
                    if r2 is None:
                        flags.append("REASSESSMENT_TECHNICAL_ERROR")
                        break
                    v2 = validate_response(r2["raw"], meth, seq, ids, idx, pk["text"], u["priority_id"], whole)
                    v2["attempt_id"] = recs2[-1]["attempt_id"]
                    v2["done_reason"] = r2["done_reason"]
                    validations.append(v2)
                    if not v2["valid"]:
                        flags.append("REASSESSMENT_INVALID")
                        break
                    cur, cur_res = v2, r2
                final_v = cur
                status = ABSTAINED if cur.get("abstained") else \
                    ("COMPLETED_VALID" if cur["confidence"] >= thr else "UNRESOLVED_LOW_CONFIDENCE")
            else:
                status, final_v = "COMPLETED_VALID", v0
        # the "initial" response for analysis is the first VALID one (a repaired response counts as the initial answer)
        init_v = next((v for v in validations if v.get("valid")), validations[0] if validations else None)
        rec = self._final_record(task, u, pk, comp, status, init_v, final_v, validations, attempts, flags, time.monotonic() - t0)
        self.writer.put(self._eval_path(mid), rec)
        return rec

    def _final_record(self, task, u, pk, comp, status, init_v, final_v, validations, attempts, flags, wall):
        m = self.models[task["model_id"]]
        meth = task["method"]
        thr = self.cfg["CONFIDENCE_THRESHOLDS"].get(meth) if METHODS[meth]["confidence"] else None
        det_flags = deterministic_flags(final_v) if final_v else []
        heur = (final_v or {}).get("heuristic_flags", [])
        n_re = sum(1 for a in attempts if a["substantive_kind"] == "reassessment" and a["technical_retry_index"] == 0)
        subst = [a for a in attempts if a["kind"] != "technical_retry"]
        rec = {
            "kind": "evaluation", "experiment_version": self.cfg["EXPERIMENT_VERSION"], "run_label": self.run_label,
            "methodology_hash": self.protocol["methodology_hash"], "eval_id": task["eval_id"], "dbn": u["dbn"],
            "doc_sha256": u["doc_sha256"], "model_id": m["model_id"], "model_wave": m["wave"], "model_tag": m["ollama_tag"],
            "model_digest": m.get("digest"), "backend": "ollama", "inference_options_hash": hash_obj(self.inference, 12),
            "method": meth, "sequence": task["sequence"], "element_id": u["element_id"], "element_name": u["element_name"],
            "priority_id": u["priority_id"], "priority_source_label": u.get("source_label"), "scope": u["scope"],
            "applicability": u["applicability"], "rubric_source": comp["rubric_source"],
            "rubric_sha256": self.orig["sha256"] if comp["rubric_source"] == "original_rubric" else self.det["sha256"],
            "rubric_block_sha": comp["rubric_block_sha"], "prompt_version": comp["prompt_version"],
            "messages_sha": comp["messages_sha"], "evidence_packet_id": pk["packet_id"],
            "evidence_config_hash": self.protocol["evidence_config_hash"],
            "evidence_chars": pk["meta"]["chars_used"], "evidence_primary_coverage": pk["meta"]["primary_coverage"],
            "evidence_truncated": pk["meta"]["truncated_primary"], "evidence_pages": pk["meta"]["pages"],
            "status": status, "threshold": thr,
            "n_attempts_substantive": len(subst), "n_reassessments": n_re,
            "n_technical_retries": sum(1 for a in attempts if a["kind"] == "technical_retry"),
            "n_format_repairs": sum(1 for a in attempts if a["kind"] == "format_repair"),
            "attempt_ids": [a["attempt_id"] for a in attempts],
            "initial_attempt_id": init_v["attempt_id"] if init_v else None,
            "final_attempt_id": final_v["attempt_id"] if final_v else None,
            "initial": _summ(init_v), "final": _summ(final_v),
            "final_criteria": (final_v or {}).get("criteria"), "final_missing_evidence": (final_v or {}).get("missing_evidence"),
            "final_explanation": (final_v or {}).get("explanation"),
            "attempt_validations": [_summ(v) for v in validations],
            "deterministic_flags": det_flags, "heuristic_flags": heur, "process_flags": flags,
            "threshold_met": (final_v or {}).get("confidence", -1) >= thr if (thr is not None and final_v and final_v.get("valid")) else None,
            "prompt_tokens_total": sum(a.get("prompt_eval_count") or 0 for a in attempts),
            "output_tokens_total": sum(a.get("eval_count") or 0 for a in attempts),
            "model_seconds_total": round(sum(a.get("total_duration_s") or 0 for a in attempts), 3),
            "wall_seconds": round(wall, 3), "finished_at": now_iso(), "session_id": self.session_id,
        }
        return rec

    def run_rc(self, task: dict) -> dict:
        u, mid = task["unit"], task["model_id"]
        pk = self.packets[u["dbn"]][u["unit_id"]]
        msgs = rc_messages(u["dbn"], u["priority_id"], u.get("source_label"), pk["text"])
        t0 = time.monotonic()
        res, recs = self._call(task, msgs, rc_schema(), "root_cause", 0, 0, self.inference["num_predict_initial"])
        if res is None:
            v, status = None, "TECHNICAL_ERROR"
        else:
            v = validate_rc(res["raw"], self.index(u["dbn"]), pk["text"], u["priority_id"])
            status = "COMPLETED_VALID" if v.get("valid") else "INVALID_RESPONSE"
        m = self.models[mid]
        rec = {"kind": "root_cause", "experiment_version": self.cfg["EXPERIMENT_VERSION"], "run_label": self.run_label,
               "eval_id": task["eval_id"], "dbn": u["dbn"], "doc_sha256": u["doc_sha256"], "model_id": mid, "model_wave": m["wave"],
               "priority_id": u["priority_id"], "evidence_packet_id": pk["packet_id"], "status": status,
               "attempt_ids": [a["attempt_id"] for a in recs], "result": v,
               "reuse_note": "One supplementary check per model x document x priority, shared by all 8 method/sequence conditions "
                             "(identical inputs and settings).",
               "prompt_tokens_total": sum(a.get("prompt_eval_count") or 0 for a in recs),
               "output_tokens_total": sum(a.get("eval_count") or 0 for a in recs),
               "model_seconds_total": round(sum(a.get("total_duration_s") or 0 for a in recs), 3),
               "wall_seconds": round(time.monotonic() - t0, 3), "finished_at": now_iso(), "session_id": self.session_id}
        self.writer.put(self._rc_path(mid), rec)
        return rec

    # ---------------------------------------------------------------- workers
    def run_tasks(self, tasks: list[dict], model_ids: list[str], max_workers: int, slots: int, progress_every: int = 200,
                  on_progress=None, gate: ModelGate | None = None, gate_rank: int = 0) -> dict:
        """Independent worker per model (bounded), each with `slots` concurrent requests; skips completed keys.
        With `gate`, the bound is shared with other milestones running at the same time (see ModelGate)."""
        pending = defaultdict(list)
        skipped = Counter()
        for t in tasks:
            if t["eval_id"] in self.completed:
                skipped[t["model_id"]] += 1
            else:
                pending[t["model_id"]].append(t)
        self.log(f"[{self.run_label}] tasks: {len(tasks)} planned, {sum(skipped.values())} already complete (reused), "
                 f"{sum(len(v) for v in pending.values())} to run; workers={max_workers} slots/worker={slots}")
        t_start = time.monotonic()
        done_counter = Counter()

        def worker(mid):
            q = pending[mid]
            qlock = threading.Lock()
            pos = [0]

            def slot():
                while not self.stop_flag.is_set():
                    if self.deadline and time.time() > self.deadline:
                        return
                    with qlock:
                        if pos[0] >= len(q):
                            return
                        t = q[pos[0]]
                        pos[0] += 1
                    try:
                        rec = self.run_evaluation(t) if t["kind"] == "evaluation" else self.run_rc(t)
                    except Exception as e:  # unexpected local error: record and continue
                        rec = {"status": "TECHNICAL_ERROR", "error": repr(e)}
                        self.log(f"ERROR {mid} {t['eval_id'][:12]}: {e!r}")
                    with self.lock:
                        c = self.counters[mid]
                        c["done"] += 1
                        c[rec.get("status", "?")] += 1
                        c["reassessments"] += rec.get("n_reassessments", 0) or 0
                        c["model_seconds"] += rec.get("model_seconds_total", 0) or 0
                        c["output_tokens"] += rec.get("output_tokens_total", 0) or 0
                        if rec.get("status") in FINAL_STATUSES or (t["kind"] == "root_cause" and rec.get("status") != "TECHNICAL_ERROR"):
                            self.completed.add(t["eval_id"])
                        done_counter[mid] += 1
                        tot = sum(done_counter.values())
                    if tot % progress_every == 0:
                        self._progress(pending, done_counter, t_start)
                    if on_progress:          # called after every task; the callback throttles itself
                        try:
                            on_progress(self)
                        except Exception as e:  # a status-page problem must never stop the run
                            self.log(f"on_progress error (ignored): {e!r}")

            ths = [threading.Thread(target=slot, name=f"{mid}-slot{i}") for i in range(slots)]
            for th in ths:
                th.start()
            for th in ths:
                th.join()

        active = [m for m in model_ids if pending.get(m)]
        sem = threading.Semaphore(max(1, max_workers))
        keys = {m: (gate_rank, model_ids.index(m)) for m in active}
        if gate is not None:
            gate.register([(keys[m], m) for m in active])

        def stopped():
            return self.stop_flag.is_set() or bool(self.deadline and time.time() > self.deadline)

        def gated(mid):
            if gate is None:
                with sem:
                    worker(mid)
                return
            if not gate.acquire(keys[mid], mid, stopped):
                return
            try:
                self.log(f"[{self.run_label}] {mid} starts ({len(pending[mid])} tasks)")
                worker(mid)
            finally:
                gate.release(mid)

        ths = [threading.Thread(target=gated, args=(m,), name=f"worker-{m}") for m in active]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        self.writer.flush()
        self._progress(pending, done_counter, t_start)
        elapsed = time.monotonic() - t_start
        remaining = {m: len(pending[m]) - done_counter[m] for m in pending}
        return {"planned": len(tasks), "reused": dict(skipped), "ran": dict(done_counter), "remaining": remaining,
                "elapsed_s": round(elapsed, 1), "max_inflight_observed": self.max_inflight_seen,
                "stopped_by_deadline": bool(self.deadline and time.time() > self.deadline),
                "stopped_early": self.stop_flag.is_set()}

    def _progress(self, pending, done_counter, t_start):
        el = time.monotonic() - t_start
        parts = []
        for m, q in pending.items():
            d = done_counter[m]
            rate = d / el * 60 if el > 0 else 0
            rem = len(q) - d
            eta = rem / (d / el) / 3600 if d else float("nan")
            c = self.counters[m]
            parts.append(f"{m}: {d}/{len(q)} ({rate:.1f}/min, est. {eta:.1f} h left; valid={c['COMPLETED_VALID']} "
                         f"invalid={c['INVALID_RESPONSE']} abstained={c[ABSTAINED]} unresolved={c['UNRESOLVED_LOW_CONFIDENCE']} "
                         f"tech={c['TECHNICAL_ERROR']})")
        self.log(f"[{self.run_label}] progress after {el/60:.1f} min | inflight max {self.max_inflight_seen} | " + " | ".join(parts))

    def close(self):
        self.writer.close()


def _summ(v: dict | None) -> dict | None:
    if not v:
        return None
    ev = v.get("evidence") or {}
    return {"attempt_id": v.get("attempt_id"), "valid": v.get("valid"), "parsed": v.get("parsed"),
            "schema_errors": v.get("schema_errors"), "order_ok": v.get("order_ok"), "emitted_order": v.get("emitted_order"),
            "level": v.get("level"), "score": v.get("score"), "confidence": v.get("confidence"), "band_ok": v.get("band_ok"),
            "done_reason": v.get("done_reason"), "evidence": ev,
            "criterion_statuses": {c["criterion_id"]: c["status"] for c in (v.get("criteria") or [])},
            "criterion_levels": {c["criterion_id"]: c.get("level") for c in (v.get("criteria") or [])},
            "explanation": v.get("explanation"), "heuristic_flags": v.get("heuristic_flags")}


# ============================================================================== resources
class ResourceMonitor:
    def __init__(self, cli: Ollama, path: Path, every_s: int = 30):
        self.cli, self.path, self.every = cli, Path(path), every_s
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True, name="resource-monitor")

    def start(self):
        self.t.start()
        return self

    def _run(self):
        import psutil

        self.path.parent.mkdir(parents=True, exist_ok=True)
        while not self.stop.is_set():
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            rec = {"t": now_iso(), "mem_total_gb": round(vm.total / 1e9, 2), "mem_available_gb": round(vm.available / 1e9, 2),
                   "mem_percent": vm.percent, "swap_used_gb": round(sw.used / 1e9, 2), "cpu_percent": psutil.cpu_percent(None),
                   "ollama_loaded": [{"name": m.get("name"), "size_gb": round((m.get("size") or 0) / 1e9, 2),
                                      "vram_gb": round((m.get("size_vram") or 0) / 1e9, 2)} for m in self.cli.ps()]}
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.stop.wait(self.every)

    def close(self):
        self.stop.set()


def calibrate_chars_per_token(cli: Ollama, models: list[dict], text: str, options: dict) -> dict:
    """Measure prompt tokens for one fixed calibration prompt per model (no generation beyond 1 token)."""
    out = {}
    msgs = [{"role": "user", "content": text}]
    for m in models:
        if not m.get("available"):
            continue
        r = cli.chat(m["ollama_tag"], msgs, None, dict(options, num_predict=1), timeout=600, keep_alive="2m")
        n = r["prompt_eval_count"]
        out[m["model_id"]] = {"prompt_tokens": n, "chars": len(text), "chars_per_token": round(len(text) / n, 4)}
    return out
