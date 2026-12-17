"""Run 3 - focused sections (needs analysis, key strategies, action steps).

Used by run_experiment.ipynb (Stage 10, Run 3 mode). Three jobs:
1. plan the milestones in the order the study runs them (25 plans: Wave 3 -> 2 -> 1, then 50 plans: Wave 3 -> 2 -> 1),
   with the holdout tests for each wave after that wave's first milestone;
2. keep a live, privacy-safe status file (outputs/run003/status.json) that the website's Status tab reads;
3. turn the stored records into documented rows: every row says what it is, how it was produced (method, prompt, model,
   parameters), what evidence was assessed, what the model answered (level, score, rationale) and anything unusual
   (reassessments, repairs, unverified quotes, held-out responses), plus runtime metadata.

Nothing here calls a model. Plan identifiers (DBNs) and plan text appear only in the internal workbook, never in the
status file.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .common import now_iso, sha256_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "run003"

ELEMENT_TEXT = {"E02": "Root cause(s)", "E03": "Priority need(s)", "E04": "Needs assessment: overall",
                "E07": "Key strategies", "E08": "Action steps"}
SECTION_GROUP = {"E02": "Needs analysis", "E03": "Needs analysis", "E04": "Needs analysis",
                 "E07": "Key strategies", "E08": "Action steps"}
PRIORITY_TEXT = {"P1": "Priority 1", "P2": "Priority 2", "P3": "Priority 3", "P4": "Priority 4", "P5": "Priority 5",
                 "ATT": "Attendance priority", "SWD": "Students with disabilities priority"}
PRIORITY_ORDER = ["P1", "ATT", "SWD", "P2", "P3", "P4", "P5"]   # run order: a narrowed scope never wastes finished work
METHOD_TEXT = {"M1": "M1 - original rubric wording (Level 1-4 descriptors from the supplied rubric PDF)",
               "M2": "M2 - detailed rubric (subcriteria from the supplied workbook)",
               "M3": "M3 - detailed rubric + self-rated confidence; a second look if confidence < 75 (at most 2)",
               "M4": "M4 - detailed rubric + self-rated confidence; a second look if confidence < 90 (at most 2)"}
SEQ_TEXT = {"A": "A - score first, then the explanation", "B": "B - explanation first, then the score"}
STATUS_TEXT = {"COMPLETED_VALID": "scored",
               "UNRESOLVED_LOW_CONFIDENCE": "scored; confidence stayed below the threshold after 2 second looks",
               "INVALID_RESPONSE": "held out: answer still invalid after one format-repair request",
               "ABSTAINED_INSUFFICIENT_EVIDENCE": "held out: model abstained",
               "TECHNICAL_ERROR": "held out: technical error (timeout or empty reply after retries)"}
SCORED = ("COMPLETED_VALID", "UNRESOLVED_LOW_CONFIDENCE")
HOLDOUT_KIND_TEXT = {"BASE": "Holdout base: the unchanged fictional plan",
                     "OMITTED": "Holdout test: evidence held out (omitted)",
                     "CONFLICTING": "Holdout test: conflicting evidence inserted",
                     "CONTROL": "Holdout control: formatting changed only"}


# ============================================================================== planning
def focus_filter(elements, priorities=None):
    els, prs = set(elements), (set(priorities) if priorities else None)
    return lambda u: u["element_id"] in els and (prs is None or u["priority_id"] in prs)


def unit_sort_key(u: dict, plan_order: dict) -> tuple:
    """Run order within a milestone: plan by plan (selection order), then priority (P1, ATT, SWD, P2-P5), then section.
    Plan-major since 2026-12-15 (scope update U4) so finished plans accumulate steadily; it was priority-major before."""
    p = u["priority_id"]
    return (plan_order.get(u["dbn"], 999), PRIORITY_ORDER.index(p) if p in PRIORITY_ORDER else 99, u["element_id"])


def plan_milestones(manifest: pd.DataFrame, units: dict, models: list[dict], schedule: list, flt, n_conditions: int,
                    holdout_units: int, run_holdout: bool = True) -> list[dict]:
    """schedule: [(25, [3, 2, 1]), (50, [3, 2, 1])]. Later sample sizes run only the plans not yet covered."""
    ms, covered, holdout_done = [], set(), set()
    for s, waves in schedule:
        col = f"in_sample_{s:03d}"           # the nested samples are prefixes of the selection order, so any size works
        dbns = (list(manifest.loc[manifest[col]].sort_values("selection_order")["dbn"]) if col in manifest
                else list(manifest.sort_values("selection_order")["dbn"].head(s)))
        new = [d for d in dbns if d not in covered]
        for w in waves:
            mids = [m["model_id"] for m in models if m["wave"] == w and m.get("available", True)]
            n_units = sum(1 for d in new for u in units.get(d, []) if u["applicability"] == "APPLICABLE" and flt(u))
            ms.append({"id": f"S{s:03d}-W{w}", "kind": "main", "label": f"{s} plans - Wave {w}", "sample": s, "wave": w,
                       "models": mids, "plans_new": len(new), "plans_total": len(dbns), "units": n_units,
                       "conditions": n_conditions, "planned": n_units * len(mids) * n_conditions,
                       "note": (f"adds plans {len(dbns) - len(new) + 1}-{len(dbns)}; plans already rated are reused"
                                if len(new) < len(dbns) else f"plans 1-{len(dbns)}")})
            if run_holdout and w not in holdout_done:
                holdout_done.add(w)
                ms.append({"id": f"HOLD-W{w}", "kind": "holdout", "label": f"Holdout tests - Wave {w}", "sample": None,
                           "wave": w, "models": mids, "plans_new": 0, "plans_total": 0, "units": holdout_units,
                           "conditions": n_conditions, "planned": holdout_units * len(mids) * n_conditions,
                           "note": "fictional plan: evidence omitted, conflicting, or reformatted only"})
        covered |= set(dbns)
    return ms



def plan_breadth_milestones(manifest: pd.DataFrame, units: dict, models: list[dict], n_plans: int, waves: list[int], flt,
                            conditions: list[str], dbns: list[str] | None = None) -> list[dict]:
    """Breadth stage: many plans, few conditions (Run 2's breadth check, scaled to Run 3's sections). One milestone per
    wave over the first n_plans of the nested sample; ratings that already exist in the 8-condition store (plans 1-25,
    same evaluation key) are reused, not re-run."""
    if dbns is None:
        dbns = list(manifest.loc[manifest[f"in_sample_{n_plans:03d}"]].sort_values("selection_order")["dbn"])
    ms = []
    for w in waves:
        mids = [m["model_id"] for m in models if m["wave"] == w and m.get("available", True)]
        n_units = sum(1 for d in dbns for u in units.get(d, []) if u["applicability"] == "APPLICABLE" and flt(u))
        ms.append({"id": f"B{n_plans:03d}-W{w}", "kind": "breadth", "label": f"Breadth: {len(dbns)} plans - Wave {w}",
                   "sample": n_plans, "wave": w, "models": mids, "plans_new": len(dbns), "plans_total": len(dbns),
                   "units": n_units, "conditions": len(conditions), "planned": n_units * len(mids) * len(conditions),
                   "note": f"plans 1-{len(dbns)}, one condition ({', '.join(conditions)}); "
                           "ratings already made in the 8-condition run are reused"})
    return ms


def plan_retest_milestones(units: dict, models: list[dict], dbns: list[str], waves: list[int], flt,
                           n_conditions: int) -> list[dict]:
    """Test-retest side pilot (scope update U6): the first plans asked a second time, everything held the same (same
    evaluation keys, hence prompts, evidence, digests, options and seeds), stored apart and outside the analysis set."""
    ms = []
    for w in waves:
        mids = [m["model_id"] for m in models if m["wave"] == w and m.get("available", True)]
        n_units = sum(1 for d in dbns for u in units.get(d, []) if u["applicability"] == "APPLICABLE" and flt(u))
        ms.append({"id": f"RT{len(dbns):03d}-W{w}", "kind": "retest", "label": f"Retest side pilot: {len(dbns)} plans - Wave {w}",
                   "sample": len(dbns), "wave": w, "models": mids, "plans_new": len(dbns), "plans_total": len(dbns),
                   "units": n_units, "conditions": n_conditions, "planned": n_units * len(mids) * n_conditions,
                   "note": f"plans 1-{len(dbns)} asked a second time with everything the same; outside the analysis set"})
    return ms


def insert_after_first_stage(ms: list[dict], extra: list[dict]) -> list[dict]:
    """Put `extra` after the first plan stage (its milestones on every wave and their holdout tests), before the next."""
    first = next((m["sample"] for m in ms if m["kind"] == "main"), None)
    i = next((k for k, m in enumerate(ms) if m["kind"] in ("main", "breadth") and m["sample"] != first), len(ms))
    return ms[:i] + extra + ms[i:]

# ============================================================================== light reading of the store
class StoreTail:
    """Reads only the new lines of an append-only store, keeping a small row per evaluation."""

    def __init__(self, store: Path):
        self.dir = Path(store) / "evaluation_results"
        self.offsets: dict[str, int] = {}
        self.rows: dict[str, dict] = {}
        self.lock = threading.Lock()

    def update(self) -> dict:
        with self.lock:
            for p in sorted(self.dir.glob("*.jsonl")) if self.dir.exists() else []:
                off = self.offsets.get(p.name, 0)
                with open(p, "rb") as f:
                    f.seek(off)
                    data = f.read()
                cut = data.rfind(b"\n") + 1          # only complete lines
                for line in data[:cut].splitlines():
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("kind", "evaluation") != "evaluation" or "element_id" not in r:
                        continue
                    fin = r.get("final") or {}
                    ev = fin.get("evidence") or {}
                    self.rows[r["eval_id"]] = {
                        "model_id": r["model_id"], "wave": r.get("model_wave"), "method": r["method"],
                        "sequence": r["sequence"], "element_id": r["element_id"], "priority_id": r.get("priority_id"),
                        "status": r["status"], "level": fin.get("level") if r["status"] in SCORED else None,
                        "score": fin.get("score") if r["status"] in SCORED else None,
                        "n_reassess": r.get("n_reassessments") or 0, "n_repairs": r.get("n_format_repairs") or 0,
                        "model_s": r.get("model_seconds_total") or 0, "wall_s": r.get("wall_seconds") or 0,
                        "quotes": ev.get("n_substantive_quotes") or 0, "verified": ev.get("n_verified") or 0}
                self.offsets[p.name] = off + cut
            return self.rows


class MultiTail:
    """Several StoreTails read as one (the breadth milestone counts reused rows from the 8-condition store)."""

    def __init__(self, *tails):
        self.tails = tails

    def update(self) -> dict:
        out = {}
        for t in self.tails:
            out.update(t.update())
        return out


def summarise(rows: list[dict]) -> dict:
    """Privacy-safe score summary for the status page."""
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    sc = df[df["status"].isin(SCORED)]
    out = {"evaluations": int(len(df)), "scored": int(len(sc)),
           "held_out": int((~df["status"].isin(SCORED)).sum()),
           "held_out_reasons": {STATUS_TEXT.get(k, k): int(v) for k, v in df.loc[~df["status"].isin(SCORED), "status"]
                                .value_counts().items()},
           "unresolved_low_confidence": int((df["status"] == "UNRESOLVED_LOW_CONFIDENCE").sum()),
           "mean_level": round(float(sc["level"].mean()), 2) if len(sc) else None,
           "level_distribution": {str(int(k)): int(v) for k, v in sc["level"].value_counts().sort_index().items()},
           "quotes_verified_share": round(float(df["verified"].sum() / df["quotes"].sum()), 3) if df["quotes"].sum() else None,
           "second_looks": int((df["n_reassess"] > 0).sum()), "format_repairs": int((df["n_repairs"] > 0).sum()),
           "mean_model_seconds": round(float(df["model_s"].mean()), 1)}
    if len(sc):
        out["by_model"] = {m: {"mean_level": round(float(g["level"].mean()), 2), "n": int(len(g))}
                           for m, g in sc.groupby("model_id")}
        out["by_condition"] = {f"{m}{s}": {"mean_level": round(float(g["level"].mean()), 2), "n": int(len(g))}
                               for (m, s), g in sc.groupby(["method", "sequence"])}
        out["by_element"] = {e: {"name": ELEMENT_TEXT.get(e, e), "mean_level": round(float(g["level"].mean()), 2),
                                 "n": int(len(g))} for e, g in sc.groupby("element_id")}
    return out


# ============================================================================== live status
class Status:
    """outputs/run003/status.json - read by site/build_status.py (Status tab). Written atomically, at most once a
    minute during a run; every write also rebuilds the status page in the background (failures never stop the run)."""

    def __init__(self, setup: dict, milestones: list[dict], est_rate: dict, path: Path = OUT / "status.json",
                 site_builder: Path | None = ROOT / "site" / "build_status.py", min_interval_s: int = 60):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        prev = {m["id"]: m for m in old.get("milestones", [])}
        self.setup, self.est_rate = setup, {int(k): v for k, v in est_rate.items()}
        self.ms = []
        for m in milestones:                       # keep measured history across notebook sessions
            p = prev.get(m["id"], {})
            keep = {k: v for k, v in p.items() if k not in m and k.startswith(("results_", "plans_finished", "published_"))}
            self.ms.append({**m, **keep, "done": p.get("done", 0), "status": p.get("status", "pending"),
                            "runtime_min": p.get("runtime_min", 0.0), "started_at": p.get("started_at"),
                            "finished_at": p.get("finished_at"), "rate_per_min": p.get("rate_per_min"),
                            "scores": p.get("scores", {}), "holdout": p.get("holdout"), "sessions": p.get("sessions", []),
                            "plans_done": p.get("plans_done"), "plans_planned": p.get("plans_planned")})
        self.sessions = old.get("sessions", [])
        self.site_builder, self.min_interval = site_builder, min_interval_s
        self._last, self._cur = 0.0, None
        self._runs: dict[str, dict] = {}     # milestones running now (several when milestones overlap)
        self._lock = threading.RLock()

    def m(self, mid):
        return next(x for x in self.ms if x["id"] == mid)

    def rate(self, wave):
        meas = [x["rate_per_min"] for x in self.ms if x["wave"] == wave and x.get("rate_per_min") and x["runtime_min"] >= 5]
        return meas[-1] if meas else self.est_rate.get(wave)

    def start(self, mid, task_ids, tail: StoreTail, already_done: int, plan_of: dict | None = None, study=None):
        """plan_of: eval_id -> plan key, for counting finished plans (a plan is finished when all its evaluations are).
        Several milestones can be running at once; `_cur` is the earliest of them (the head)."""
        x = self.m(mid)
        ids = set(task_ids)
        plans = defaultdict(set)
        for i in ids:
            if plan_of and i in plan_of:
                plans[plan_of[i]].add(i)
        with self._lock:
            self._runs[mid] = {"ids": ids, "tail": tail, "t0": time.time(), "done0": already_done, "plans": plans,
                               "study": study}
            self._set_cur()
        x["planned"] = len(ids)
        x["plans_planned"] = len(plans) or None
        x["done"] = already_done
        x["status"] = "complete" if already_done >= x["planned"] else "running"
        x["started_at"] = x["started_at"] or now_iso()
        x["sessions"].append({"started_at": now_iso(), "done_at_start": already_done})
        self.write(force=True)

    def _set_cur(self):
        order = [x["id"] for x in self.ms]
        self._cur = min(self._runs, key=order.index) if self._runs else None

    def running(self) -> list[str]:
        with self._lock:
            order = [x["id"] for x in self.ms]
            return sorted(self._runs, key=order.index)

    def _update(self, mid, r, study):
        x = self.m(mid)
        if study is None:
            return
        with study.lock:     # other worker threads add to study.completed
            comp = set(study.completed)
        x["done"] = len(r["ids"] & comp)
        if r["plans"]:
            fin = sorted(k for k, v in r["plans"].items() if v <= comp)
            x["plans_done"] = len(fin)
            x["plans_finished"] = fin if all(isinstance(k, int) for k in fin) else None   # plan numbers, never school codes
        el = (time.time() - r["t0"]) / 60
        x["runtime_min"] = round(sum(s.get("minutes", 0) for s in x["sessions"][:-1]) + el, 1)
        x["sessions"][-1]["minutes"] = round(el, 1)
        ran = x["done"] - r["done0"]
        if el >= 3 and ran > 0:
            x["rate_per_min"] = round(ran / el, 2)
        if r["tail"] is not None:
            rows = r["tail"].update()
            x["scores"] = summarise([rows[i] for i in r["ids"] if i in rows])

    def tick(self, study=None, force=False):
        if not self._runs or (not force and time.time() - self._last < self.min_interval):
            return
        with self._lock:
            self._last = time.time()
            for mid, r in list(self._runs.items()):
                self._update(mid, r, r["study"] or study)
            self.write()

    def finish(self, mid, study, res: dict, holdout: dict | None = None):
        with self._lock:
            r = self._runs.get(mid)
            if r is not None:
                self._update(mid, r, r["study"] or study)
            x = self.m(mid)
            x["status"] = "complete" if x["done"] >= x["planned"] else ("stopped (time budget)" if res.get("stopped_by_deadline")
                                                                         else "partial")
            x["finished_at"] = now_iso() if x["status"] == "complete" else None
            if holdout is not None:
                x["holdout"] = holdout
            self._runs.pop(mid, None)
            self._set_cur()
        self.write(force=True)

    def snapshot(self) -> dict:
        tot_p = sum(x["planned"] for x in self.ms)
        tot_d = sum(min(x["done"], x["planned"]) for x in self.ms)
        eta = 0.0
        unknown = []
        for x in self.ms:
            left = max(0, x["planned"] - x["done"])
            r = x.get("rate_per_min") if x["status"] == "running" and x.get("rate_per_min") else self.rate(x["wave"])
            x["remaining"] = left
            x["eta_min"] = round(left / r, 1) if (left and r) else (0.0 if not left else None)
            x["eta_basis"] = ("measured in this milestone" if x["status"] == "running" and x.get("rate_per_min")
                              else ("measured earlier for this wave" if any(y["wave"] == x["wave"] and y.get("rate_per_min")
                                                                          and y["runtime_min"] >= 5 for y in self.ms)
                                    else "benchmark estimate"))
            x["progress"] = round(min(x["done"], x["planned"]) / x["planned"], 4) if x["planned"] else 1.0
            if x["eta_min"] is None:
                unknown.append(x["id"])
            else:
                eta += x["eta_min"]
        return {"updated_at": now_iso(), "run": "Run 3 - focused sections", "setup": self.setup,
                "overall": {"planned": tot_p, "done": tot_d, "remaining": tot_p - tot_d,
                            "progress": round(tot_d / tot_p, 4) if tot_p else 1.0,
                            "runtime_min": round(sum(x["runtime_min"] for x in self.ms), 1),
                            "eta_min": round(eta, 1), "eta_unknown_for": unknown,
                            "eta_finish": time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + eta * 60)),
                            "current": self._cur, "running": self.running()},
                "milestones": self.ms}

    def write(self, force=False):
        with self._lock:          # several milestones' threads may write at once
            self._last = time.time()
            snap = self.snapshot()
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=1, default=str))
            os.replace(tmp, self.path)
        if self.site_builder and Path(self.site_builder).exists():
            try:
                subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), str(self.site_builder)], cwd=str(ROOT),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass


# ============================================================================== documented rows
def _quotes_text(fin_criteria: list) -> tuple[str, int, int, int]:
    parts, n, ver, near = [], 0, 0, 0
    for c in fin_criteria or []:
        for q in c.get("quotes") or []:
            n += 1
            m = q.get("match")
            ver += m in ("MATCHED", "MATCHED_WITH_ELLIPSIS")
            near += m == "NEAR_MATCH"
            parts.append(f"[{c.get('criterion_id')} | p.{q.get('cited_page')} | {m} | page {q.get('page_status')}] "
                         f"{(q.get('quote') or '')[:300]}")
    return "\n".join(parts), n, ver, near


def nuances(r: dict, prior_levels: dict | None = None) -> str:
    """Plain-language notes on anything unusual about one evaluation."""
    out = []
    fin, ini = r.get("final") or {}, r.get("initial") or {}
    st = r["status"]
    if st not in SCORED:
        out.append(STATUS_TEXT.get(st, st) + ".")
    if r.get("n_format_repairs"):
        out.append(f"Needed {r['n_format_repairs']} format-repair request(s) before a valid answer." if st in SCORED else
                   f"{r['n_format_repairs']} format-repair request(s) sent; the answer was still invalid.")
    if r.get("n_technical_retries"):
        out.append(f"{r['n_technical_retries']} technical retry(ies) (timeouts/empty replies; not second looks).")
    if r.get("n_reassessments"):
        hist = [(a.get("level"), a.get("confidence")) for a in (r.get("attempt_validations") or [])]
        trail = " -> ".join(f"L{l} (conf {c})" for l, c in hist)
        out.append(f"Second look triggered {r['n_reassessments']}x (threshold {r.get('threshold')}): {trail}.")
        if st == "UNRESOLVED_LOW_CONFIDENCE":
            out.append("Confidence never reached the threshold; the last valid answer is kept and reported as unresolved.")
        if ini.get("level") is not None and fin.get("level") is not None and ini["level"] != fin["level"]:
            out.append(f"Level changed after the second look ({ini['level']} -> {fin['level']}).")
        iv, fv = (ini.get("evidence") or {}).get("n_verified"), (fin.get("evidence") or {}).get("n_verified")
        if iv is not None and fv is not None and fv <= iv and (fin.get("confidence") or 0) > (ini.get("confidence") or 0):
            out.append("Confidence rose without any additional verified quotation.")
    ev = fin.get("evidence") or {}
    if ev.get("n_substantive_quotes"):
        unv = ev["n_substantive_quotes"] - (ev.get("n_verified") or 0)
        if unv:
            out.append(f"{unv} of {ev['n_substantive_quotes']} quotations not found word for word in the plan"
                       + (f" ({ev.get('n_near')} near-misses, often spacing/punctuation)" if ev.get("n_near") else "") + ".")
    elif st in SCORED:
        out.append("No quotation offered as evidence.")
    if ev.get("n_other_priority"):
        out.append(f"{ev['n_other_priority']} quotation(s) came from a different priority.")
    if r.get("evidence_truncated"):
        out.append("The evidence extract was shortened to fit the model's context window.")
    if fin.get("band_ok") is False:
        out.append("Score outside its level's band.")
    flags = [f for f in (fin.get("heuristic_flags") or []) + (r.get("heuristic_flags") or []) if f]
    if flags:
        out.append("Flags: " + "; ".join(sorted(set(map(str, flags)))) + ".")
    sts = Counter((fin.get("criterion_statuses") or {}).values())
    if sts.get("CONTRADICTORY_EVIDENCE"):
        out.append(f"Model flagged contradictory evidence on {sts['CONTRADICTORY_EVIDENCE']} criterion(a).")
    if sts.get("INSUFFICIENT_EVIDENCE"):
        out.append(f"Model flagged insufficient evidence on {sts['INSUFFICIENT_EVIDENCE']} criterion(a).")
    if prior_levels and fin.get("level") is not None:
        m1 = prior_levels.get("M1")
        if m1 is not None and r["method"] != "M1" and abs(m1 - fin["level"]) >= 2:
            out.append(f"Differs by {abs(m1 - fin['level'])} levels from the same model's M1 rating of this unit.")
    return " ".join(out) or "Nothing unusual."


def load_store(store: Path) -> list[dict]:
    recs = {}
    d = Path(store) / "evaluation_results"
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind", "evaluation") == "evaluation" and "element_id" in r:
                recs[r["eval_id"]] = r
    return list(recs.values())


def documented_rows(records: list[dict], *, plan_order: dict, models_meta: dict, holdout_meta: dict | None = None,
                    milestone_of=None, row_label: str | None = None) -> pd.DataFrame:
    """One row per evaluation, documented. holdout_meta: dbn -> {test_id, kind, description, expected}."""
    by_unit = defaultdict(dict)
    for r in records:
        if r["status"] in SCORED:
            by_unit[(r["dbn"], r["element_id"], r.get("priority_id"), r["model_id"], r["sequence"])][r["method"]] = \
                (r.get("final") or {}).get("level")
    rows = []
    for r in records:
        fin = r.get("final") or {}
        ini = r.get("initial") or {}
        scored = r["status"] in SCORED
        qtext, nq, nver, nnear = _quotes_text(r.get("final_criteria"))
        mm = models_meta.get(r["model_id"], {})
        hm = (holdout_meta or {}).get(r["dbn"])
        if hm:
            row_type = HOLDOUT_KIND_TEXT.get(hm["kind"], hm["kind"])
            what = (f"{row_type}. {hm['description']}. Expected: {hm['expected'] or 'reference rating'}." if hm["kind"] != "BASE"
                    else f"{row_type}; every holdout test of {r['element_id']} is compared with this rating.")
            plan_ref = f"fictional plan {r['dbn']}"
        else:
            row_type = row_label or "Main evaluation (real plan)"
            what = (f"{mm.get('display_name', r['model_id'])} (Wave {r.get('model_wave')}) rated "
                    f"{ELEMENT_TEXT.get(r['element_id'], r['element_name'])} for "
                    f"{PRIORITY_TEXT.get(r.get('priority_id'), r.get('priority_id'))} of plan #{plan_order.get(r['dbn'], '?')} "
                    f"using {METHOD_TEXT[r['method']].split(' - ')[1]}, {SEQ_TEXT[r['sequence']].split(' - ')[1]}.")
            plan_ref = f"plan #{plan_order.get(r['dbn'], '?')}"
        crit = "; ".join(f"{c.get('criterion_id')}: {c.get('status')}" + (f" (L{c.get('level')})" if c.get("level") else "")
                         + (f" - {c.get('note')}" if c.get("note") else "") for c in (r.get("final_criteria") or []))
        rows.append({
            "row_type": row_type, "what_this_row_is": what,
            "milestone": milestone_of(r) if milestone_of else None,
            "plan_ref": plan_ref, "dbn": r["dbn"], "selection_order": plan_order.get(r["dbn"]),
            "section_group": SECTION_GROUP.get(r["element_id"]), "element_id": r["element_id"],
            "element": ELEMENT_TEXT.get(r["element_id"], r.get("element_name")),
            "priority_id": r.get("priority_id"), "priority": PRIORITY_TEXT.get(r.get("priority_id"), r.get("priority_id")),
            "priority_label_in_plan": r.get("priority_source_label"),
            "holdout_test_id": (hm or {}).get("test_id"), "holdout_kind": (hm or {}).get("kind"),
            "holdout_expected": (hm or {}).get("expected"),
            "model_id": r["model_id"], "model": mm.get("display_name"), "wave": r.get("model_wave"),
            "model_size": mm.get("parameter_size"), "quantization": mm.get("quantization"), "model_digest": r.get("model_digest"),
            "method": r["method"], "method_description": METHOD_TEXT[r["method"]], "sequence": r["sequence"],
            "sequence_description": SEQ_TEXT[r["sequence"]], "rubric_source": r.get("rubric_source"),
            "confidence_threshold": r.get("threshold"),
            "status": r["status"], "status_meaning": STATUS_TEXT.get(r["status"], r["status"]),
            "held_out": not scored, "held_out_reason": None if scored else STATUS_TEXT.get(r["status"], r["status"]),
            "level": fin.get("level") if scored else None, "score_0_100": fin.get("score") if scored else None,
            "initial_level": ini.get("level"), "initial_score": ini.get("score"),
            "initial_confidence": ini.get("confidence"), "final_confidence": fin.get("confidence"),
            "rationale": fin.get("explanation"), "missing_evidence_noted": r.get("final_missing_evidence"),
            "criteria_judgements": crit,
            "quotes_offered": nq, "quotes_verified_verbatim": nver, "quotes_near_miss": nnear,
            "quotes_with_check": qtext,
            "nuances": nuances(r, by_unit.get((r["dbn"], r["element_id"], r.get("priority_id"), r["model_id"], r["sequence"]))),
            "second_looks": r.get("n_reassessments"), "format_repairs": r.get("n_format_repairs"),
            "technical_retries": r.get("n_technical_retries"), "substantive_attempts": r.get("n_attempts_substantive"),
            "model_seconds": r.get("model_seconds_total"), "wall_seconds": r.get("wall_seconds"),
            "prompt_tokens": r.get("prompt_tokens_total"), "output_tokens": r.get("output_tokens_total"),
            "finished_at": r.get("finished_at"),
            "evidence_packet_id": r.get("evidence_packet_id"), "evidence_chars": r.get("evidence_chars"),
            "evidence_pages": ", ".join(map(str, r.get("evidence_pages") or [])),
            "evidence_truncated": r.get("evidence_truncated"),
            "prompt_template_id": f"{r['element_id']}-{r['method']}{r['sequence']}", "prompt_version": r.get("prompt_version"),
            "messages_sha": r.get("messages_sha"), "rubric_block_sha": r.get("rubric_block_sha"),
            "experiment_version": r.get("experiment_version"), "methodology_hash": r.get("methodology_hash"),
            "inference_options_hash": r.get("inference_options_hash"), "eval_id": r["eval_id"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        po = {p: i for i, p in enumerate(PRIORITY_ORDER)}
        df = df.sort_values(["row_type", "selection_order", "element_id", "priority_id", "model_id", "method", "sequence"],
                            key=lambda s: s.map(po) if s.name == "priority_id" else s, na_position="last")
    return df.reset_index(drop=True)


COLUMN_DOC = {
    "row_type": "Main evaluation of a real plan (8 conditions), breadth evaluation (many plans, one condition), or a holdout row "
                "on the fictional plan (base, omitted, conflicting, control).",
    "reused_from_8_condition_run": "Breadth sheet only: True when the rating was made in the 8-condition run (same evaluation key) "
                                   "and is reused in the breadth set rather than run again.",
    "what_this_row_is": "One sentence: which model rated which section of which plan, under which method and order.",
    "milestone": "Which milestone produced the row (e.g. 25 plans - Wave 3).",
    "plan_ref": "Plan number in the random sample order (internal), or the fictional plan code.",
    "dbn": "School code (internal workbook only; never shown on the website).",
    "section_group": "Needs analysis, Key strategies or Action steps.",
    "element / element_id": "Rubric element rated (E02 root causes, E03 priority need, E04 needs overall, E07 strategies, E08 action steps).",
    "priority / priority_id": "Which plan priority (1-5, attendance, students with disabilities) the rating covers.",
    "holdout_*": "For holdout rows: the test, its kind and the direction expected before any model ran.",
    "model / wave / model_size / quantization / model_digest": "Exact local model (no substitution); digest pins the weights.",
    "method / method_description": "M1 original rubric; M2 detailed rubric; M3/M4 detailed rubric + confidence with a second look below 75/90.",
    "sequence / sequence_description": "A: score first then explanation; B: explanation first then score.",
    "confidence_threshold": "75 (M3) or 90 (M4); never shown to the model.",
    "status / status_meaning": "Scored, scored-but-unresolved confidence, or held out (no score) with the reason.",
    "held_out / held_out_reason": "True when the row has no score (invalid after one repair, abstained, or technical error). Never zero-filled.",
    "level / score_0_100": "Final rubric level 1-4 and its 0-100 score (study convention: L1 0-24, L2 25-49, L3 50-74, L4 75-100).",
    "initial_* / final_confidence": "First answer's level/score/confidence and the final confidence (M3/M4).",
    "rationale": "The model's own explanation for its rating.",
    "missing_evidence_noted": "Evidence the model said was missing, insufficient or contradictory.",
    "criteria_judgements": "Per-subcriterion status and level the model gave, with its note.",
    "quotes_*": "Quotations the model offered as evidence and whether each was found word for word on the cited page.",
    "nuances": "Plain-language notes on anything unusual: second looks, repairs, unverified quotes, truncation, flags, big M1 gaps.",
    "second_looks / format_repairs / technical_retries / substantive_attempts": "How many extra calls the rating needed.",
    "model_seconds / wall_seconds / prompt_tokens / output_tokens": "Runtime and size of all calls for this rating.",
    "evidence_packet_id / evidence_*": "The extract assessed: see the Extracts sheet for its full text, pages and truncation.",
    "prompt_template_id / prompt_version / messages_sha / rubric_block_sha": "Prompt used: see the Prompts sheet; hashes prove which exact text was sent.",
    "experiment_version / methodology_hash / inference_options_hash / eval_id": "Reproducibility keys: rerunning the notebook with the same protocol reproduces these.",
}


def prompt_templates(build_messages, orig: dict, det: dict, elements, methods, sequences) -> pd.DataFrame:
    """The exact prompt text per element x method x order, with the plan evidence replaced by a marker."""
    rows = []
    for e in elements:
        for m in methods:
            for s in sequences:
                msgs, ids, comp = build_messages(m, s, orig=orig, det=det, dbn="[[PLAN CODE]]", element_id=e, priority_id="P1",
                                                 source_label="[[PRIORITY LABEL FROM THE PLAN]]",
                                                 evidence_text="[[PLAN EVIDENCE EXTRACT - see the Extracts sheet for each row's packet]]")
                txt = "\n\n".join(f"=== {x['role'].upper()} ===\n{x['content']}" for x in msgs)
                rows.append({"prompt_template_id": f"{e}-{m}{s}", "element_id": e, "element": ELEMENT_TEXT.get(e, e),
                             "method": m, "method_description": METHOD_TEXT[m], "sequence": s, "sequence_description": SEQ_TEXT[s],
                             "criteria_ids": ", ".join(ids), "template_sha": sha256_text(txt)[:16], "chars": len(txt),
                             "prompt_text": txt[:32000],
                             "note": "Rendered for priority P1; other priorities change only the priority label and, for M2-M4, "
                                     "the priority-scoped subcriteria."})
    return pd.DataFrame(rows)


def write_workbook(path: Path, *, rows: pd.DataFrame, holdout_pairs: pd.DataFrame, prompts: pd.DataFrame,
                   extracts: pd.DataFrame, params: list[dict], milestones: list[dict], readme: list[str],
                   breadth: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def clip(df):
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: v[:32000] if isinstance(v, str) else v)
        return df

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"Run 3 - focused sections": readme}).to_excel(xw, sheet_name="README", index=False)
        pd.DataFrame([{"column(s)": k, "meaning": v} for k, v in COLUMN_DOC.items()]).to_excel(xw, sheet_name="Columns", index=False)
        pd.DataFrame(milestones).to_excel(xw, sheet_name="Milestones", index=False)
        if len(rows):
            rows = rows.assign(held_out=rows["held_out"].astype(bool))
        main = rows[rows["row_type"].str.startswith("Main")] if len(rows) else rows
        hold = rows[~rows["row_type"].str.startswith("Main")] if len(rows) else rows
        clip(main).to_excel(xw, sheet_name="Results", index=False)
        clip(main[main["held_out"]] if len(main) else main).to_excel(xw, sheet_name="Held_Out", index=False)
        clip(holdout_pairs).to_excel(xw, sheet_name="Holdout_Tests", index=False)
        clip(hold).to_excel(xw, sheet_name="Holdout_Rows", index=False)
        if breadth is not None and len(breadth):
            clip(breadth.assign(held_out=breadth["held_out"].astype(bool))).to_excel(xw, sheet_name="Breadth", index=False)
        clip(prompts).to_excel(xw, sheet_name="Prompts", index=False)
        clip(extracts).to_excel(xw, sheet_name="Extracts", index=False)
        pd.DataFrame(params).to_excel(xw, sheet_name="Parameters", index=False)
    return path
