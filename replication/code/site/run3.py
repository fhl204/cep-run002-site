"""Run 3 for the website: the scope as designed, the dated scope updates, progress, and preliminary results.

Used by build_status.py (the live status page) and build_site.py (section 7 of the main page). Standard library only,
so the status page stays fast. Nothing here writes outside site/, and nothing here ever raises to its caller.

Sources (read-only)
  config/run3_scope.json            the original design ("original", never edited) and dated updates U1, U2, ...
  outputs/run003/status.json        progress per milestone, written by the notebook about once a minute
  outputs/master/cep_master.sqlite  every rating, one row each; only these run labels are read:
                                      'run003 focus'   ratings inside the current scope
                                      'run003 breadth' the breadth stage (scope update U3)
                                    'run003 focus - outside current scope' (attendance and students-with-disabilities
                                    ratings kept from before update U1) is never read, so it cannot mix into the results.
  site/run3_results.json            the last good result set (aggregates only), kept in case the database is busy

Finished plans only. A plan counts as finished in a milestone when every model has rated every one of its units in
every way of asking, and the run itself counts it as finished (status.json: plans_finished, else plans_done). Rows of
plans that are still running are counted but never summarised, so nothing partial is shown as final.

Privacy: aggregates leave this module (counts, shares and means by model, section and way of asking), plus, for the
drill-down chart, single ratings of finished plans under a plan pseudonym: a keyed hash of the plan's sample position
with a secret kept in site/.plan_salt, which is never published (publish.py copies named files only). The pseudonym
stays the same across builds and milestones but reveals neither the position nor the school. School codes, plan
positions and plan text are never selected for output."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
SCOPE = ROOT / "config" / "run3_scope.json"
STATUS = ROOT / "outputs" / "run003" / "status.json"
DB = ROOT / "outputs" / "master" / "cep_master.sqlite"
CACHE = SITE / "run3_results.json"
PLAN_SALT = SITE / ".plan_salt"         # local secret for plan pseudonyms; never published, never printed
LABEL = {"main": "run003 focus", "breadth": "run003 breadth"}
COLS = ("milestone", "selection_order", "element_id", "element", "priority_id", "model_id", "method", "sequence",
        "held_out", "held_out_reason", "level", "quotes_offered", "quotes_verified_verbatim", "wave")
# condition pairs compared on the same model and unit (as in the run's contrasts table)
PAIRS = [("M1_vs_M2", "Rubric wording: original (M1) vs detailed (M2)", [("M1A", "M2A"), ("M1B", "M2B")]),
         ("A_vs_B", "Answer order: score first (A) vs explanation first (B)", [(f"M{i}A", f"M{i}B") for i in (1, 2, 3, 4)]),
         ("M2_vs_M3", "Second look below 75 (M3) vs none (M2)", [("M2A", "M3A"), ("M2B", "M3B")]),
         ("M2_vs_M4", "Second look below 90 (M4) vs none (M2)", [("M2A", "M4A"), ("M2B", "M4B")]),
         ("M3_vs_M4", "Cut-off 75 (M3) vs 90 (M4)", [("M3A", "M4A"), ("M3B", "M4B")])]


# --------------------------------------------------------------------------- reading
def read_json(p: Path, retry: bool = True):
    """(data, error). A file being replaced mid-read gets one more try."""
    for attempt in (0, 1):
        try:
            return json.loads(Path(p).read_text()), None
        except FileNotFoundError:
            return None, "missing"
        except (OSError, ValueError) as ex:
            if attempt == 0 and retry:
                time.sleep(0.4)
                continue
            return None, f"unreadable ({type(ex).__name__})"
    return None, "unreadable"


def write_atomic(path: Path, text: str):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def fdate(s) -> str:
    """'2026-12-15' -> '15 Dec 2026'."""
    try:
        return datetime.strptime(str(s)[:10], "%Y-%m-%d").strftime("%-d %b %Y")
    except (TypeError, ValueError):
        return str(s or "")


def scope(S: dict | None = None) -> dict:
    """{'original': {...}, 'updates': [...]}: config/run3_scope.json first, else what status.json carries."""
    sc, _ = read_json(SCOPE)
    sc = sc if isinstance(sc, dict) else {}
    st = (S or {}).get("setup") or {}
    orig = sc.get("original") or (st.get("original_scope") if isinstance(st.get("original_scope"), dict) else {}) or {}
    ups = sc.get("updates") or [u for u in (st.get("scope_updates") or []) if isinstance(u, dict)]
    return {"original": orig, "updates": [u for u in ups if isinstance(u, dict) and u.get("id")]}


def status():
    S, err = read_json(STATUS)
    return (S if isinstance(S, dict) else None), (err or (None if isinstance(S, dict) else "not a JSON object"))


# --------------------------------------------------------------------------- statistics (small, exact)
def kalpha_ordinal(units) -> float | None:
    """Krippendorff's alpha, ordinal metric. units: iterable of lists of integer levels (one list per unit)."""
    o = defaultdict(float)
    for vals in units:
        m = len(vals)
        if m < 2:
            continue
        cnt = Counter(vals)
        for c, nc in cnt.items():
            for k, nk in cnt.items():
                pairs = nc * (nk - (1 if c == k else 0))
                if pairs:
                    o[(c, k)] += pairs / (m - 1)
    if not o:
        return None
    cats = sorted({c for c, _ in o} | {k for _, k in o})
    n_c = {c: sum(v for (a, _), v in o.items() if a == c) for c in cats}
    n = sum(n_c.values())
    if n <= 1:
        return None

    def d2(c, k):
        lo, hi = min(c, k), max(c, k)
        s = sum(n_c[g] for g in cats if lo <= g <= hi) - (n_c[c] + n_c[k]) / 2
        return s * s
    do = sum(v * d2(c, k) for (c, k), v in o.items())
    de = sum(n_c[c] * n_c[k] * d2(c, k) for c in cats for k in cats) / (n - 1)
    return None if de == 0 else 1 - do / de


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


# --------------------------------------------------------------------------- finished plans
def milestone_of(ms: list[dict]):
    """Row -> milestone id. Main rows by their milestone label (else wave and plan range); breadth rows by wave."""
    by_label = {m.get("label"): m.get("id") for m in ms}
    main = [m for m in ms if m.get("kind") == "main"]
    breadth = {m.get("wave"): m.get("id") for m in ms if m.get("kind") == "breadth"}

    def f(kind, r):
        if kind == "breadth":
            return breadth.get(r["wave"])
        if r["milestone"] in by_label:
            return by_label[r["milestone"]]
        p = r["selection_order"]
        for m in main:
            hi = m.get("plans_total") or m.get("sample") or 0
            lo = hi - (m.get("plans_new") or hi) + 1
            if m.get("wave") == r["wave"] and p is not None and lo <= p <= hi:
                return m.get("id")
        return None
    return f


def finished_plans(m: dict, rows: list[dict], n_full: int | None) -> tuple[list, str]:
    """Plan positions that are finished in this milestone, and how that was decided."""
    want_models = set(m.get("models") or [])
    want_c = int(m.get("conditions") or 0)
    plans = defaultdict(list)
    for r in rows:
        if r["selection_order"] is not None:
            plans[r["selection_order"]].append(r)
    full_grid = bool(n_full) and (m.get("units") or 0) == (m.get("plans_planned") or m.get("plans_new") or 0) * n_full
    grid = []
    for p, rs in plans.items():
        units = {(r["element_id"], r["priority_id"]) for r in rs}
        models = {r["model_id"] for r in rs}
        conds = {f"{r['method']}{r['sequence']}" for r in rs}
        keys = {(r["element_id"], r["priority_id"], r["model_id"], r["method"], r["sequence"]) for r in rs}
        if (want_models and models != want_models) or (want_c and len(conds) != want_c):
            continue
        if full_grid and len(units) != n_full:       # every plan of this milestone has the full set of units
            continue
        if len(keys) == len(units) * len(models) * len(conds):
            grid.append(p)
    grid.sort()
    if m.get("status") == "complete":
        return grid, "milestone complete"
    pf = m.get("plans_finished")
    if isinstance(pf, list):
        return sorted(set(grid) & set(pf)), "the run's list of finished plans"
    k = m.get("plans_done")
    if isinstance(k, int):
        return grid[:k], "the run's count of finished plans"
    return [], "the run does not report finished plans yet"


def _quant(v: list, p: float) -> float:
    h = (len(v) - 1) * p
    lo = int(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (h - lo)


def box(vals: list) -> dict | None:
    """Box-plot numbers: quartiles (linear interpolation), Tukey whiskers at 1.5 x the box length, values beyond them."""
    if not vals:
        return None
    v = sorted(vals)
    q1, md, q3 = _quant(v, .25), _quant(v, .5), _quant(v, .75)
    f = 1.5 * (q3 - q1)
    ins = [x for x in v if q1 - f - 1e-9 <= x <= q3 + f + 1e-9]
    return {"n": len(v), "q1": _r(q1, 3), "med": _r(md, 3), "q3": _r(q3, 3), "lo": _r(ins[0], 3), "hi": _r(ins[-1], 3),
            "min": _r(v[0], 3), "max": _r(v[-1], 3), "mean": _r(sum(v) / len(v), 3),
            "out": sorted({_r(x, 3) for x in v if x < ins[0] - 1e-9 or x > ins[-1] + 1e-9})}


def unit_boxes(scored: list, key, unit) -> dict:
    """Per group: one value per unit (the mean of that unit's ratings in the group), summarised as a box."""
    g = defaultdict(lambda: defaultdict(list))
    for r in scored:
        g[key(r)][unit(r)].append(int(r["level"]))
    return {k: box([sum(x) / len(x) for x in u.values()]) for k, u in sorted(g.items())}


def _contrasts(per: dict) -> list:
    """per: {(plan, section, priority, model): {condition: level}} -> how often and how far the way of asking moved the level."""
    con = []
    for cid, desc, pairs in PAIRS:
        d = [v[b] - v[a] for v in per.values() for a, b in pairs if a in v and b in v]
        if d:
            con.append({"contrast": cid, "description": desc, "pairs": len(d),
                        "changed": _r(sum(1 for x in d if x) / len(d)), "mean_diff": _r(sum(d) / len(d))})
    return con


def summarise(rows: list[dict], kind: str) -> dict:
    """Aggregates over the rows of finished plans. No plan identities in the output."""
    scored = [r for r in rows if not r["held_out"] and r["level"] is not None]
    held = [r for r in rows if r["held_out"]]
    reasons = Counter(str(r["held_out_reason"] or "no reason recorded").replace("held out: ", "") for r in held)
    qo = sum(int(r["quotes_offered"] or 0) for r in rows)
    qv = sum(int(r["quotes_verified_verbatim"] or 0) for r in rows)

    def grp(key, name=None):
        g = defaultdict(list)
        nm = {}
        for r in scored:
            g[key(r)].append(int(r["level"]))
            if name:
                nm[key(r)] = name(r)
        return {k: {"mean_level": round(sum(v) / len(v), 3), "n": len(v), **({"name": nm.get(k)} if name else {})}
                for k, v in sorted(g.items())}
    out = {"ratings": len(rows), "scored": len(scored), "held_out": len(held), "held_out_reasons": dict(reasons.most_common()),
           "mean_level": round(_mean([int(r["level"]) for r in scored]), 3) if scored else None,
           "level_distribution": {str(l): sum(1 for r in scored if int(r["level"]) == l) for l in (1, 2, 3, 4)},
           "quotes_offered": qo, "quotes_verified": qv, "quotes_verified_share": round(qv / qo, 4) if qo else None,
           "by_model": grp(lambda r: r["model_id"]),
           "by_element": grp(lambda r: r["element_id"], lambda r: r["element"]),
           "by_condition": grp(lambda r: f"{r['method']}{r['sequence']}")}
    # agreement among models: one unit = one plan section for one priority, asked one way
    lv = defaultdict(dict)
    for r in scored:
        lv[(r["selection_order"], r["element_id"], r["priority_id"], f"{r['method']}{r['sequence']}")][r["model_id"]] = int(r["level"])
    n_models = len({r["model_id"] for r in rows})
    agree = {}
    for c in sorted({k[3] for k in lv}):
        us = [list(v.values()) for k, v in lv.items() if k[3] == c]
        full = [u for u in us if len(u) == n_models]
        agree[c] = {"alpha": _r(kalpha_ordinal(us)), "units": len(us), "units_all_models": len(full),
                    "all_same": _r(sum(1 for u in full if len(set(u)) == 1) / len(full)) if full else None}
    us = [list(v.values()) for v in lv.values()]
    full = [u for u in us if len(u) == n_models]
    out["agreement"] = {"n_models": n_models, "alpha": _r(kalpha_ordinal(us)), "units": len(us),
                        "units_all_models": len(full),
                        "all_same": _r(sum(1 for u in full if len(set(u)) == 1) / len(full)) if full else None,
                        "by_condition": agree}
    unit = lambda r: (r["selection_order"], r["element_id"], r["priority_id"])  # noqa: E731
    cond = lambda r: f"{r['method']}{r['sequence']}"                            # noqa: E731
    out["boxes"] = {"by_model": unit_boxes(scored, lambda r: r["model_id"], unit),
                    "by_element": unit_boxes(scored, lambda r: r["element_id"], lambda r: (r["selection_order"], r["priority_id"])),
                    "by_condition": unit_boxes(scored, cond, unit)}
    per = defaultdict(dict)
    for r in scored:
        per[(r["selection_order"], r["element_id"], r["priority_id"], r["model_id"])][cond(r)] = int(r["level"])
    if kind == "main":                       # how often the way of asking changes the level (same model, same unit)
        out["contrasts"] = _contrasts(per)
    # each model on its own: its levels, its ways of asking, and how often it gave the same level as each other model
    models = sorted({r["model_id"] for r in rows})
    det = {}
    for m in models:
        ms = [r for r in scored if r["model_id"] == m]
        lv_m = [int(r["level"]) for r in ms]
        bc = defaultdict(list)
        for r in ms:
            bc[cond(r)].append(int(r["level"]))
        withs = {}
        for o in models:
            both = [(v[m], v[o]) for v in lv.values() if o != m and m in v and o in v]
            if both:
                withs[o] = {"units": len(both), "same": _r(sum(1 for a, b in both if a == b) / len(both)),
                            "diff": _r(sum(a - b for a, b in both) / len(both)), "alpha": _r(kalpha_ordinal([list(x) for x in both]))}
        d = {"n": len(ms), "held_out": sum(1 for r in held if r["model_id"] == m),
             "mean_level": round(_mean(lv_m), 3) if lv_m else None,
             "level_distribution": {str(l): lv_m.count(l) for l in (1, 2, 3, 4)},
             "by_condition": {c: {"mean_level": round(sum(v) / len(v), 3), "n": len(v)} for c, v in sorted(bc.items())},
             "agreement_with": withs,
             "same_as_others": _r(_mean([w["same"] for w in withs.values()])) if withs else None}
        if kind == "main":
            d["contrasts"] = _contrasts({k: v for k, v in per.items() if k[3] == m})
        det[m] = d
    out["models"] = det
    if kind != "main":                       # breadth: is the gap between models as large as the gap between plans?
        pm = defaultdict(lambda: defaultdict(list))
        for r in scored:
            pm[r["selection_order"]][r["model_id"]].append(int(r["level"]))
        plan_avg, spread = [], []
        for _, mm in pm.items():
            means = [sum(v) / len(v) for v in mm.values()]
            plan_avg.append(sum(means) / len(means))
            if len(means) >= 2:
                spread.append(max(means) - min(means))
        out["plans"] = {"plan_mean_min": _r(min(plan_avg)) if plan_avg else None,
                        "plan_mean_max": _r(max(plan_avg)) if plan_avg else None,
                        "model_spread_mean": _r(_mean(spread)) if spread else None}
    return out


def _r(x, d=4):
    return None if x is None else round(float(x), d)


# --------------------------------------------------------------------------- the result set
def _plan_key() -> bytes:
    try:
        k = PLAN_SALT.read_bytes().strip()
        if len(k) >= 16:
            return k
    except OSError:
        pass
    k = os.urandom(16).hex().encode()
    try:
        write_atomic(PLAN_SALT, k.decode())
    except OSError:
        pass
    return k


def plan_aliases(orders, key: bytes) -> dict:
    """Stable pseudonyms ("Plan 3f9a0") for sample positions; lengthened if two would collide."""
    orders = sorted(set(orders))
    for n_hex in (5, 6, 8, 12):
        al = {o: "Plan " + hmac.new(key, str(o).encode(), hashlib.sha256).hexdigest()[:n_hex] for o in orders}
        if len(set(al.values())) == len(al):
            return al
    return {o: f"Plan {i + 1}" for i, o in enumerate(orders)}


COND_ORDER = [f"M{i}{s}" for i in (1, 2, 3, 4) for s in "AB"]


def cube(rows: list[dict], key: bytes, models: list | None = None) -> dict | None:
    """Every rating of the finished plans, compactly, for the drill-down chart: dimension lists and one row per rating
    [section, model, way of asking, priority, plan, level (0 = held out, no score), quotes offered, quotes verified]."""
    if not rows:
        return None
    el = sorted({(r["element_id"], r["element"] or r["element_id"]) for r in rows})
    seen = {r["model_id"] for r in rows}
    mo = [x for x in (models or []) if x in seen] + sorted(seen - set(models or []))
    co = [c for c in COND_ORDER if any(f"{r['method']}{r['sequence']}" == c for r in rows)]
    pr = sorted({r["priority_id"] for r in rows}, key=lambda x: (len(str(x)), str(x)))
    al = plan_aliases([r["selection_order"] for r in rows], key)
    pl = sorted(set(al.values()))
    ix = {"el": {e[0]: i for i, e in enumerate(el)}, "mo": {x: i for i, x in enumerate(mo)},
          "co": {x: i for i, x in enumerate(co)}, "pr": {x: i for i, x in enumerate(pr)}, "pl": {x: i for i, x in enumerate(pl)}}
    out = []
    for r in rows:
        c = f"{r['method']}{r['sequence']}"
        if c not in ix["co"]:
            continue
        lv = 0 if (r["held_out"] or r["level"] is None) else int(r["level"])
        out.append([ix["el"][r["element_id"]], ix["mo"][r["model_id"]], ix["co"][c], ix["pr"][r["priority_id"]],
                    ix["pl"][al[r["selection_order"]]], lv, int(r["quotes_offered"] or 0), int(r["quotes_verified_verbatim"] or 0)])
    out.sort()
    return {"el": [list(e) for e in el], "mo": mo, "co": co, "pr": [str(x) for x in pr], "pl": pl, "r": out}


def compute(S: dict, db: Path | None = None) -> dict:
    """Finished-plan results for every main and breadth milestone, from the master database. Raises on DB trouble."""
    st = S.get("setup") or {}
    secs = {s.get("element_id") for s in st.get("sections") or [] if isinstance(s, dict)}
    pris = set(st.get("priorities") or [])
    n_full = (len(secs) * len(pris)) or None
    ms = [m for m in S.get("milestones") or [] if isinstance(m, dict) and m.get("kind") in ("main", "breadth")]
    db = Path(db or DB)
    if not db.exists():
        raise FileNotFoundError("results database not found")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1)
    try:
        con.row_factory = sqlite3.Row
        have = {r[1] for r in con.execute("PRAGMA table_info(evaluations)")}
        cols = ", ".join(c if c in have else f"NULL AS {c}" for c in COLS)
        got = {}
        for kind, lab in LABEL.items():
            got[kind] = [dict(r) for r in con.execute(f"SELECT {cols} FROM evaluations WHERE run_label = ?", (lab,))]
        upd = {}
        try:
            upd = {r[0]: r[1] for r in con.execute("SELECT run_label, updated_at FROM runs WHERE run_label IN (?, ?)",
                                                   tuple(LABEL.values()))}
        except sqlite3.Error:
            pass
    finally:
        con.close()
    which = milestone_of(ms)
    rows_by = defaultdict(list)
    outside = 0
    for kind, rows in got.items():
        for r in rows:
            if (secs and r["element_id"] not in secs) or (pris and r["priority_id"] not in pris):
                outside += 1                  # a guard only: these labels should hold in-scope rows alone
                continue
            mid = which(kind, r)
            if mid:
                rows_by[mid].append(r)
    res, fin_of = {}, {}
    key = _plan_key()
    for m in ms:
        rows = rows_by.get(m["id"], [])
        fin, how = finished_plans(m, rows, n_full)
        fs = set(fin)
        fin_of[m["id"]] = fs
        use = [r for r in rows if r["selection_order"] in fs]
        res[m["id"]] = {"id": m["id"], "kind": m.get("kind"), "label": m.get("label"), "wave": m.get("wave"),
                        "plans_finished": len(fin), "plans_planned": m.get("plans_planned") or m.get("plans_new"),
                        "plans_reported_by_run": m.get("plans_done"), "decided_by": how,
                        "rows_in_db": len(rows), "rows_unfinished": len(rows) - len(use),
                        "results": summarise(use, m["kind"]) if use else None,
                        "cube": cube(use, key, m.get("models")) if use else None}
    # all waves together: every model on the plans that are finished in every wave of the same plan range
    combined, pooled = {}, {}
    groups = defaultdict(list)
    for m in ms:
        if fin_of.get(m["id"]) and plan_range(m):
            groups[(m["kind"], plan_range(m))].append(m)
    for (kind, (lo, hi)), gm in groups.items():
        if len(gm) < 2:
            continue
        common = set.intersection(*(fin_of[m["id"]] for m in gm))
        if not common:
            continue
        waves = tuple(sorted({m.get("wave") for m in gm}, reverse=True))
        models = frozenset(x for m in gm for x in m.get("models") or [])
        pooled[(kind, lo, hi)] = (gm, common, waves, models)
    # plan ranges finished on the same waves are pooled again (plans 1-10 + 11-25 = plans 1-25)
    for kind in ("main", "breadth"):
        keys = sorted(k for k in pooled if k[0] == kind)
        sets = defaultdict(list)
        for k in keys:
            sets[(pooled[k][2], pooled[k][3])].append(k)
        for (waves, models), ks in sets.items():
            if len(ks) >= 2:
                gm = [m for k in ks for m in pooled[k][0]]
                common = set().union(*(pooled[k][1] for k in ks))
                pooled[(kind, min(k[1] for k in ks), max(k[2] for k in ks))] = (gm, common, waves, models)
    for (kind, lo, hi), (gm, common, waves, models) in sorted(pooled.items(), key=lambda kv: (kv[0][0], -(kv[0][2] - kv[0][1]), kv[0][1])):
        use = [r for m in gm for r in rows_by.get(m["id"], []) if r["selection_order"] in common]
        combined[f"{kind}-{lo}-{hi}"] = {
            "id": f"ALL-{kind}-{lo}-{hi}", "kind": kind, "waves": list(waves), "range": [lo, hi],
            "label": (f"{'Breadth: p' if kind == 'breadth' else 'P'}lans {lo}–{hi} - all waves so far "
                      f"(Waves {', '.join(str(w) for w in waves)}: {len(models)} models)"),
            "plans_finished": len(common), "plans_planned": hi - lo + 1,
            "rows_unfinished": None, "decided_by": "plans finished in every one of these waves",
            "results": summarise(use, kind),
            "cube": cube(use, key, [x for m in gm for x in m.get("models") or []])}
    return {"built_at": datetime.now().astimezone().isoformat(timespec="seconds"), "source": "database",
            "db_updated": upd, "status_updated": S.get("updated_at"), "rows_outside_scope_ignored": outside,
            "milestones": res, "combined": combined}


def results(S: dict | None, db: Path | None = None, cache: Path | None | bool = True) -> dict:
    """compute(), falling back to the last good result set if the database is missing, busy or changing shape.
    Never raises. 'source' says where the numbers came from: database, cache or none."""
    cache = CACHE if cache is True else (cache or None)
    if not S:
        return {"source": "none", "reason": "no status file", "milestones": {}}
    try:
        R = compute(S, db)
        if cache:
            try:
                write_atomic(cache, json.dumps(R, indent=1))
            except OSError:
                pass
        return R
    except Exception as ex:  # noqa: BLE001  never fail a page build
        why = f"{type(ex).__name__}: {ex}"
        old, _ = read_json(cache, retry=False) if cache else (None, None)
        if isinstance(old, dict) and old.get("milestones"):
            return {**old, "source": "cache", "reason": why}
        return {"source": "none", "reason": why, "milestones": {}}


def plans_progress(S: dict) -> tuple[int | None, int | None]:
    """(finished, planned) plans over main and breadth milestones, as the run reports them."""
    ms = [m for m in (S or {}).get("milestones") or [] if isinstance(m, dict) and m.get("kind") in ("main", "breadth")]
    if not ms or not any(isinstance(m.get("plans_planned"), int) for m in ms):
        return None, None
    done = sum((m.get("plans_done") or (m.get("plans_planned") if m.get("status") == "complete" else 0) or 0) for m in ms)
    return done, sum(m.get("plans_planned") or 0 for m in ms)


def plan_range(m: dict) -> tuple[int, int] | None:
    """(first, last) plan of a main or breadth milestone, from plans_total and plans_new."""
    if m.get("kind") not in ("main", "breadth"):
        return None
    hi = m.get("plans_total") or m.get("sample")
    if not isinstance(hi, int) or hi <= 0:
        return None
    new = m.get("plans_new") if isinstance(m.get("plans_new"), int) and m.get("plans_new") else hi
    return hi - new + 1, hi


def _finished_set(m: dict):
    pf = m.get("plans_finished")
    if isinstance(pf, list):
        return {p for p in pf if isinstance(p, int)}
    if m.get("status") == "complete":
        r = plan_range(m)
        return set(range(r[0], r[1] + 1)) if r else None
    return None


def stages(S: dict | None) -> list[dict]:
    """Run 3 in stages, in run order: each plan range on all its waves (with the holdout tests that follow it), then
    the breadth stage. For each: plans finished on every wave, per-wave counts, ratings left, and the stage's own work
    time left (its steps' time-left figures from the status file). No finish dates: since 16 Dec a model that finishes a
    step starts the next, so steps and stages overlap and adding their times would overstate when each one ends."""
    ms = [m for m in (S or {}).get("milestones") or [] if isinstance(m, dict)]
    out, by_key, last_main = [], {}, None
    for m in ms:
        r = plan_range(m)
        if m.get("kind") in ("holdout", "retest"):     # holdout tests and the retest side pilot follow their plan stage
            key = last_main or m.get("kind")
        elif r:
            key = f"{m.get('kind')}-{r[0]}-{r[1]}"
            if m.get("kind") == "main":
                last_main = key
        else:
            key = f"other-{m.get('id')}"
        if key not in by_key:
            by_key[key] = {"key": key, "kind": m.get("kind"), "range": r, "milestones": [], "holdouts": [], "retests": []}
            out.append(by_key[key])
        st = by_key[key]
        (st["holdouts"] if m.get("kind") == "holdout" and key != "holdout" else
         st["retests"] if m.get("kind") == "retest" and key != "retest" else st["milestones"]).append(m)
    run_now = set(running_ids(S))
    for st in out:
        if not st["range"]:
            continue
        lo, hi = st["range"]
        st["title"] = (f"Breadth: plans {lo}–{hi}" if st["kind"] == "breadth" else f"Plans {lo}–{hi}")
        st["n_plans"] = hi - lo + 1
        main = st["milestones"]
        st["waves"] = [(m.get("wave"), plans_done_of(m), m.get("plans_planned") or st["n_plans"]) for m in main]
        st["n_models"] = len({x for m in main for x in m.get("models") or []})
        sets = [_finished_set(m) for m in main]
        if main and all(s is not None for s in sets):
            st["finished_all"] = len(set.intersection(*sets))
        elif main and all(isinstance(w[1], int) for w in st["waves"]):
            st["finished_all"] = min(w[1] for w in st["waves"])     # plan by plan: finished plans are the first ones
        else:
            st["finished_all"] = None
        allm = main + st["holdouts"] + st.get("retests", [])
        left = [m for m in allm if (m.get("remaining") or 0) > 0]
        st["complete"] = all(m.get("status") == "complete" for m in allm)
        st["running"] = any(m.get("id") in run_now for m in allm)
        st["ratings_left"] = sum(int(m.get("remaining") or 0) for m in allm)
        # the stage's own work, each step at its own speed; not a finish time (steps and stages overlap)
        st["work_min"] = (sum(float(m["eta_min"]) for m in left) if left and all(m.get("eta_min") is not None for m in left) else None)
        st["benchmark_waves"] = sorted({m.get("wave") for m in left if m.get("eta_basis") == "benchmark estimate"
                                        and m.get("wave") is not None}, reverse=True)
    return [st for st in out if st.get("range")]


def plans_done_of(m: dict):
    s = _finished_set(m)
    if isinstance(m.get("plans_finished"), list):
        return len(s)
    if isinstance(m.get("plans_done"), int):
        return m["plans_done"]
    return len(s) if s is not None else None


def running_ids(S: dict | None) -> list[str]:
    """Milestones running now, in run order: overall.running, else overall.current, else those marked running."""
    o = (S or {}).get("overall") or {}
    ids = [m.get("id") for m in (S or {}).get("milestones") or [] if isinstance(m, dict)]
    run = o.get("running")
    if isinstance(run, list) and run:
        return [x for x in ids if x in run]
    if o.get("current") in ids:
        return [o["current"]]
    return [m.get("id") for m in (S or {}).get("milestones") or [] if isinstance(m, dict) and m.get("status") == "running"]


def work_left(minutes) -> str:
    """'about 7 h' / 'about 1 day 4 h' of model time."""
    if minutes is None:
        return NA
    h = round(float(minutes) / 60)
    if h < 1:
        return "under an hour"
    d, h = divmod(h, 24)
    return "about " + (f"{d} day{'s' if d != 1 else ''} " if d else "") + (f"{h} h" if h or not d else "").strip()


def stage_work(st: dict) -> str:
    """'running now; about 7 h of work left at today's speeds (Waves 2, 1 still at benchmark speed)'."""
    if st["complete"]:
        return "complete"
    bench = (f" (Wave{'s' if len(st['benchmark_waves']) > 1 else ''} {', '.join(str(w) for w in st['benchmark_waves'])} "
             "still at benchmark speed)" if st["benchmark_waves"] else "")
    return (("running now; " if st.get("running") else "") + (f"{work_left(st['work_min'])} of work left at today’s speeds{bench}"
                                                              if st.get("work_min") is not None else "no estimate of the work left yet"))


OVERLAP = ("Models that finish a step early start the next one instead of waiting for the slowest model, "
           "so several steps can run at once and stages overlap.")


def stage_lines(S: dict | None) -> list[str]:
    """Plain HTML lines, one per stage: plans finished on every model, and the work left."""
    return [f"<b>{e(st['title'])}</b>: {fn(st['finished_all'])} of {fn(st['n_plans'])} plans finished on all "
            f"{fn(st['n_models'])} models; {stage_work(st)}." for st in stages(S)]


# --------------------------------------------------------------------------- shared wording and HTML
PRIORITY = {"P1": "Priority 1", "P2": "Priority 2", "P3": "Priority 3", "P4": "Priority 4", "P5": "Priority 5",
            "ATT": "Attendance", "SWD": "Students with disabilities"}
KIND = {"OMITTED": "Evidence left out", "CONFLICTING": "Contradicting evidence added", "CONTROL": "Formatting changed only"}
RESULT = [("pass", "Pass"), ("partial", "Partial"), ("fail", "Fail"), ("not_evaluable", "Not evaluable")]
NA = '<span class="na">not yet available</span>'


def e(x) -> str:
    import html
    return html.escape("" if x is None else str(x))


def fn(x) -> str:
    return NA if x is None else f"{int(round(float(x))):,}"


def fp(x, d=0) -> str:
    return NA if x is None else f"{100 * float(x):.{d}f}%"


def ff(x, d=2) -> str:
    return NA if x is None else f"{float(x):.{d}f}"


def fa(x) -> str:
    """An agreement coefficient, with a minus sign a reader can see."""
    if x is None:
        return NA
    v = round(float(x), 2) + 0.0
    return f"−{abs(v):.2f}" if v < 0 else f"{abs(v):.2f}"


def lab(x) -> str:
    return e(str(x or "").replace(" - ", " · "))


def local_time(iso) -> str:
    try:
        t = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return t.astimezone().strftime("%a %d %b, %H:%M")
    except (TypeError, ValueError):
        return NA


def update_box(updates: list[dict], ids: list[str] | None = None, lead: str = "", tail: str = "", why: bool = True) -> str:
    """Dated 'Update' callouts, one box per date. lead and tail are HTML."""
    ups = [u for u in updates if not ids or u.get("id") in ids]
    if not ups:
        return ""
    by_date = defaultdict(list)
    for u in ups:
        by_date[str(u.get("date") or "")].append(u)
    out = []
    for d in sorted(by_date):
        items = "".join(f'<li><b>{e(u.get("id"))} · {e(str(u.get("title") or "").rstrip("."))}.</b> {e(u.get("change"))}'
                        + (f' <span class="why">Why: {e(u.get("why"))}</span>' if why and u.get("why") else "") + "</li>"
                        for u in by_date[d])
        out.append(f'<div class="note upd"><p class="uh"><span class="ub">Update · {e(fdate(d))}</span> '
                   f'{lead or "The Run 3 scope changed as listed here; the design itself is kept as it was set."}</p>'
                   f'<ul class="clean">{items}</ul>{tail}</div>')
    return "".join(out)


def original_rows(o: dict) -> list[list[str]]:
    """The design as first set, as (what, value) rows."""
    if not o:
        return []
    names = o.get("section_names") or {}
    secs = o.get("sections") or []
    pri = o.get("priorities") or []
    sch = o.get("schedule") or []
    rows = [["Plan sections rated", f"{len(secs)}: " + ", ".join(e(names.get(s, s)) for s in secs) if secs else NA],
            ["Priorities", (f"{len(pri)}, in this order: " + ", ".join(e(PRIORITY.get(p, p)) for p in pri)) if pri else NA],
            ["Units per plan", (f"{fn(o.get('units_per_plan'))}" + (f" ({len(secs)} sections × {len(pri)} priorities)"
                                                                     if secs and pri and len(secs) * len(pri) == o.get("units_per_plan") else ""))
             if o.get("units_per_plan") else NA],
            ["Plans", " → ".join(f"{e(x.get('plans'))} plans" + (f" ({e(x.get('note'))})" if x.get("note") else "")
                                 + f", Waves {', '.join(str(w) for w in x.get('waves') or [])}" for x in sch) if sch else NA],
            ["Models", f"{fn(o.get('models'))}, from the largest wave to the smallest" if o.get("models") else NA],
            ["Ways of asking", (f"{len(o.get('conditions'))}: " + ", ".join(e(c) for c in o.get("conditions"))) if o.get("conditions") else NA],
            ["Holdout tests", e(o.get("holdout_tests")) if o.get("holdout_tests") else NA],
            ["Planned ratings", fn(o.get("planned_evaluations"))],
            ["Estimated run time", f"about {fn(o.get('estimated_hours'))} hours" if o.get("estimated_hours") else NA]]
    return rows


def progress_rows(S: dict, R: dict) -> list[list[str]]:
    rows = []
    for m in (S or {}).get("milestones") or []:
        if not isinstance(m, dict):
            continue
        st = str(m.get("status") or "pending")
        if st == "pending" and (m.get("done") or 0) > 0:
            st = "partial"      # ratings reused or made earlier: started, not waiting on anything
        st = {"pending": "not started", "running": "running now", "complete": "complete",
              "partial": "started; continues in a later step"}.get(st, st)
        pp = m.get("plans_planned") or m.get("plans_new")
        pdn = (m.get("plans_done") if m.get("plans_done") is not None else
               (pp if m.get("status") == "complete" else (0 if m.get("status") in (None, "pending") else None)))
        plans = ("fictional test plan" if m.get("kind") == "holdout" else
                 (f"{fn(pdn)} of {fn(pp)}" if isinstance(pp, int) and pp else NA))
        r = plan_range(m)
        rows.append([lab(m.get("label")), (f"{r[0]}–{r[1]}" if r else "fictional"), e(st), plans, f"{fn(m.get('done'))} of {fn(m.get('planned'))}"])
    return rows


def main_callout(where: str, S: dict | None, sc: dict) -> str:
    """The dated update note for one section of the main page ('' when there is nothing to say)."""
    ups = sc.get("updates") or []
    link = ' Its preliminary results are in <a href="#run3">Section 7</a>.'
    o = (S or {}).get("overall") or {}
    if where == "question":
        return update_box(ups, None, "Run 3, designed on " + e(fdate((sc.get("original") or {}).get("decided") or "")) +
                          ", rates five plan sections with all ten models; its scope has since been updated as follows.",
                          f"<p>{link.strip()}</p>", why=False)
    if where == "method":
        return update_box(ups, ["U1", "U4", "U5"], "Run 3 rates five of these elements for each priority, and some of its rules changed.",
                          f"<p>{link.strip()}</p>", why=False)
    if where == "breadth":
        return update_box(ups, ["U3"], "Run 3 adds its own breadth stage, larger than this check.", f"<p>{link.strip()}</p>", why=False)
    sl = stage_lines(S)
    sched = (f"<p>The schedule now runs in stages (status of {local_time((S or {}).get('updated_at'))}). {OVERLAP} "
             "Work left is each stage’s own model time, from the status file:</p><ul class=\"clean\">"
             + "".join(f"<li>{x}</li>" for x in sl) + "</ul>") if sl else ""
    if where == "next":
        prog = sched + ((f"<p>Run 3 has done {fn(o.get('done'))} of its {fn(o.get('planned'))} planned ratings; "
                         f"progress and results are in <a href=\"#run3\">Section 7</a>.</p>") if o else f"<p>{link.strip()}</p>")
        return update_box(ups, None, "Run 3 has started with a focused design, and its scope was updated as follows.", prog)
    if where == "summary":
        return update_box(ups, ["U2", "U3", "U5"], "Run 3 follows the lesson on time: it settles the comparison on 10, then 25 plans before it widens.",
                          f"<p>{link.strip()}</p>", why=False)
    if where == "pipeline":
        ms = [m for m in (S or {}).get("milestones") or [] if isinstance(m, dict) and m.get("rate_per_min") and (m.get("runtime_min") or 0) >= 5]
        sp = "".join(f"<li>{lab(m.get('label'))}: {float(m['rate_per_min']):.1f} ratings a minute, the latest speed measured in this milestone.</li>"
                     for m in ms)
        tail = ((f"<p>Run 3 now times the bigger models on this laptop, with several requests at once; from its status file:</p><ul class=\"clean\">{sp}</ul>" if sp else "")
                + (f"<p>Its current scope plans {fn(o.get('planned'))} ratings. At today's speeds, the steps left add up to "
                   f"{fn((o.get('eta_min') or 0) / 60) if o.get('eta_min') is not None else NA} hours if run one after another; "
                   f"steps now overlap, so the run should finish sooner.{link}</p>" if o else f"<p>{link.strip()}</p>") + sched)
        return update_box(ups, ["U1", "U2", "U3", "U5"], "Run 3 runs a smaller scope first, so these full-design times are not its schedule.", tail, why=False)
    return ""


def main_section(bs, T, S: dict | None, sc: dict, R: dict, changes: list[dict]) -> str:
    """Section 7 of the main page: Run 3 as designed, the updates, progress, and preliminary results."""
    o = sc.get("original") or {}
    ups = sc.get("updates") or []
    ms = [m for m in (S or {}).get("milestones") or [] if isinstance(m, dict)]
    RM = (R or {}).get("milestones") or {}
    src = {"database": "the results database", "cache": "the last good read of the results database", "none": None}.get((R or {}).get("source"))
    CB = (R or {}).get("combined") or {}
    fin_all = [x for x in CB.values() if x.get("kind") == "main" and x.get("results")]
    fin = [RM[m["id"]] for m in ms if m.get("kind") == "main" and (RM.get(m["id"]) or {}).get("results")]
    brd_all = [x for x in CB.values() if x.get("kind") == "breadth" and x.get("results")]
    brd = [RM[m["id"]] for m in ms if m.get("kind") == "breadth" and (RM.get(m["id"]) or {}).get("results")]

    def blocks(pooled, each, fn_block):
        """The pooled (all waves) block first; each wave folded underneath it when a pooled block exists."""
        if not pooled:
            return "".join(fn_block(x) for x in each)
        rest = pooled[1:] + each
        return (fn_block(pooled[0])
                + (f'<details class="waves"><summary>Smaller blocks: each plan range and each wave on its own ({len(rest)} blocks, '
                   f'including plans not yet finished in the other waves)</summary>{"".join(fn_block(x) for x in rest)}</details>' if rest else ""))
    hold = [m for m in ms if m.get("kind") == "holdout" and m.get("holdout")]
    names = {s.get("element_id"): s.get("name") for s in ((S or {}).get("setup") or {}).get("sections") or [] if isinstance(s, dict)}
    names.update(o.get("section_names") or {})

    def cards(items):
        return '<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr))">' + "".join(f'<div class="card stat"><div class="big">{v}</div><div class="lbl">{l}</div></div>'
                                              for v, l in items) + "</div>"

    def main_block(x):
        r = x["results"]
        a = r.get("agreement") or {}
        bm = sorted((r.get("by_model") or {}).items(), key=lambda kv: -kv[1]["mean_level"])
        chart = (f'<div class="chartbox">{bs.bars([(k, v["mean_level"], "n = " + fn(v["n"])) for k, v in bm], maxv=4, fmt=lambda v: ff(v))}'
                 + bs.explain("Each model’s average level on the four-level rubric, over the finished plans of this milestone.",
                              "A longer bar means a more generous model; the small text gives how many ratings each average rests on.",
                              (f"The most generous model averages {ff(bm[0][1]['mean_level'])} and the strictest {ff(bm[-1][1]['mean_level'])}; "
                               "that gap is a difference in habit, not in accuracy." if len(bm) >= 2 else "One model only so far."))
                 + "</div>")
        be = r.get("by_element") or {}
        sect = bs.table(["Section", "Ratings with a score", "Mean level (1–4)"],
                        [[e(v.get("name") or names.get(k, k)), fn(v["n"]), ff(v["mean_level"])] for k, v in be.items()])
        bc = r.get("by_condition") or {}
        cond = bs.table(["Method", "A · score first", "B · explanation first"],
                        [[f"<b>{mm}</b>"] + [(f"{ff(bc[mm + s]['mean_level'])} <span class=\"hint\">n = {fn(bc[mm + s]['n'])}</span>"
                                              if bc.get(mm + s) else NA) for s in "AB"] for mm in ("M1", "M2", "M3", "M4")])
        con = r.get("contrasts") or []
        ct = bs.table(["What changed", "Matched pairs", "Level changed", "Average shift"],
                      [[e(c["description"]), fn(c["pairs"]), fp(c["changed"]), f"{c['mean_diff']:+.2f} levels"] for c in con]) if con else ""
        reasons = r.get("held_out_reasons") or {}
        rs = ("; ".join(f"{e(k)}: {fn(v)}" for k, v in reasons.items())) if reasons else "none"
        return (f"<h4>{lab(x['label'])}: {fn(x['plans_finished'])} of {fn(x['plans_planned'])} plans finished, {fn(r['ratings'])} ratings</h4>"
                + cards([(ff(r.get("mean_level")), "mean level, on the 1–4 rubric scale"),
                         (fa(a.get("alpha")), f"agreement among the {fn(a.get('n_models'))} models ({T('alpha', 'Krippendorff’s alpha')}; 1 = full, 0 = chance)"),
                         (fp(a.get("all_same")), f"of {fn(a.get('units_all_models'))} units got the same level from every model"),
                         (fp(r.get("quotes_verified_share")), f"of {fn(r.get('quotes_offered'))} quotes found word for word in the plan"),
                         (fn(r.get("held_out")), "ratings held out with no score (never counted as zero)")])
                + chart
                + "<p>The table gives the average level per plan section, so you can see which parts of the plans the models rate lower.</p>" + sect
                + "<p>The next table gives the average level for each way of asking, on the same units.</p>" + cond
                + (("<p>The last table pairs the same model on the same unit, asked two ways, and counts how often the level changed.</p>" + ct) if ct else "")
                + f"<p class=\"hint\">Held out, by reason: {rs}."
                + (f" {fn(x['rows_unfinished'])} more ratings belong to plans that are still running and are left out." if x.get("rows_unfinished") is not None
                   else " This block pools the waves on the plans finished in all of them, so every model rated the same units.") + "</p>")

    def breadth_block(x):
        r = x["results"]
        a = r.get("agreement") or {}
        pl = r.get("plans") or {}
        bm = sorted((r.get("by_model") or {}).items(), key=lambda kv: -kv[1]["mean_level"])
        be = r.get("by_element") or {}
        return (f"<h4>{lab(x['label'])}: {fn(x['plans_finished'])} of {fn(x['plans_planned'])} plans finished, {fn(r['ratings'])} ratings</h4>"
                + cards([(ff(r.get("mean_level")), "mean level, on the 1–4 rubric scale"),
                         (fa(a.get("alpha")), f"agreement among the {fn(a.get('n_models'))} models (alpha)"),
                         (fp(a.get("all_same")), "of units got the same level from every model"),
                         (f"{ff(pl.get('plan_mean_min'))}–{ff(pl.get('plan_mean_max'))}", "range of plan averages"),
                         (ff(pl.get("model_spread_mean")), "levels between the strictest and most generous model, on a typical plan")])
                + "<p>The first table gives each model’s average level across these plans, from the most generous model down.</p>"
                + bs.table(["Model", "Ratings with a score", "Mean level (1–4)"], [[e(k), fn(v["n"]), ff(v["mean_level"])] for k, v in bm])
                + "<p>The second table gives the average level per plan section.</p>"
                + bs.table(["Section", "Ratings with a score", "Mean level (1–4)"],
                           [[e(v.get("name") or names.get(k, k)), fn(v["n"]), ff(v["mean_level"])] for k, v in be.items()])
                + (f"<p class=\"hint\">{fn(x['rows_unfinished'])} more ratings belong to plans that are still running and are left out.</p>"
                   if x.get("rows_unfinished") is not None else
                   "<p class=\"hint\">This block pools the waves on the plans finished in all of them, so every model rated the same units.</p>"))

    def hold_block(m):
        h = m["holdout"]
        order = {"OMITTED": 0, "CONFLICTING": 1, "CONTROL": 2}
        bk = sorted((h.get("by_kind") or {}).items(), key=lambda kv: order.get(kv[0], 9))
        return (f"<h4>{lab(m.get('label'))}: {fn(h.get('tests'))} test ratings</h4>"
                + bs.table(["Kind of test"] + [l for _, l in RESULT] + ["Test ratings"],
                           [[e(KIND.get(k, k))] + [fp(v.get(c)) for c, _ in RESULT] + [fn(v.get("n"))] for k, v in bk]))

    run_ch = [c for c in changes if str(c.get("run_id", "")).startswith("run003")]
    ch_t = bs.table(["Area", "Why", "What changed", "How it was checked"],
                    [[f"<b>{e(c.get('area'))}</b>", e(c.get("issue_short") or c.get("issue")), e(c.get("change_short") or c.get("change")),
                      e(c.get("verification_short") or c.get("verification"))] for c in run_ch]) if run_ch else ""
    where = (f"<p>Progress is counted in {T('finished_plan', 'finished plans')}, and the site is rebuilt after every 5 of them "
             f"and when a milestone completes. {OVERLAP} These figures are the status of {local_time((S or {}).get('updated_at'))}.</p>"
             + ("<ul class=\"clean\">" + "".join(f"<li>{x}</li>" for x in stage_lines(S)) + "</ul>" if stage_lines(S) else "")
             + "<p>The table lists every milestone in run order, with the plans it covers.</p>"
             + bs.table(["Milestone", "Plans", "Status", "Plans finished", "Ratings done"], progress_rows(S, R))
             + '<p class="hint"><a href="status.html">Open the live Run 3 status page →</a></p>') if S else f"<p>The run has not written a status file yet: {NA}.</p>"
    res_intro = ("<p>These results are preliminary and will move as more plans finish: each block names the plans and ratings it rests on. "
                 "Ratings from plans that are still running are left out until their plan is finished"
                 + (f"; the numbers come from {src}, read {local_time((R or {}).get('built_at'))}." if src else ".") + "</p>")
    body = f"""
<h3>Run 3 as designed</h3>
<p>The design below was set on {e(fdate(o.get('decided')))} and is kept as it was set. Changes made since then are listed under it as dated updates.</p>
{bs.table(['What', 'As designed'], original_rows(o)) if o else f'<p>{NA}</p>'}
{update_box(ups)}
<h3>Where the run is now</h3>
{where}
<h3>First results, from finished plans only</h3>
{res_intro}
{blocks(fin_all, fin, main_block) if fin else f'<p>No plan is finished in every way of asking yet, so the first results are {NA}. They appear here once the first plans finish; until then, the live status page shows running totals marked as not final.</p>'}
<h3>Holdout tests</h3>
<p>Each holdout test changes one thing in a fictional plan and checks whether the level moves the way a careful reviewer’s would.
Pass means the level dropped (or, for a formatting-only control, stayed the same); partial means only the 0–100 score dropped.</p>
{''.join(hold_block(m) for m in hold) if hold else f'<p>The holdout results are {NA}: they appear when a wave finishes its holdout tests.</p>'}
<h3>Breadth stage: many plans, one way of asking</h3>
<p>The breadth stage (update U3) asks whether the models agree across many more plans, in one way of asking: M2A, the detailed rubric with the score first.</p>
{blocks(brd_all, brd, breadth_block) if brd else f'<p>Breadth results are {NA}: the stage starts after the 25-plan milestones.</p>'}
{('<h3>What changed for Run 3</h3><p>These changes were made before Run 3 started, so its ratings are not mixed with Run 2’s.</p>' + ch_t) if ch_t else ''}"""
    return bs.section("run3", "7 · Run 3 so far", "Run 3: five plan sections, ten models, first results", ["consistency", "evidence", "safe"],
                      "Run 3 is running now, so every number in this section is partial and preliminary. It rates five sections of each plan "
                      "with all ten models, to ask again whether the models agree and whether their evidence is real. The results use only "
                      "finished plans, and no human has checked them yet.", body,
                      "Next: the glossary explains every term used on this page.")


if __name__ == "__main__":   # quick look: .venv/bin/python site/run3.py
    t0 = time.time()
    S, err = status()
    R = results(S, cache=None)
    print(f"status: {err or 'ok'}; results from {R.get('source')}{(' (' + R['reason'] + ')') if R.get('reason') else ''}")
    for mid, x in (R.get("milestones") or {}).items():
        print(f"  {mid}: {x['plans_finished']} finished plans ({x['decided_by']}), {x['rows_in_db']} rows in db, "
              f"{x['rows_unfinished']} from unfinished plans")
    print(f"({time.time() - t0:.2f}s)")
