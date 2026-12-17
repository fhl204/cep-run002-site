"""Master results database: every evaluation of every run in one SQLite file, plus its figures.

outputs/master/cep_master.sqlite (internal: contains school codes and plan extracts; never published)

Tables
  runs            one row per source store: label, experiment version, methodology hash, store path, counts, updated_at
  evaluations     one documented row per evaluation (columns as in utils/run003.COLUMN_DOC) + run_label
  holdout_tests   paired holdout results (variant vs base) with the expected direction and the outcome
  prompts         exact prompt text per element x method x order (evidence replaced by a marker)
  extracts        the evidence extract each evaluation assessed (packet id, plan, element, priority, pages, text)
  parameters      protocol and inference settings (key/value), frozen protocol hashes
  models          model registry with tags, digests, sizes, waves
  milestones      Run 3 milestone status (planned, done, runtime, ETA) as of the last update
  changes         the study's change log (config/cicp_changes.json)
The database is rebuilt per source on every update (idempotent): rows of a source are deleted and re-inserted.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import run003 as R3
from .common import now_iso

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "outputs" / "master" / "cep_master.sqlite"
FIG = ROOT / "outputs" / "run003" / "figures"


def _con(db: Path = DB) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=30)
    try:
        con.execute("PRAGMA journal_mode=WAL")      # readers (site builders) never wait on the run's writes
    except sqlite3.OperationalError:
        pass
    return con


def _replace(con, table: str, df: pd.DataFrame, where: tuple | None = None):
    if where:
        try:
            con.execute(f'DELETE FROM "{table}" WHERE "{where[0]}" = ?', (where[1],))
        except sqlite3.OperationalError:
            pass
        mode = "append"
    else:
        mode = "replace"
    if df is None or df.empty:
        return
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    try:
        df.to_sql(table, con, if_exists=mode, index=False)
    except (sqlite3.OperationalError, pd.errors.DatabaseError):   # new columns: rebuild the table with the union of columns
        old = pd.read_sql(f'SELECT * FROM "{table}"', con)
        pd.concat([old, df], ignore_index=True).to_sql(table, con, if_exists="replace", index=False)


def update(sources: list[dict], *, plan_order: dict, models: list[dict], holdout_meta: dict, prompts: pd.DataFrame | None,
           extracts: pd.DataFrame | None, params: list[dict], milestones: list[dict] | None, holdout_pairs: pd.DataFrame | None,
           changes_path: Path = ROOT / "config" / "cicp_changes.json", db: Path = DB, milestone_of=None) -> dict:
    """sources: [{"run_label", "store", "experiment_version", "kind": main|holdout|pilot|breadth}]"""
    mm = {m["model_id"]: m for m in models}
    out = {"db": str(db), "sources": {}}
    with _con(db) as con:
        runs = []
        for s in sources:
            recs = R3.load_store(Path(s["store"]))
            if s.get("filter"):                      # e.g. only the units inside the current scope
                recs = [r for r in recs if s["filter"](r)]
            reused = []
            if s.get("reuse"):                       # breadth: ratings made in another store under the same key
                have = {r["eval_id"] for r in recs}
                reused = [r for r in R3.load_store(Path(s["reuse"]["store"])) if s["reuse"]["keep"](r) and r["eval_id"] not in have]
            rows = R3.documented_rows(recs + reused, plan_order=plan_order, models_meta=mm,
                                      holdout_meta=holdout_meta if s["kind"] == "holdout" else None,
                                      milestone_of=s.get("milestone_of") or (milestone_of if s["kind"] == "main" else None),
                                      row_label=s.get("row_label"))
            if s.get("reuse") and not rows.empty:
                rows["reused_from_8_condition_run"] = rows["eval_id"].isin({r["eval_id"] for r in reused})
            if not rows.empty:
                rows.insert(0, "run_label", s["run_label"])
                rows.insert(1, "source_kind", s["kind"])
            _replace(con, "evaluations", rows, ("run_label", s["run_label"]))
            runs.append({"run_label": s["run_label"], "kind": s["kind"], "experiment_version": s.get("experiment_version"),
                         "methodology_hash": (recs[0].get("methodology_hash") if recs else None), "store": str(s["store"]),
                         "evaluations": len(rows), "scored": int((~rows["held_out"]).sum()) if len(rows) else 0,
                         "held_out": int(rows["held_out"].sum()) if len(rows) else 0, "updated_at": now_iso()})
            out["sources"][s["run_label"]] = len(rows)
        _replace(con, "runs", pd.DataFrame(runs))
        if holdout_pairs is not None:
            _replace(con, "holdout_tests", holdout_pairs)
        if prompts is not None:
            _replace(con, "prompts", prompts)
        if extracts is not None:
            _replace(con, "extracts", extracts)
        _replace(con, "parameters", pd.DataFrame(params))
        _replace(con, "models", pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()}
                                               for m in models]))
        if milestones is not None:
            _replace(con, "milestones", pd.DataFrame(milestones))
        if changes_path.exists():
            _replace(con, "changes", pd.DataFrame(json.loads(changes_path.read_text())))
        for sql in ('CREATE INDEX IF NOT EXISTS ix_eval_run ON evaluations(run_label)',
                    'CREATE INDEX IF NOT EXISTS ix_eval_unit ON evaluations(dbn, element_id, priority_id)'):
            try:
                con.execute(sql)
            except sqlite3.OperationalError:
                pass
    return out


def read(sql: str, db: Path = DB) -> pd.DataFrame:
    with _con(db) as con:
        return pd.read_sql(sql, con)


# ============================================================================== figures (from the database)
def figures(run_label: str = "run003 focus", holdout_label: str = "run003 holdout", db: Path = DB, out: Path = FIG) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    from . import reporting as RP

    out.mkdir(parents=True, exist_ok=True)
    reg = []
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": RP.GRID, "axes.labelcolor": RP.TEXT2, "xtick.color": RP.TEXT2,
                         "ytick.color": RP.TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    ev = read(f"SELECT * FROM evaluations WHERE run_label = '{run_label}'", db)
    ms = read("SELECT * FROM milestones", db) if _has(db, "milestones") else pd.DataFrame()
    cond_order = [f"{m}{s}" for m in ("M1", "M2", "M3", "M4") for s in ("A", "B")]

    # 1 progress per milestone
    if not ms.empty:
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(ms) + 0.9))
        y = np.arange(len(ms))[::-1]
        ax.barh(y, [1] * len(ms), color=RP.GRID, height=0.55)
        ax.barh(y, ms["progress"].astype(float), color=RP.CAT[0], height=0.55)
        for yi, (_, m) in zip(y, ms.iterrows()):
            ax.text(1.01, yi, f"{int(m['done']):,} / {int(m['planned']):,}  ({100 * float(m['progress']):.0f}%)  {m['status']}",
                    va="center", fontsize=8, color=RP.TEXT)
        ax.set_yticks(y, ms["label"]); ax.set_xlim(0, 1.55); ax.set_xticks([]); ax.grid(False)
        ax.set_title("Run 3 progress by milestone (evaluations done / planned)", loc="left", fontsize=10, color=RP.TEXT)
        ax.spines["bottom"].set_visible(False)
        RP.save_fig(fig, ms[["id", "label", "planned", "done", "progress", "status"]], out, "run3_progress",
                               "Evaluations done out of planned, per milestone, in run order.", reg)
    sc = ev[~ev["held_out"].astype(bool)].copy() if not ev.empty else ev
    if sc.empty:
        return reg
    sc["condition"] = sc["method"] + sc["sequence"]
    models_order = list(sc.sort_values(["wave", "model_id"])["model_id"].drop_duplicates())

    # 2 mean level heatmap model x condition
    pv = sc.pivot_table(index="model_id", columns="condition", values="level", aggfunc="mean").reindex(index=models_order,
                                                                                                     columns=cond_order)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(pv) + 1.3))
    im = ax.imshow(pv.values.astype(float), cmap=RP.SEQ, vmin=1, vmax=4, aspect="auto")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 2.45 else RP.TEXT)
    ax.set_xticks(range(len(cond_order)), cond_order); ax.set_yticks(range(len(pv)), pv.index); ax.grid(False)
    ax.set_title("Mean level (1-4) by model and condition", loc="left", fontsize=10, color=RP.TEXT)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    RP.save_fig(fig, pv.reset_index(), out, "run3_mean_level_model_condition",
                           "Mean final level per model (rows, by wave) and condition (M1-M4 x order A/B).", reg)

    # 3 level distribution by element
    els = ["E02", "E03", "E04", "E07", "E08"]
    dist = (sc.groupby("element_id")["level"].value_counts(normalize=True).unstack(fill_value=0)
            .reindex(index=[e for e in els if e in set(sc["element_id"])], columns=[1, 2, 3, 4], fill_value=0))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(dist) + 1.2))
    left = np.zeros(len(dist))
    cols = ["#c8ddf9", "#84b9f3", "#338ced", "#0e3d7e"]
    for k, lv in enumerate([1, 2, 3, 4]):
        ax.barh(range(len(dist)), dist[lv], left=left, color=cols[k], height=0.6, label=f"Level {lv}",
                edgecolor="white", linewidth=1)
        for i, (l, w) in enumerate(zip(left, dist[lv])):
            if w >= 0.07:
                ax.text(l + w / 2, i, f"{100 * w:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if lv >= 3 else RP.TEXT)
        left += dist[lv].values
    ax.set_yticks(range(len(dist)), [f"{e} {R3.ELEMENT_TEXT.get(e, e)}" for e in dist.index]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.25))
    ax.set_title("How often each level was given, by section (all models and conditions)", loc="left", fontsize=10, color=RP.TEXT)
    RP.save_fig(fig, dist.reset_index(), out, "run3_levels_by_element", "Share of levels 1-4 per focus section.", reg)

    # 4 pairwise exact agreement between models (same unit, same condition)
    key = ["dbn", "element_id", "priority_id", "condition"]
    wide = sc.pivot_table(index=key, columns="model_id", values="level", aggfunc="first").reindex(columns=models_order)
    if wide.shape[1] >= 2:
        n = wide.shape[1]
        ag = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                both = wide.iloc[:, [i, j]].dropna()
                if len(both) >= 5:
                    ag[i, j] = float((both.iloc[:, 0] == both.iloc[:, 1]).mean())
        fig, ax = plt.subplots(figsize=(0.62 * n + 2.6, 0.55 * n + 1.4))
        im = ax.imshow(ag, cmap=RP.SEQ, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                if not np.isnan(ag[i, j]):
                    ax.text(j, i, f"{100 * ag[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if ag[i, j] > 0.6 else RP.TEXT)
        ax.set_xticks(range(n), models_order, rotation=40, ha="right"); ax.set_yticks(range(n), models_order); ax.grid(False)
        ax.set_title("Same level given by two models (% of shared items)", loc="left", fontsize=10, color=RP.TEXT)
        RP.save_fig(fig, pd.DataFrame(ag, index=models_order, columns=models_order).reset_index(), out,
                               "run3_model_agreement", "Pairwise exact agreement between models on the same unit and condition.", reg)

    # 5 condition effects by model: share of ratings that changed level
    rows = []
    for mdl, g in sc.groupby("model_id"):
        w = g.pivot_table(index=["dbn", "element_id", "priority_id"], columns="condition", values="level", aggfunc="first")
        for lab, a, b in (("Rubric wording (M1 vs M2)", ["M1A", "M1B"], ["M2A", "M2B"]),
                          ("Order (A vs B)", ["M1A", "M2A", "M3A", "M4A"], ["M1B", "M2B", "M3B", "M4B"])):
            d = [(w[x] - w[y]).dropna() for x, y in zip(b, a) if x in w and y in w]
            d = pd.concat(d) if d else pd.Series(dtype=float)
            if len(d):
                rows.append({"model_id": mdl, "contrast": lab, "changed": float((d != 0).mean()),
                             "higher": float((d > 0).mean()), "lower": float((d < 0).mean()), "n": len(d)})
    ce = pd.DataFrame(rows)
    if not ce.empty:
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(models_order) + 1.3))
        y = {m: i for i, m in enumerate(models_order)}
        for k, (lab, g) in enumerate(ce.groupby("contrast", sort=False)):
            ax.scatter(g["changed"], [y[m] + (k - 0.5) * 0.25 for m in g["model_id"]], s=42, color=RP.CAT[k], label=lab,
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(models_order)), models_order); ax.invert_yaxis(); ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(axis="x", color=RP.GRID)
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
        ax.set_title("How often changing the question changed the level", loc="left", fontsize=10, color=RP.TEXT, pad=22)
        RP.save_fig(fig, ce, out, "run3_condition_effects",
                               "Share of matched ratings whose level changed: M1 vs M2 wording, and order A vs B, per model.", reg)

    # 6 holdout outcomes
    if _has(db, "holdout_tests"):
        ho = read("SELECT * FROM holdout_tests", db)
        if not ho.empty:
            ho["wave"] = ho["model_wave"].astype("Int64")
            t = (ho.groupby(["kind", "wave"])["result"].value_counts(normalize=True).unstack(fill_value=0)
                 .reindex(columns=["PASS", "PARTIAL", "FAIL", "NOT_EVALUABLE"], fill_value=0))
            fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.3))
            left = np.zeros(len(t))
            colr = {"PASS": RP.CAT[2], "PARTIAL": RP.CAT[3], "FAIL": RP.CAT[7], "NOT_EVALUABLE": "#bdbdbd"}
            for c in t.columns:
                ax.barh(range(len(t)), t[c], left=left, color=colr[c], height=0.6, label=c.replace("_", " ").lower(),
                        edgecolor="white", linewidth=1)
                for i, (l, w) in enumerate(zip(left, t[c])):
                    if w >= 0.08:
                        ax.text(l + w / 2, i, f"{100 * w:.0f}%", ha="center", va="center", fontsize=8, color="white")
                left += t[c].values
            ax.set_yticks(range(len(t)), [f"{k.lower()} - Wave {w}" for k, w in t.index]); ax.invert_yaxis()
            ax.set_xlim(0, 1); ax.set_xticks([])
            ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))   # above the bars, clear of the caption
            ax.set_title("Holdout tests: did the rating respond as expected?", loc="left", fontsize=10, color=RP.TEXT, pad=22)
            RP.save_fig(fig, t.reset_index(), out, "run3_holdout_outcomes",
                                   "Omitted and conflicting evidence should lower the rating (or be flagged); formatting-only "
                                   "controls should not change it.", reg)

    # 7 runtime and held-out share by model
    rt = ev.groupby("model_id").agg(mean_model_s=("model_seconds", "mean"), held_out=("held_out", "mean"),
                                    n=("eval_id", "size"), wave=("wave", "first")).reindex(models_order).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rt) + 1.2))
    ax.barh(range(len(rt)), rt["mean_model_s"], color=RP.CAT[0], height=0.55)
    for i, r in rt.iterrows():
        ax.text(r["mean_model_s"] * 1.01, i, f"{r['mean_model_s']:.0f} s  | held out {100 * r['held_out']:.1f}%  | n={int(r['n']):,}",
                va="center", fontsize=8, color=RP.TEXT)
    ax.set_yticks(range(len(rt)), rt["model_id"]); ax.invert_yaxis(); ax.set_xlim(0, rt["mean_model_s"].max() * 1.6)
    ax.grid(axis="x", color=RP.GRID); ax.set_xlabel("mean model seconds per evaluation (all calls)")
    ax.set_title("Runtime per evaluation, and share held out without a score", loc="left", fontsize=10, color=RP.TEXT)
    RP.save_fig(fig, rt, out, "run3_runtime_by_model", "Mean model time per evaluation and held-out share.", reg)
    plt.close("all")
    return reg



def breadth_figures(run_label: str = "run003 breadth", db: Path = DB, out: Path = FIG) -> list[dict]:
    """Breadth stage (many plans, one condition): mean level by model x section, and pairwise model agreement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import reporting as RP

    out.mkdir(parents=True, exist_ok=True)
    reg = []
    ev = read(f"SELECT * FROM evaluations WHERE run_label = '{run_label}'", db) if _has(db, "evaluations") else pd.DataFrame()
    if ev.empty:
        return reg
    sc = ev[~ev["held_out"].astype(bool)].copy()
    if sc.empty:
        return reg
    n_plans = sc["dbn"].nunique()
    cond = ", ".join(sorted((sc["method"] + sc["sequence"]).unique()))
    models_order = list(sc.sort_values(["wave", "model_id"])["model_id"].drop_duplicates())
    els = [e for e in ["E02", "E03", "E04", "E07", "E08"] if e in set(sc["element_id"])]
    pv = sc.pivot_table(index="model_id", columns="element_id", values="level", aggfunc="mean").reindex(index=models_order, columns=els)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(pv) + 1.9))     # room for two-line section labels above the caption
    im = ax.imshow(pv.values.astype(float), cmap=RP.SEQ, vmin=1, vmax=4, aspect="auto")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 2.45 else RP.TEXT)
    ax.set_xticks(range(len(els)), [f"{e}\n{R3.ELEMENT_TEXT.get(e, e)}" for e in els], fontsize=8)
    ax.set_yticks(range(len(pv)), pv.index); ax.grid(False)
    ax.set_title(f"Breadth: mean level (1-4) by model and section ({n_plans} plans, {cond})", loc="left", fontsize=10, color=RP.TEXT)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    RP.save_fig(fig, pv.reset_index(), out, "run3_breadth_level_model_section",
                f"Mean final level per model (rows, by wave) and section, over {n_plans} plans in one condition ({cond}).", reg)
    key = ["dbn", "element_id", "priority_id"]
    wide = sc.pivot_table(index=key, columns="model_id", values="level", aggfunc="first").reindex(columns=models_order)
    n = wide.shape[1]
    if n >= 2:
        ag = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                both = wide.iloc[:, [i, j]].dropna()
                if len(both) >= 5:
                    ag[i, j] = float((both.iloc[:, 0] == both.iloc[:, 1]).mean())
        fig, ax = plt.subplots(figsize=(0.62 * n + 2.6, 0.55 * n + 1.4))
        ax.imshow(ag, cmap=RP.SEQ, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                if not np.isnan(ag[i, j]):
                    ax.text(j, i, f"{100 * ag[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if ag[i, j] > 0.6 else RP.TEXT)
        ax.set_xticks(range(n), models_order, rotation=40, ha="right"); ax.set_yticks(range(n), models_order); ax.grid(False)
        ax.set_title(f"Breadth: same level given by two models (% of shared units, {n_plans} plans)", loc="left", fontsize=10,
                     color=RP.TEXT)
        RP.save_fig(fig, pd.DataFrame(ag, index=models_order, columns=models_order).reset_index(), out,
                    "run3_breadth_model_agreement", f"Pairwise exact agreement between models on the same unit ({cond}).", reg)
    plt.close("all")
    return reg

def _has(db, table) -> bool:
    with _con(db) as con:
        return bool(con.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (table,)).fetchone())
