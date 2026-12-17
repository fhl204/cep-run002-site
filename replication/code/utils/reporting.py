"""Figures (PNG+SVG+CSV), Excel workbook, and the searchable offline HTML evidence report."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import redact_pii, write_json  # noqa: E402

# Reference palette (validated categorical order; blue sequential ramp; blue<->red diverging with gray midpoint)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LEVEL_COLORS = {1: "#84b9f3", 2: "#338ced", 3: "#1b64be", 4: "#0e3d7e"}  # ordinal blue ramp (steps 250/400/550/700)
METHOD_COLORS = {"M1": CAT[0], "M2": CAT[1], "M3": CAT[2], "M4": CAT[3]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none"})
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SEQ = LinearSegmentedColormap.from_list("seqblue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("divbr", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#b92b2c"])


def save_fig(fig, data: pd.DataFrame, out_dir: Path, name: str, caption: str, registry: list | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    import textwrap

    width_in = fig.get_size_inches()[0]
    fig.text(0.01, -0.01, "\n".join(textwrap.wrap(caption, int(width_in * 17))), fontsize=7, color=TEXT2, ha="left",
             va="top")
    fig.savefig(out_dir / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    data.to_csv(out_dir / f"{name}.csv", index=True)
    plt.close(fig)
    if registry is not None:
        registry.append({"figure": name, "png": str(out_dir / f"{name}.png"), "svg": str(out_dir / f"{name}.svg"),
                         "data": str(out_dir / f"{name}.csv"), "caption": caption})


def _status_tag(partial: bool) -> str:
    return "\nPRELIMINARY - partial coverage" if partial else ""


def fig_progress(cov: pd.DataFrame, out: Path, partial: bool, reg: list, sample: int):
    d = cov[cov["sample"] == sample].groupby(["model_id", "method"]).agg(planned=("planned", "sum"),
                                                                           finalised=("finalised", "sum")).reset_index()
    if d.empty:
        return
    d["pct"] = 100 * d["finalised"] / d["planned"].replace(0, np.nan)
    piv = d.pivot(index="model_id", columns="method", values="pct").fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(piv) + 1.6))
    y = np.arange(len(piv))
    h = 0.8 / max(1, piv.shape[1])
    for k, meth in enumerate(piv.columns):
        ax.barh(y + k * h, piv[meth], height=h * 0.92, color=METHOD_COLORS.get(meth, CAT[k]), label=meth)
    ax.set_yticks(y + h * (piv.shape[1] - 1) / 2, piv.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of planned evaluation keys finalised (both sequences)")
    ax.set_title(f"Execution progress, {sample}-document milestone" + _status_tag(partial))
    ax.legend(ncol=4, loc="lower right", fontsize=8)
    save_fig(fig, d, out, f"progress_sample{sample:03d}", "Finalised = valid, unresolved-low-confidence or invalid final "
             "record. Denominator = applicable units x 2 sequences per model-method.", reg)


def fig_validity(q: pd.DataFrame, out: Path, partial: bool, reg: list):
    if q.empty:
        return
    d = q.groupby(["model_id", "method"]).apply(lambda g: pd.Series({
        "valid": (g["completed_valid"] * g["n"]).sum() / g["n"].sum(),
        "unresolved": (g["unresolved_rate"] * g["n"]).sum() / g["n"].sum(),
        "invalid": (g["invalid_rate"] * g["n"]).sum() / g["n"].sum(),
        "technical": (g["technical_error_rate"] * g["n"]).sum() / g["n"].sum(), "n": g["n"].sum()}), include_groups=False).reset_index()
    d["label"] = d["model_id"] + " " + d["method"]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(d) + 1.6))
    left = np.zeros(len(d))
    cols = {"valid": "#1b64be", "unresolved": "#f2a600", "invalid": "#ec4647", "technical": "#666666"}
    for k, c in cols.items():
        ax.barh(d["label"], 100 * d[k], left=left, color=c, label=k, height=0.75, edgecolor="white", linewidth=1)
        left += 100 * d[k].values
    ax.invert_yaxis()
    ax.set_xlabel("% of final evaluations")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_title("Final status by model and method" + _status_tag(partial), pad=24)
    save_fig(fig, d, out, "validity_by_model_method", "Valid = structurally valid and (M3/M4) threshold met; unresolved = "
             "valid but self-reported confidence below threshold after max reassessments; invalid = schema/parse failure.", reg)


def fig_level_distribution(df: pd.DataFrame, out: Path, partial: bool, reg: list):
    sc = df[df["scored"]]
    if sc.empty:
        return
    t = sc.groupby(["model_id", "method"])["final_level"].value_counts(normalize=True).unstack(fill_value=0)
    t = t.reindex(columns=[1, 2, 3, 4], fill_value=0)
    n = sc.groupby(["model_id", "method"]).size()
    labels = [f"{m} {me} (n={n[(m, me)]})" for m, me in t.index]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(t) + 1.6))
    left = np.zeros(len(t))
    for lv in [1, 2, 3, 4]:
        ax.barh(labels, 100 * t[lv], left=left, color=LEVEL_COLORS[lv], label=f"Level {lv}", height=0.75,
                edgecolor="white", linewidth=1)
        left += 100 * t[lv].values
    ax.invert_yaxis()
    ax.set_xlabel("% of scored evaluations (both sequences)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_title("Assigned rubric levels by model and method" + _status_tag(partial), pad=22)
    save_fig(fig, t.assign(n=n.values), out, "level_distribution", "Levels: 1 Revision Required, 2 Meets Minimum, "
             "3 Promising, 4 Advanced. Directly assigned levels, not averages.", reg)


def fig_score_box(df: pd.DataFrame, out: Path, partial: bool, reg: list):
    sc = df[df["scored"]]
    if sc.empty:
        return
    groups = sorted(sc.groupby(["model_id", "method"]).groups.keys())
    data = [sc[(sc["model_id"] == m) & (sc["method"] == me)]["final_score"].dropna().values for m, me in groups]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
    for patch, (m, me) in zip(bp["boxes"], groups):
        patch.set_facecolor(METHOD_COLORS.get(me, CAT[0]))
        patch.set_alpha(0.85)
    for med in bp["medians"]:
        med.set_color("white")
    ax.set_xticks(range(1, len(groups) + 1), [f"{m}\n{me}" for m, me in groups], fontsize=6.5, rotation=90)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Performance score (0-100, study convention)")
    ax.set_title("Score distributions" + _status_tag(partial))
    save_fig(fig, sc.groupby(["model_id", "method"])["final_score"].describe(), out, "score_distribution",
             "Box = IQR, line = median, whiskers 1.5 IQR; outliers hidden. Bands: L1 0-24, L2 25-49, L3 50-74, L4 75-100.", reg)


def fig_heatmap(mat: pd.DataFrame, out: Path, name: str, title: str, caption: str, reg: list, vmin=0, vmax=1, cmap=None,
                fmt="{:.2f}", xlabel="", ylabel=""):
    if mat.empty:
        return
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * mat.shape[1] + 2), max(3, 0.4 * mat.shape[0] + 1.5)))
    im = ax.imshow(mat.values.astype(float), cmap=cmap or SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    rot = 90 if max(len(str(c)) for c in mat.columns) > 4 else 0
    ax.set_xticks(range(mat.shape[1]), [str(c) for c in mat.columns], rotation=rot, fontsize=7)
    ax.set_yticks(range(mat.shape[0]), [str(i) for i in mat.index], fontsize=7)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                frac = (float(v) - vmin) / (vmax - vmin) if vmax > vmin else 0
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if frac > 0.6 else TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title)
    save_fig(fig, mat, out, name, caption, reg)


def fig_confidence(df: pd.DataFrame, out: Path, partial: bool, reg: list):
    d = df[df["method"].isin(["M3", "M4"]) & df["initial_confidence"].notna()]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    bins = np.arange(0, 105, 5)
    for ax, meth in zip(axes, ["M3", "M4"]):
        s = d[d["method"] == meth]
        ax.hist(s["initial_confidence"], bins=bins, color=CAT[0], alpha=0.9, label="initial", edgecolor="white")
        ax.hist(s["final_confidence"].dropna(), bins=bins, histtype="step", color=CAT[1], linewidth=2, label="final")
        thr = 75 if meth == "M3" else 90
        ax.axvline(thr, color=TEXT, linestyle="--", linewidth=1)
        ax.text(thr, ax.get_ylim()[1] * 0.95, f" threshold {thr}", fontsize=7, color=TEXT)
        ax.set_title(f"{meth} (n={len(s)})")
        ax.set_xlabel("Self-reported confidence (0-100)")
    axes[0].set_ylabel("Evaluations")
    axes[0].legend(fontsize=8)
    fig.suptitle("Self-reported confidence before and after reassessment" + _status_tag(partial), fontsize=10, fontweight="bold",
                 y=1.08)
    save_fig(fig, d.groupby("method")[["initial_confidence", "final_confidence"]].describe(), out, "confidence_distribution",
             "Confidence is self-reported, not a calibrated probability. Threshold applied in Python and never shown to the model.", reg)


def fig_failures(ft: pd.DataFrame, df: pd.DataFrame, out: Path, partial: bool, reg: list):
    if ft.empty:
        return
    n = df.groupby("model_id").size()
    t = ft.groupby(["category", "model_id"])["eval_id"].nunique().unstack(fill_value=0)
    rate = 100 * t.div(n, axis=1)
    rate = rate.loc[rate.max(axis=1).sort_values(ascending=False).index]
    fig_heatmap(rate.round(1), out, "failure_rates", "Flagged failure categories, % of a model's evaluations" + _status_tag(partial),
                "Deterministic checks (quotation, page, band, order, schema) and heuristic flags combined; see failure_flags.csv "
                "for check type. Flags are screening signals, not adjudicated errors.", reg, vmin=0, vmax=max(1, float(rate.values.max())),
                fmt="{:.0f}", xlabel="model", ylabel="category")


def fig_evidence_vs_cost(q: pd.DataFrame, out: Path, partial: bool, reg: list):
    if q.empty:
        return
    d = q.groupby(["model_id", "method"]).agg(verified=("verified", "sum"), quotes=("quotes", "sum"),
                                               sec=("mean_model_seconds", "mean"), n=("n", "sum")).reset_index()
    d["quote_verified_rate"] = d["verified"] / d["quotes"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, meth in enumerate(sorted(d["method"].unique())):
        s = d[d["method"] == meth]
        ax.scatter(s["sec"], 100 * s["quote_verified_rate"], s=40, color=METHOD_COLORS.get(meth, CAT[k]), label=meth,
                   edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in d.iterrows():
        if r["method"] == "M2":
            ax.annotate(r["model_id"], (r["sec"], 100 * r["quote_verified_rate"]), fontsize=6.5, color=TEXT2,
                        xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("Mean model seconds per evaluation (incl. reassessment)")
    ax.set_ylabel("Verified quotation rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.set_title("Evidence verification vs compute" + _status_tag(partial))
    save_fig(fig, d, out, "evidence_vs_compute", "Verified = quotation found verbatim (normalised whitespace/case) in the plan. "
             "Presence in source does not establish that the quote supports the judgment.", reg)


def fig_element_priority(df: pd.DataFrame, out: Path, partial: bool, reg: list):
    sc = df[df["scored"]]
    if sc.empty:
        return
    m = sc.pivot_table(index="element_id", columns="priority_id", values="final_level", aggfunc="mean")
    fig_heatmap(m.round(2), out, "element_priority_mean_level", "Mean assigned level by element and priority (all conditions)"
                + _status_tag(partial), "Pooled over all scored conditions; directly assigned levels averaged for description only "
                "(not an official rating).", reg, vmin=1, vmax=4, fmt="{:.2f}", xlabel="priority", ylabel="element")


def fig_rc(rct: pd.DataFrame, out: Path, partial: bool, reg: list):
    if rct.empty:
        return
    d = rct[rct["status"] == "COMPLETED_VALID"]
    if d.empty:
        return
    t = d.groupby("model_id")["rc_total_supported"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(6), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(t) + 1.6))
    left = np.zeros(len(t))
    ramp = ["#efefef", "#cce3fd", "#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]
    for k in range(6):
        ax.barh(t.index, 100 * t[k], left=left, color=ramp[k], label=str(k), edgecolor="white", linewidth=1)
        left += 100 * t[k].values
    ax.set_xlabel("% of root-cause checks (per model x school x priority)")
    ax.legend(title="checks supported (of 5)", ncol=6, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Five Whys validation: supported checks" + _status_tag(partial), pad=34)
    save_fig(fig, t, out, "rootcause_totals", "Supplementary check, independent of the E02 rubric score; UNASSESSABLE "
             "checks are reported separately and not counted as absent.", reg)


# =========================================================================== Excel workbook
def _xl_safe(df: pd.DataFrame, max_rows=1_000_000, max_chars=32000) -> tuple[pd.DataFrame, bool]:
    trunc = len(df) > max_rows
    d = df.head(max_rows).copy()
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(lambda v: v[:max_chars] if isinstance(v, str) else v)
    d = d.map(lambda v: re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v) if isinstance(v, str) else v)
    return d, trunc


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame], notes: dict[str, str] | None = None) -> dict:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path.parent.mkdir(parents=True, exist_ok=True)
    coverage = {}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            d, trunc = _xl_safe(df if df is not None else pd.DataFrame())
            d.to_excel(xw, sheet_name=name[:31], index=False, startrow=1 if notes and name in notes else 0)
            ws = xw.sheets[name[:31]]
            if notes and name in notes:
                ws.cell(row=1, column=1, value=notes[name]).font = Font(italic=True, color="666666")
            hdr = 2 if notes and name in notes else 1
            for cell in ws[hdr]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1B64BE")
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = ws.cell(row=hdr + 1, column=1)
            if d.shape[1]:
                ws.auto_filter.ref = f"A{hdr}:{get_column_letter(d.shape[1])}{hdr + len(d)}"
            for j, col in enumerate(d.columns, 1):
                try:
                    q90 = pd.Series([len(str(v)) for v in d.iloc[:2000, j - 1]]).quantile(0.9) if len(d) else 10
                    q90 = 10 if pd.isna(q90) else int(q90)
                except Exception:
                    q90 = 10
                w = min(50, max(8, q90, len(str(col)) // 2))
                ws.column_dimensions[get_column_letter(j)].width = w
            coverage[name] = {"rows_written": len(d), "rows_total": 0 if df is None else len(df), "truncated": trunc}
    return coverage


def school_wide(df: pd.DataFrame, conditions: list[str], manifest: pd.DataFrame, units: pd.DataFrame,
                include_overall=False) -> pd.DataFrame:
    """One row per DBN; one column per planned condition per measure (missing stays blank, never zero)."""
    from .analysis import school_aggregates

    agg = school_aggregates(df, include_overall=include_overall)
    base = manifest[["dbn", "selection_order", "sample_membership"]].copy()
    appl = units[units["applicability"] == "APPLICABLE"].groupby("dbn").size().rename("applicable_units")
    base = base.merge(appl, left_on="dbn", right_index=True, how="left")
    for meas, col in (("pct", "aggregate_pct"), ("nunits", "n_scored_units")):
        piv = agg.pivot(index="dbn", columns="condition", values=col) if not agg.empty else pd.DataFrame()
        piv = piv.reindex(columns=conditions)
        piv.columns = [f"{meas}|{c}" for c in piv.columns]
        base = base.merge(piv, left_on="dbn", right_index=True, how="left")
    return base.sort_values("selection_order")


# =========================================================================== HTML evidence report
HTML_TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{{--s1:#fff;--t1:#191919;--t2:#666;--b:#1b64be;--line:#e3e3e3;--warn:#b25d00;--bad:#b92b2c;--ok:#0b7a2a}}
body{{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:var(--t1);margin:0;background:#fafafa}}
header{{background:var(--b);color:#fff;padding:12px 18px}} header h1{{margin:0;font-size:18px}} header p{{margin:4px 0 0;font-size:12px;opacity:.9}}
.bar{{display:flex;flex-wrap:wrap;gap:8px;padding:10px 18px;background:#fff;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}}
select,input{{font:inherit;padding:4px 6px;border:1px solid #ccc;border-radius:4px}} main{{padding:12px 18px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:6px;margin:10px 0;padding:10px 14px}}
.meta{{color:var(--t2);font-size:12px}} .lvl{{font-weight:700;font-size:16px}} .pill{{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;margin-right:4px;border:1px solid #ccc}}
.ok{{color:var(--ok);border-color:var(--ok)}} .warn{{color:var(--warn);border-color:var(--warn)}} .bad{{color:var(--bad);border-color:var(--bad)}}
details{{margin:6px 0}} summary{{cursor:pointer;color:var(--b)}} table{{border-collapse:collapse;width:100%;font-size:12.5px}} td,th{{border-top:1px solid var(--line);padding:4px 6px;vertical-align:top;text-align:left}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:8px;border-radius:4px;font-size:12px;max-height:340px;overflow:auto}}
.banner{{background:#fff4e0;border:1px solid #f2a600;padding:8px 12px;border-radius:6px;margin:10px 0;font-size:13px}}
</style></head><body>
<header><h1>{title}</h1><p>{subtitle}</p></header>
<div class="bar">
<label>School <select id="dbn"></select></label>
<label>Element <select id="el"><option value="">all</option></select></label>
<label>Priority <select id="pr"><option value="">all</option></select></label>
<label>Model <select id="mo"><option value="">all</option></select></label>
<label>Method <select id="me"><option value="">all</option><option>M1</option><option>M2</option><option>M3</option><option>M4</option></select></label>
<label>Sequence <select id="sq"><option value="">all</option><option>A</option><option>B</option></select></label>
<label>Search <input id="q" placeholder="text in explanation/quote"></label>
</div>
<main><div class="banner">{banner}</div><div id="out"></div></main>
<script>
const INDEX={index};
const RUBRIC={rubric};
const DATA={{}};
const $=id=>document.getElementById(id);
function opt(sel,vals){{vals.forEach(v=>{{const o=document.createElement('option');o.value=v;o.textContent=v;sel.appendChild(o);}});}}
opt($('dbn'),INDEX.dbns); opt($('el'),INDEX.elements); opt($('pr'),INDEX.priorities); opt($('mo'),INDEX.models);
function load(dbn,cb){{ if(DATA[dbn]) return cb(); const s=document.createElement('script'); s.src='data/'+dbn+'.js'; s.onload=cb; document.body.appendChild(s);}}
function esc(t){{return (t==null?'':String(t)).replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));}}
function pill(t,c){{return '<span class="pill '+c+'">'+esc(t)+'</span>';}}
function render(){{ const dbn=$('dbn').value; load(dbn,()=>{{
 const d=DATA[dbn]; const f={{el:$('el').value,pr:$('pr').value,mo:$('mo').value,me:$('me').value,sq:$('sq').value,q:$('q').value.toLowerCase()}};
 let rows=d.evals.filter(r=>(!f.el||r.element_id==f.el)&&(!f.pr||r.priority_id==f.pr)&&(!f.mo||r.model_id==f.mo)&&(!f.me||r.method==f.me)&&(!f.sq||r.sequence==f.sq));
 if(f.q) rows=rows.filter(r=>JSON.stringify(r).toLowerCase().includes(f.q));
 let h='<p class="meta">'+esc(d.school)+' &middot; '+rows.length+' direct evaluations shown (of '+d.evals.length+'). Aggregates are not shown here; every card is one directly assigned level.</p>';
 rows.slice(0,400).forEach(r=>{{
  const rk=r.method=='M1'?'orig|'+r.element_id:'det|'+r.element_id+'|'+(r.priority_id||'PLAN');
  const st=r.status=='COMPLETED_VALID'?pill(r.status,'ok'):((r.status=='UNRESOLVED_LOW_CONFIDENCE'||r.status=='ABSTAINED_INSUFFICIENT_EVIDENCE')?pill(r.status,'warn'):pill(r.status,'bad'));
  const fl=(r.flags||[]).map(x=>pill(x,'bad')).join('');
  let crit='<table><tr><th>criterion</th><th>status</th><th>lvl</th><th>evidence (verification)</th><th>note</th></tr>';
  (r.criteria||[]).forEach(c=>{{ crit+='<tr><td>'+esc(c.criterion_id)+'</td><td>'+esc(c.status)+'</td><td>'+esc(c.level)+'</td><td>'+
    (c.quotes||[]).map(q=>'&ldquo;'+esc(q.quote)+'&rdquo; <span class="meta">[cited p.'+esc(q.cited_page)+'; '+esc(q.match)+'; page '+esc(q.page_status)+(q.found_pages&&q.found_pages.length?'; found p.'+q.found_pages.join(','):'')+']</span>').join('<br>')+'</td><td>'+esc(c.note)+'</td></tr>';}});
  crit+='</table>';
  const hist=(r.attempts||[]).map((a,i)=>'#'+i+' '+(i==0?'initial':'reassessment')+': level '+esc(a.level)+', score '+esc(a.score)+', confidence '+esc(a.confidence)+', verified quotes '+esc(a.verified)+(a.valid?'':' (invalid)')).join('<br>');
  h+='<div class="card"><div><span class="lvl">Level '+esc(r.level)+'</span> &middot; score '+esc(r.score)+(r.confidence!=null?' &middot; confidence '+esc(r.confidence):'')+' &nbsp; '+st+fl+'</div>'+
   '<div class="meta">'+esc(r.element_id+' '+r.element_name)+' &middot; '+esc(r.priority_id||'whole plan')+' &middot; '+esc(r.model_id)+' &middot; '+esc(r.method)+' / sequence '+esc(r.sequence)+' &middot; eval '+esc(r.eval_id.slice(0,12))+' &middot; raw attempts: '+esc((r.attempt_ids||[]).join(', '))+'</div>'+
   '<p><b>Explanation:</b> '+esc(r.explanation)+'</p><p><b>Missing evidence:</b> '+esc(r.missing)+'</p>'+crit+
   (hist?'<details><summary>Reassessment history ('+(r.attempts.length-1)+' reassessments)</summary><p>'+hist+'</p></details>':'')+
   '<details><summary>Rubric criteria used ('+(r.method=='M1'?'original wording':'detailed rubric')+')</summary><pre>'+esc(RUBRIC[rk]||'')+'</pre></details>'+
   '<details><summary>Plan evidence supplied to the model ('+esc(r.evidence_chars)+' chars'+(r.truncated?', primary sources truncated':'')+')</summary><pre>'+esc(d.packets[r.packet]||'')+'</pre></details></div>';}});
 if(rows.length>400) h+='<p class="meta">Showing first 400; narrow the filters.</p>';
 $('out').innerHTML=h;}});}}
['dbn','el','pr','mo','me','sq'].forEach(i=>$(i).onchange=render); $('q').oninput=()=>{{clearTimeout(window._t);window._t=setTimeout(render,300);}};
render();
</script></body></html>"""


def write_html_report(out_dir: Path, title: str, subtitle: str, banner: str, ev_records: list[dict], packets: dict,
                      rubric_texts: dict, school_names: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(exist_ok=True)
    by_dbn: dict[str, list] = {}
    for r in ev_records:
        by_dbn.setdefault(r["dbn"], []).append(r)
    for dbn, recs in by_dbn.items():
        pk_used = {}
        rows = []
        for r in sorted(recs, key=lambda x: (x["element_id"], x["priority_id"] or "", x["model_id"], x["method"], x["sequence"])):
            f = r.get("final") or {}
            pid = r.get("evidence_packet_id")
            unit_id = f"{r['dbn']}|{r['element_id']}|{r['priority_id'] or 'PLAN'}"
            if unit_id in packets.get(dbn, {}):
                pk_used[pid] = redact_pii(packets[dbn][unit_id]["text"])
            rows.append({"eval_id": r["eval_id"], "element_id": r["element_id"], "element_name": r["element_name"],
                         "priority_id": r["priority_id"], "model_id": r["model_id"], "method": r["method"],
                         "sequence": r["sequence"], "status": r["status"], "level": f.get("level"), "score": f.get("score"),
                         "confidence": f.get("confidence"), "explanation": redact_pii(r.get("final_explanation") or ""),
                         "missing": redact_pii(r.get("final_missing_evidence") or ""),
                         "criteria": [{**c, "note": redact_pii(c.get("note") or ""),
                                       "quotes": [{**q, "quote": redact_pii(q.get("quote") or "")} for q in c.get("quotes", [])]}
                                      for c in (r.get("final_criteria") or [])],
                         "flags": (r.get("deterministic_flags") or []) + (r.get("process_flags") or []),
                         "attempts": [{"level": a.get("level"), "score": a.get("score"), "confidence": a.get("confidence"),
                                       "verified": (a.get("evidence") or {}).get("n_verified"), "valid": a.get("valid")}
                                      for a in (r.get("attempt_validations") or [])] if r["method"] in ("M3", "M4") else [],
                         "attempt_ids": r.get("attempt_ids"), "packet": pid, "evidence_chars": r.get("evidence_chars"),
                         "truncated": r.get("evidence_truncated")})
        payload = {"school": f"{dbn} {school_names.get(dbn, '')}", "evals": rows, "packets": pk_used}
        (out_dir / "data" / f"{dbn}.js").write_text(f"DATA[{json.dumps(dbn)}]=" + json.dumps(payload, ensure_ascii=False) + ";",
                                                     encoding="utf-8")
    index = {"dbns": sorted(by_dbn), "elements": sorted({r["element_id"] for r in ev_records}),
             "priorities": sorted({r["priority_id"] or "PLAN" for r in ev_records}),
             "models": sorted({r["model_id"] for r in ev_records})}
    page = HTML_TEMPLATE.format(title=html.escape(title), subtitle=html.escape(subtitle), banner=banner,
                                index=json.dumps(index), rubric=json.dumps(rubric_texts, ensure_ascii=False))
    p = out_dir / "evidence_report.html"
    p.write_text(page, encoding="utf-8")
    return p
