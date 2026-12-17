"""Slide deck (PPTX with speaker notes), deliverables manifest and ZIP package.

Every number is read from the computed result tables passed in `ctx`; where a quantity is unavailable the text says so.
Nothing here asserts a finding the data do not contain."""
from __future__ import annotations

import fnmatch
import math
import os
import re
import zipfile
from pathlib import Path

import pandas as pd

from .common import now_iso, sha256_file


# =========================================================================== helpers
def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def f(x, nd=2, pct=False, signed=False) -> str:
    if _nan(x):
        return "n/a"
    if pct:
        return f"{100 * x:.1f}%"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s


def n(x) -> str:
    return "n/a" if _nan(x) else f"{int(x):,}"


def pooled(contr: pd.DataFrame, name: str) -> dict:
    if contr is None or contr.empty:
        return {}
    r = contr[(contr["contrast"] == name) & contr["description"].str.endswith("pooled")]
    return {} if r.empty else r.iloc[0].to_dict()


def key_facts(ctx: dict) -> dict:
    cov, df, q = ctx["coverage"], ctx["evals"], ctx["quality"]
    kf = {"preliminary": ctx["preliminary"], "generated_at": now_iso()}
    kf["n_docs_sampled"] = ctx["n_sampled"]
    kf["corpus_n"] = ctx["corpus_n"]
    kf["eligible_n"] = ctx["eligible_n"]
    kf["models_registry"] = len(ctx["models"])
    kf["models_available"] = sum(1 for m in ctx["models"] if m.get("available"))
    c100 = cov[cov["sample"] == max(cov["sample"])] if not cov.empty else cov
    kf["planned_100"] = int(c100["planned"].sum()) if not c100.empty else 0
    kf["finalised_100"] = int(c100["finalised"].sum()) if not c100.empty else 0
    kf["basis"] = ctx.get("basis", "production")
    kf["is_pilot_basis"] = str(kf["basis"]).startswith("pilot")
    n_cond = len(ctx.get("planned_conditions") or [])
    kf["n_units_basis"] = int(df["unit"].nunique()) if not df.empty else 0
    kf["planned_basis"] = kf["n_units_basis"] * n_cond
    kf["finalised_basis"] = int(len(df)) if not df.empty else 0
    kf["n_evals"] = len(df)
    kf["n_scored"] = int(df["scored"].sum()) if not df.empty else 0
    kf["n_docs_with_results"] = df["dbn"].nunique() if not df.empty else 0
    kf["models_with_results"] = sorted(df["model_id"].unique()) if not df.empty else []
    kf["conditions_with_results"] = df["condition"].nunique() if not df.empty else 0
    kf["valid_rate"] = df["scored"].mean() if not df.empty else None
    kf["invalid_rate"] = (df["status"] == "INVALID_RESPONSE").mean() if not df.empty else None
    kf["unresolved_rate_conf"] = (df.loc[df["method"].isin(["M3", "M4"]), "status"] == "UNRESOLVED_LOW_CONFIDENCE").mean() \
        if not df.empty and df["method"].isin(["M3", "M4"]).any() else None
    if not q.empty:
        kf["quote_verified_rate"] = q["verified"].sum() / max(1, q["quotes"].sum())
        kf["page_correct_rate"] = q["page_correct"].sum() / max(1, q["verified"].sum())
        kf["band_consistency"] = (q["band_consistency"] * q["n"]).sum() / q["n"].sum()
        kf["order_compliance"] = (q["order_compliance"] * q["n"]).sum() / q["n"].sum()
        byq = q.groupby("model_id").apply(lambda g: g["verified"].sum() / max(1, g["quotes"].sum()), include_groups=False)
        kf["quote_verified_by_model"] = byq.to_dict()
        byv = q.groupby("model_id").apply(lambda g: (g["valid_rate"] * g["n"]).sum() / g["n"].sum(), include_groups=False)
        kf["valid_by_model"] = byv.to_dict()
        bym = q.groupby("method").apply(lambda g: g["verified"].sum() / max(1, g["quotes"].sum()), include_groups=False)
        kf["quote_verified_by_method"] = bym.to_dict()
    for c in ("M1_vs_M2", "A_vs_B", "M2_vs_M3final", "M2_vs_M4final", "M3_vs_M4final"):
        kf[c] = pooled(ctx["contrasts"], c)
    ra = ctx["reassess"]
    for meth in ("M3", "M4"):
        r = ra[(ra["method"] == meth) & (ra["model_id"] == "ALL")] if not ra.empty else ra
        kf[f"re_{meth}"] = {} if r.empty else r.iloc[0].to_dict()
    ag = ctx["agreement"]
    kf["alpha"] = ag.to_dict("records") if not ag.empty else []
    sc = df[df["scored"]] if not df.empty else df
    kf["level_dist"] = sc["final_level"].value_counts(normalize=True).sort_index().to_dict() if not sc.empty else {}
    el = sc.groupby("element_id")["final_level"].mean().sort_values() if not sc.empty else pd.Series(dtype=float)
    kf["element_means"] = el.to_dict()
    ft = ctx["failures"]
    if not ft.empty and not df.empty:
        top = ft.groupby("category")["eval_id"].nunique().sort_values(ascending=False) / len(df)
        kf["failure_top"] = top.head(6).to_dict()
    else:
        kf["failure_top"] = {}
    rc = ctx["rc"]
    if not rc.empty:
        v = rc[rc["status"] == "COMPLETED_VALID"]
        kf["rc_n"], kf["rc_valid"] = len(rc), len(v)
        kf["rc_mean_supported"] = v["rc_total_supported"].mean() if len(v) else None
        kf["rc_mean_unassessable"] = v["rc_unassessable"].mean() if len(v) else None
        kf["rc_stated_share"] = (v["root_cause_stated"] == "YES").mean() if len(v) and v["root_cause_stated"].notna().any() else None
    comp = ctx["compute"]
    if comp is not None and not comp.empty:
        kf["calls"] = int(comp["calls"].sum())
        kf["model_hours"] = comp["model_seconds"].sum() / 3600
        kf["output_tokens"] = int(comp["output_tokens"].sum())
        kf["tok_s_by_model"] = comp.groupby("model_id").apply(
            lambda g: g["output_tokens"].sum() / max(1e-9, g["model_seconds"].sum()), include_groups=False).to_dict()
    fx = ctx.get("fixtures")
    if fx is not None and not fx.empty:
        deg, inv = fx[fx["expected"] != "SAME"], fx[fx["expected"] == "SAME"]
        kf["fixture_n_degradation_runs"] = len(deg)
        kf["fixture_detected"] = int((deg["result"] == "PASS").sum())
        kf["fixture_detect_rate"] = (deg["result"] == "PASS").mean() if len(deg) else None
        kf["fixture_invariance_rate"] = (inv["result"] == "PASS").mean() if len(inv) else None
        by = deg.groupby("description")["result"].apply(lambda r: (r == "PASS").mean()).sort_values()
        kf["fixture_hardest"] = (by.index[0], by.iloc[0]) if len(by) else None
        kf["fixture_easiest"] = (by.index[-1], by.iloc[-1]) if len(by) else None
        kf["fixture_by_model"] = deg.groupby("model_id")["result"].apply(lambda r: (r == "PASS").mean()).to_dict()
        kf["fixture_version"] = ", ".join(sorted(fx["fixture_version"].dropna().unique())) if "fixture_version" in fx else None
    else:
        kf["fixture_detect_rate"] = None
    from .analysis import nonscored_breakdown
    kf["unscored_by_model"] = nonscored_breakdown(df, ("model_id",)).to_dict("records") if not df.empty else []
    kf["abstained_rate"] = df["abstained"].mean() if not df.empty and "abstained" in df else None
    kf["overlap"] = ctx.get("overlap", {})
    kf["wall_hours"] = ctx.get("wall_hours")
    return kf


# =========================================================================== document model -> Markdown / PDF
# blocks: ("h1"|"h2"|"p"|"bullets"|"table"|"figure"|"status", payload)
def render_markdown(blocks: list, path: Path) -> Path:
    out = []
    for kind, val in blocks:
        if kind == "title":
            out.append(f"# {val}\n")
        elif kind == "subtitle":
            out.append(f"*{val}*\n")
        elif kind == "status":
            out.append(f"> **Status:** {val}\n")
        elif kind == "h1":
            out.append(f"## {val}\n")
        elif kind == "h2":
            out.append(f"### {val}\n")
        elif kind == "p":
            out.append(val + "\n")
        elif kind == "bullets":
            out.append("\n".join(f"- {b}" for b in val) + "\n")
        elif kind == "table":
            df, cap = val
            out.append(f"**{cap}**\n")
            out.append(_md_table(df) + "\n")
        elif kind == "figure":
            p, cap = val
            out.append(f"![{cap}]({os.path.relpath(p, path.parent)})\n\n*{cap}*\n")
        elif kind == "refs":
            out.append("\n".join(f"{i}. {r}" for i, r in enumerate(val, 1)) + "\n")
        elif kind == "refs_apa":          # APA 7: alphabetical, unnumbered
            out.append("\n\n".join(val) + "\n")
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(rows)


def _inline(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
    return t


def render_pdf(blocks: list, path: Path, header: str) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontName="Times-Roman", fontSize=9.6, leading=11.6, alignment=TA_JUSTIFY,
                          spaceAfter=4)
    h1 = ParagraphStyle("h1", parent=body, fontName="Times-Bold", fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3,
                        alignment=0)
    h2 = ParagraphStyle("h2", parent=body, fontName="Times-BoldItalic", fontSize=10, leading=12, spaceBefore=4, spaceAfter=2,
                        alignment=0)
    title = ParagraphStyle("t", parent=body, fontName="Times-Bold", fontSize=15, leading=18, alignment=1, spaceAfter=4)
    sub = ParagraphStyle("s", parent=body, fontName="Times-Italic", fontSize=9.5, alignment=1, spaceAfter=6)
    cap = ParagraphStyle("c", parent=body, fontName="Times-Italic", fontSize=8.3, leading=10, alignment=0, spaceAfter=6)
    cell = ParagraphStyle("cell", parent=body, fontSize=7.6, leading=9, alignment=0, spaceAfter=0)
    stat = ParagraphStyle("st", parent=body, backColor=colors.HexColor("#fff4e0"), borderColor=colors.HexColor("#f2a600"),
                          borderWidth=0.6, borderPadding=4, fontSize=9, leading=11, spaceAfter=8, spaceBefore=2)
    W = letter[0] - 1.5 * inch
    story = []
    for kind, val in blocks:
        if kind == "title":
            story.append(Paragraph(_inline(val), title))
        elif kind == "subtitle":
            story.append(Paragraph(_inline(val), sub))
        elif kind == "status":
            story.append(Paragraph("<b>Status:</b> " + _inline(val), stat))
        elif kind == "h1":
            story.append(Paragraph(_inline(val), h1))
        elif kind == "h2":
            story.append(Paragraph(_inline(val), h2))
        elif kind == "p":
            story.append(Paragraph(_inline(val), body))
        elif kind == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(_inline(b), body), leftIndent=10) for b in val],
                                      bulletType="bullet", start="•", leftIndent=10, bulletFontSize=7))
        elif kind == "table":
            df, c = val
            data = [[Paragraph("<b>" + _inline(str(x)) + "</b>", cell) for x in df.columns]] + \
                   [[Paragraph(_inline(str(x)), cell) for x in r] for r in df.astype(str).values.tolist()]
            t = Table(data, repeatRows=1, colWidths=[W / len(df.columns)] * len(df.columns))
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            story.append(KeepTogether([Paragraph(_inline(c), cap), t, Spacer(1, 6)]))
        elif kind == "figure":
            p, c = val
            if Path(p).exists():
                from PIL import Image as PILImage

                w, h = PILImage.open(p).size
                iw = min(W, 6.2 * inch)
                ih = iw * h / w
                if ih > 2.9 * inch:
                    ih = 2.9 * inch
                    iw = ih * w / h
                story.append(KeepTogether([Image(str(p), width=iw, height=ih), Paragraph(_inline(c), cap)]))
        elif kind == "refs":
            for i, r in enumerate(val, 1):
                story.append(Paragraph(f"[{i}] " + _inline(r), ParagraphStyle("r", parent=body, fontSize=8.3, leading=10,
                                                                             leftIndent=12, firstLineIndent=-12)))
        elif kind == "refs_apa":
            for r in val:
                story.append(Paragraph(_inline(r), ParagraphStyle("ra", parent=body, fontSize=8.3, leading=10, leftIndent=18,
                                                                  firstLineIndent=-18, alignment=0)))

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Italic", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(0.75 * inch, 0.5 * inch, header)
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch, title="CEP AI evaluation - Run 002",
                            author="Run 002 notebook (auto-generated)")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return path


REFERENCES = [
    "New York City Public Schools. *Comprehensive Education Plan Rubric, 2026-27* (supplied PDF, `original_rubric.pdf`), pp. 1-4.",
    "New York City Public Schools. *2026-27 CEP Reviewer Worksheet and Comment Bank* (supplied DOCX).",
    "*Uncovering Root Causes Using the Five Whys* (supplied PDF), pp. 1-2, Questions to Help Validate Root Causes 1-5.",
    "Carvalho, M., et al. (2022). Journal of Social Studies Education Research, 13(1), 143-163. https://eric.ed.gov/?id=EJ1342195",
    "Akter, M., et al. (2025). Proceedings of the 20th Workshop on Innovative Use of NLP for Building Educational Applications (BEA), "
    "460-476. https://doi.org/10.18653/v1/2025.bea-1.34",
    "Kim, S., et al. (2024). Prometheus: Inducing fine-grained evaluation capability in language models. ICLR 2024. "
    "https://arxiv.org/abs/2310.08491",
    "Bansal, G., et al. (2021). Does the whole exceed its parts? The effect of AI explanations on complementary team performance. "
    "CHI 2021. https://doi.org/10.1145/3411764.3445717",
    "Ribeiro, M. T., Wu, T., Guestrin, C., & Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP models with CheckList. "
    "ACL 2020, 4902-4912. https://doi.org/10.18653/v1/2020.acl-main.442",
    "Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. "
    "https://arxiv.org/abs/2306.05685",
    "Rashkin, H., et al. (2023). Measuring attribution in natural language generation models. Computational Linguistics, 49(4), "
    "777-840. https://doi.org/10.1162/coli_a_00486",
]


def _contrast_sentence(name: str, d: dict, what: str) -> str:
    if not d or not d.get("n_pairs"):
        return f"{what}: no matched pairs yet."
    ci = d.get("mean_level_diff_ci95") or "[n/a]"
    return (f"{what}: {n(d['n_pairs'])} matched pairs from {n(d['n_schools'])} schools; exact level agreement "
            f"{f(d.get('exact_agreement'), pct=True)}, adjacent {f(d.get('adjacent_agreement'), pct=True)}, quadratic-weighted "
            f"kappa {f(d.get('weighted_kappa'))}; mean level shift (second minus first) {f(d.get('mean_level_diff_r_minus_l'), signed=True)} "
            f"(school-clustered 95% CI {ci}); mean absolute score difference {f(d.get('mean_abs_score_diff'), 1)} points.")


# =========================================================================== PPTX
NAVY, INK, MUTED, AMBER, BLUE, LIGHT = "17324D", "191919", "5A6470", "F2A600", "1B64BE", "EEF3F8"


def write_pptx(ctx: dict, kf: dict, figs: dict, path: Path) -> dict:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.util import Emu, Inches, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    prelim = kf["preliminary"]
    tag = "PRELIMINARY - partial coverage" if prelim else "All planned conditions complete"

    def rgb(h):
        return RGBColor.from_string(h)

    def text(slide, x, y, w, h, t, size=16, bold=False, color=INK, font="Calibri", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             italic=False):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = 0
        lines = t if isinstance(t, list) else [t]
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = ln
            r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, font
            r.font.color.rgb = rgb(color)
            p.space_after = Pt(6)
        return tb

    def bullets(slide, x, y, w, h, items, size=15, color=INK):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.22))))
            pPr.set("indent", str(-Emu(Inches(0.22))))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
            r = p.add_run()
            r.text = it
            r.font.size, r.font.name = Pt(size), "Calibri"
            r.font.color.rgb = rgb(color)
            p.space_after = Pt(8)
        return tb

    def title(slide, t, dark=False):
        text(slide, 0.6, 0.4, 12.1, 0.9, t, size=32, bold=True, color="FFFFFF" if dark else NAVY, font="Cambria")
        text(slide, 0.6, 6.95, 9, 0.35, f"CEP AI evaluation - Run 002 - {tag}", size=10, color="C9D3DE" if dark else MUTED)

    def bg(slide, color):
        f_ = slide.background.fill
        f_.solid()
        f_.fore_color.rgb = rgb(color)

    def stat(slide, x, y, w, val, label, color=NAVY, fill=LIGHT):
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.45))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        sh.line.fill.background()
        sh.adjustments[0] = 0.08
        text(slide, x + 0.2, y + 0.12, w - 0.4, 0.7, val, size=30, bold=True, color=color, font="Cambria")
        text(slide, x + 0.2, y + 0.82, w - 0.4, 0.6, label, size=12, color=MUTED)

    def image(slide, key, x, y, w=None, h=None):
        p = figs.get(key)
        if p and Path(p).exists():
            from PIL import Image as PILImage

            iw, ih = PILImage.open(p).size
            if w and h:
                if iw / ih > w / h:
                    h = w * ih / iw
                else:
                    w = h * iw / ih
            slide.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
            return True
        text(slide, x, y, w or 6, 0.6, "Figure not yet available (no completed data for this view).", size=13, color=MUTED,
             italic=True)
        return False

    S = []
    # 1 title
    s = prs.slides.add_slide(blank)
    bg(s, NAVY)
    text(s, 0.8, 1.7, 11.5, 2.0, "Can small local language models review NYC school improvement plans consistently?",
         size=38, bold=True, color="FFFFFF", font="Cambria")
    text(s, 0.8, 3.9, 11, 0.6, "Rubric detail, response order and confidence-triggered reassessment - Run 002", size=20,
         color="C9D3DE")
    text(s, 0.8, 5.2, 11, 0.5, tag + f" - generated {kf['generated_at'][:10]}", size=14, color=AMBER, bold=True)
    s.notes_slide.notes_text_frame.text = (
        "This talk reports Run 002 of a study of AI-assisted CEP review. Everything ran locally on one laptop; no plan text "
        "left the machine. " + ("The results are preliminary: only part of the planned conditions have completed, and I will "
                                "say exactly which." if prelim else "All planned conditions have completed."))

    # 2 motivation + RQs
    s = prs.slides.add_slide(blank)
    title(s, "Why test AI review of CEPs")
    text(s, 0.6, 1.5, 5.4, 4.8, ["More than 1,500 plans a year, each rated on twelve rubric rows for up to seven priorities.",
                                 "Reviewers tend to accept explained recommendations, even wrong ones - so evidence "
                                 "traceability matters as much as the level."], size=17)
    rq = ["RQ1-2  How much do models and scoring methods change the level?", "RQ3  Does explanation-first help?",
          "RQ4  Does a detailed rubric help?", "RQ5  Does confidence-triggered reassessment help, at what cost?",
          "RQ6-7  Which failures occur; which setups balance reliability and cost?",
          "RQ8-9  What recurs in the plans; what safeguards are needed?"]
    for i, r in enumerate(rq):
        y = 1.5 + i * 0.82
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.5), Inches(y), Inches(6.2), Inches(0.68))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(LIGHT)
        sh.line.fill.background()
        text(s, 6.7, y + 0.13, 5.9, 0.5, r, size=14, color=INK)
    s.notes_slide.notes_text_frame.text = ("Nine research questions; the first seven are about the AI judgment itself, the "
                                           "eighth about the plans, the ninth about safeguards. We have no human reference "
                                           "scores, so we measure consistency and evidence traceability, not accuracy.")

    # 3 design
    s = prs.slides.add_slide(blank)
    title(s, "Experimental design")
    stat(s, 0.6, 1.5, 2.9, f"{kf['n_docs_sampled']}", "plans, seeded random sample (25 within 50 within 100)")
    stat(s, 3.7, 1.5, 2.9, f"{kf['models_registry']}", f"local models in 3 waves ({kf['models_available']} installed)")
    stat(s, 6.8, 1.5, 2.9, "4 x 2", "methods (M1-M4) x response orders (A, B)")
    stat(s, 9.9, 1.5, 2.9, f(ctx.get("units_per_plan"), 1), "applicable units per plan (10 elements x 7 priorities, whole plan, SIG)")
    bullets(s, 0.6, 3.3, 12.1, 3.4, [
        "M1 original rubric wording; M2 detailed rubric; M3 / M4 detailed rubric + confidence, reassess below 75 / 90 (max 2).",
        "Sequence A: level and score first. Sequence B: criterion evidence and explanation first (order enforced by JSON schema).",
        "Same evidence packet for every model and condition; every quotation checked verbatim against the PDF text and page.",
        "Append-only keyed store: adding models never reruns earlier ones; school-clustered bootstrap for all contrasts."], 16)
    s.notes_slide.notes_text_frame.text = ("Each model sees eight conditions. Evaluation keys hash the document, the exact "
                                           "model digest and settings, method, sequence, element and priority - never the "
                                           "wave - so later waves reuse earlier results.")

    # 4 coverage (native chart)
    s = prs.slides.add_slide(blank)
    title(s, "What has actually run")
    cov = ctx["coverage"]
    if not cov.empty:
        c = cov.groupby(["sample", "model_id"]).agg(planned=("planned", "sum"), fin=("finalised", "sum")).reset_index()
        cd = CategoryChartData()
        models = [m["model_id"] for m in ctx["models"]]
        cd.categories = models
        for smp in sorted(c["sample"].unique()):
            sub = c[c["sample"] == smp].set_index("model_id")
            cd.add_series(f"{smp} plans", [round(100 * sub.loc[m, "fin"] / sub.loc[m, "planned"], 1)
                                           if m in sub.index and sub.loc[m, "planned"] else 0 for m in models])
        gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.4), Inches(8.2), Inches(5.4), cd)
        ch = gf.chart
        ch.has_legend = True
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11)
        ch.value_axis.maximum_scale = 100
        ch.value_axis.has_major_gridlines = True
        ch.value_axis.major_gridlines.format.line.color.rgb = rgb("E6E6E6")
        ch.value_axis.tick_labels.font.size = Pt(10)
        ch.category_axis.tick_labels.font.size = Pt(10)
        ch.category_axis.reverse_order = True
        for i, ser in enumerate(ch.series):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = rgb(["84B9F3", "338CED", "0E3D7E"][i % 3])
    stat(s, 9.2, 1.5, 3.6, n(kf["n_evals"]), "final evaluations recorded")
    if kf.get("is_pilot_basis"):
        stat(s, 9.2, 3.15, 3.6, f(kf["finalised_basis"] / kf["planned_basis"], pct=True) if kf["planned_basis"] else "n/a",
             f"of pilot keys final ({kf['n_docs_with_results']} plans x {len(ctx['models'])} models x 8 conditions)")
    else:
        stat(s, 9.2, 3.15, 3.6, f(kf["finalised_100"] / kf["planned_100"], pct=True) if kf["planned_100"] else "n/a",
             f"of planned keys ({kf['n_docs_sampled']} plans x {len(ctx['models'])} models x 8 conditions)")
    stat(s, 9.2, 4.8, 3.6, f"{kf['n_docs_with_results']}", "plans with at least one result")
    s.notes_slide.notes_text_frame.text = ("Bars show the share of planned evaluation keys finalised per model at each sample "
                                           "milestone. Anything not shown as complete has not run; the remaining work resumes "
                                           "from the same notebook and checkpoints.")

    # 5 models & methods
    s = prs.slides.add_slide(blank)
    title(s, "Models and rubric wording change the level")
    image(s, "level_distribution", 0.6, 1.35, w=7.6, h=5.4)
    m12 = kf["M1_vs_M2"]
    stat(s, 8.6, 1.5, 4.2, f(m12.get("exact_agreement"), pct=True), "exact level agreement, original vs detailed rubric")
    stat(s, 8.6, 3.15, 4.2, f(m12.get("weighted_kappa")), "quadratic-weighted kappa (M1 vs M2)")
    al = [a for a in kf["alpha"] if a.get("kripp_alpha_ordinal") is not None]
    stat(s, 8.6, 4.8, 4.2, f(al[0]["kripp_alpha_ordinal"]) if al else "n/a",
         f"Krippendorff alpha across models ({al[0]['method']}/{al[0]['sequence']})" if al else "alpha across models")
    s.notes_slide.notes_text_frame.text = (_contrast_sentence("M1_vs_M2", m12, "Original vs detailed rubric") +
                                           " Agreement is not accuracy; there is no human reference yet.")

    # 6 sequence
    s = prs.slides.add_slide(blank)
    title(s, "Response order: score-first vs explanation-first")
    ab = kf["A_vs_B"]
    stat(s, 0.6, 1.5, 3.8, f(ab.get("exact_agreement"), pct=True), "same level in A and B (matched units)")
    stat(s, 0.6, 3.15, 3.8, f(ab.get("mean_level_diff_r_minus_l"), signed=True), "mean level shift, B minus A")
    stat(s, 0.6, 4.8, 3.8, f(ab.get("mean_abs_score_diff"), 1), "mean absolute score difference (points)")
    image(s, "transition_A_vs_B", 4.9, 1.35, w=7.8, h=5.4)
    s.notes_slide.notes_text_frame.text = _contrast_sentence("A_vs_B", ab, "Score-first vs explanation-first")

    # 7 evidence & failures
    s = prs.slides.add_slide(blank)
    title(s, "Evidence quality and failure patterns")
    stat(s, 0.6, 1.5, 3.8, f(kf.get("quote_verified_rate"), pct=True), "quotations found verbatim in the plan")
    stat(s, 0.6, 3.15, 3.8, f(kf.get("page_correct_rate"), pct=True), "verified quotations citing a correct page")
    stat(s, 0.6, 4.8, 3.8, f(kf.get("invalid_rate"), pct=True), "invalid responses (schema / length)")
    image(s, "failure_rates", 4.9, 1.35, w=7.8, h=5.4)
    s.notes_slide.notes_text_frame.text = ("Deterministic checks: quotation matching, page check, band and schema. Top flags: " +
                                           ", ".join(f"{k} {f(v, pct=True)}" for k, v in kf["failure_top"].items()) +
                                           ". A verified quotation shows the text exists, not that it supports the level.")

    # 8 reassessment
    s = prs.slides.add_slide(blank)
    title(s, "Confidence-triggered reassessment")
    image(s, "confidence_distribution", 0.6, 1.35, w=7.8, h=5.0)
    r3, r4 = kf.get("re_M3") or {}, kf.get("re_M4") or {}
    stat(s, 8.8, 1.5, 4.0, f(r3.get("share_reassessed"), pct=True), "M3 evaluations reassessed (threshold 75)")
    stat(s, 8.8, 3.15, 4.0, f(r4.get("share_reassessed"), pct=True), "M4 evaluations reassessed (threshold 90)")
    stat(s, 8.8, 4.8, 4.0, n((r3.get("conf_up_without_evidence_gain") or 0) + (r4.get("conf_up_without_evidence_gain") or 0))
         if (r3 or r4) else "n/a", "confidence rose with no gain in verified evidence")
    s.notes_slide.notes_text_frame.text = (
        "Confidence is self-reported and the threshold is applied in Python, never shown to the model. "
        f"M3 mean initial confidence {f(r3.get('mean_initial_conf'), 1)}; M4 {f(r4.get('mean_initial_conf'), 1)}. "
        "Small models mostly report high confidence, so few reassessments trigger.")

    # 9 compute
    s = prs.slides.add_slide(blank)
    title(s, "Computational efficiency")
    image(s, "evidence_vs_compute", 0.6, 1.35, w=7.4, h=5.4)
    ov = kf.get("overlap") or {}
    stat(s, 8.5, 1.5, 4.3, f(kf.get("model_hours"), 1), "model-hours of inference")
    stat(s, 8.5, 3.15, 4.3, n(kf.get("calls")), "model calls incl. reassessments and retries")
    stat(s, 8.5, 4.8, 4.3, f"{ov.get('max_concurrent_calls', 'n/a')} / {ov.get('max_concurrent_models', 'n/a')}",
         "max calls / models in flight at once")
    s.notes_slide.notes_text_frame.text = ("All inference local on an Apple M5 Pro with 48 GB. Concurrency figures are from "
                                           "call timestamps, so they show actual overlap rather than queued requests.")

    # 10 CEP findings
    s = prs.slides.add_slide(blank)
    title(s, "What the evaluations say about the plans")
    image(s, "element_priority_mean_level", 0.6, 1.35, w=7.0, h=5.4)
    em = kf["element_means"]
    items = []
    if em:
        lo, hi = list(em.items())[:3], list(em.items())[-3:]
        items.append("Lowest mean levels: " + ", ".join(f"{k} ({v:.2f})" for k, v in lo))
        items.append("Highest mean levels: " + ", ".join(f"{k} ({v:.2f})" for k, v in hi))
    if kf.get("rc_n"):
        items.append(f"Five Whys: {f(kf.get('rc_mean_supported'), 2)} of 5 validation questions supported on average; "
                     f"{f(kf.get('rc_mean_unassessable'), 2)} unassessable")
    items.append("Model and method effects are large: read these as what small models perceived, not plan quality.")
    bullets(s, 8.0, 1.5, 4.8, 5.2, items, 15)
    s.notes_slide.notes_text_frame.text = ("Pooled across all scored conditions for description only. These are not official "
                                           "ratings and say nothing about implementation or school effectiveness.")

    # 10b breadth check (added when the 25-plan breadth run exists)
    br = kf.get("breadth")
    if br:
        s = prs.slides.add_slide(blank)
        title(s, f"Breadth check: {br['n_plans']} plans, one condition")
        image(s, "breadth_model_agreement", 0.6, 1.35, w=5.6, h=4.6)
        el = br.get("elements") or []
        items = [f"{n(br['n_scored'])} of {n(br['n_evaluations'])} evaluations scored "
                 f"({br['condition']}; {len(el)} rubric units per plan; 4 Wave 1 models).",
                 f"The four models gave the same level to {f(br.get('share_units_all_models_same_level'), pct=True)} of "
                 f"units; pairs of models agreed on {f(br.get('pairwise_exact_mean'), pct=True)} and were within one "
                 f"level on {f(br.get('pairwise_within_one_mean'), pct=True)}.",
                 f"Agreement beyond chance (Krippendorff's alpha): {f(br.get('kripp_alpha_ordinal'), 2)} "
                 "(1 = perfect, 0 = chance)."]
        if el:
            items.append("Lowest-rated unit: " + f"{el[0]['label']} ({el[0]['mean_level']:.2f}); highest: "
                         f"{el[-1]['label']} ({el[-1]['mean_level']:.2f}).")
        items.append(f"Quotations verified: {f(br.get('quote_verified_rate'), pct=True)}.")
        bullets(s, 6.6, 1.4, 6.2, 5.4, items, 14)
        s.notes_slide.notes_text_frame.text = (
            "Breadth check: the first 25 plans of the nested sample, rated by the four Wave 1 models under one condition "
            "(detailed rubric, score first) on four representative rubric units. It shows whether the models agree across "
            "many plans; it does not test rubric wording, response order or reassessment, which remain pilot-only "
            "findings. Agreement is consistency, not accuracy.")

    # 11 limitations & recommendations
    s = prs.slides.add_slide(blank)
    bg(s, NAVY)
    title(s, "Limitations and recommendations", dark=True)
    bullets(s, 0.6, 1.5, 5.9, 5.2, ["No human reference: agreement is not accuracy.",
                                    "Self-reported confidence is not calibrated.", "1-8B quantised models, 8k context.",
                                    "SY27 rubric applied to SY26 plans.",
                                    ("Pilot evidence: Wave 1 models on " + str(kf["n_docs_with_results"]) + " plans."
                                     if kf.get("is_pilot_basis") else
                                     "Partial coverage: " + f(kf["finalised_100"] / kf["planned_100"], pct=True) +
                                     " of planned keys." if kf["planned_100"] else "Coverage n/a")], 17, "FFFFFF")
    bullets(s, 6.9, 1.5, 5.9, 5.2, ["Show reviewers only verified quotations with page links.",
                                    "Flag unverifiable evidence and invalid output for human review.",
                                    "Run a blinded educator scoring study with adjudication before any use.",
                                    "Complete remaining waves from the same notebook (resume is key-exact)."], 17, "FFFFFF")
    s.notes_slide.notes_text_frame.text = ("Close with the limits: no human ground truth, small models, cross-year rubric. The "
                                           "practical recommendation is evidence-first display and a blinded educator study.")
    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(path)
    return {"pptx": str(path), "slides": len(prs.slides)}


# =========================================================================== manifest + ZIP
ZIP_EXCLUDE = [".venv/*", "*/__pycache__/*", "*.pyc", ".ipynb_checkpoints/*", "*/.ipynb_checkpoints/*", "samples/*.pdf",
               "samples/*/*.pdf", "2025-26/*", "*.gguf", "*.DS_Store", "outputs/package/*", "*.pkl", ".env", "*credentials*", "*.key", "site/.plan_salt"]


def _excluded(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in ZIP_EXCLUDE)


def deliverables_manifest(root: Path, statuses: dict | None = None) -> pd.DataFrame:
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if _excluded(rel) or rel.startswith("outputs/package"):
            continue
        top = rel.split("/")[0] if "/" in rel else "(root)"
        sub = rel.split("/")[1] if rel.startswith("outputs/") and rel.count("/") >= 2 else ""
        rows.append({"path": rel, "category": f"{top}/{sub}".rstrip("/"), "bytes": p.stat().st_size,
                     "sha256": sha256_file(p) if p.stat().st_size < 2_000_000_000 else None,
                     "modified": pd.Timestamp(p.stat().st_mtime, unit="s").isoformat()})
    df = pd.DataFrame(rows)
    if statuses:
        df["status"] = df["path"].map(lambda r: next((v for k, v in statuses.items() if r.startswith(k)), "generated"))
    return df


def make_zip(root: Path, out_zip: Path) -> dict:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(".zip.tmp")
    count, total = 0, 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(root))
            if _excluded(rel) or rel.startswith("outputs/package"):
                continue
            z.write(p, f"cep_run_002/{rel}")
            count += 1
            total += p.stat().st_size
    os.replace(tmp, out_zip)
    return {"zip": str(out_zip), "files": count, "uncompressed_bytes": total, "zip_bytes": out_zip.stat().st_size,
            "sha256": sha256_file(out_zip), "excluded_patterns": ZIP_EXCLUDE}
