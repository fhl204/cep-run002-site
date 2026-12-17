"""Exploratory pilot: the structured answers database (cep_answers.sqlite) as an alternative evidence source.

The database (built outside this project by a separate ETL) stores, for each school and year, the cells of the Section 5
needs-assessment tables: Data Trend(s), Root Cause(s) and Priority Need. It therefore covers rubric elements E01-E03
only. This module
* reads the database strictly read-only (SQLite URI mode=ro; the file is never written);
* maps each database table to a plan priority by page (a table's page is the first page of that priority's section);
* builds evidence packets in the same format as the PDF pipeline, so the prompt differs only in the evidence text;
* measures completeness: how much of the PDF's text for each field the database cell contains.
All database text is treated as untrusted source evidence, exactly like PDF text.
"""
from __future__ import annotations

import re
import sqlite3
import urllib.parse
from collections import Counter
from pathlib import Path

import pandas as pd

from .common import sha256_text

DB_ELEMENTS = ("E01", "E02", "E03")
FIELD_LABEL = {"Data Trend(s)": "Data Trend(s)", "Root Cause(s)": "Root Cause(s)", "Priority Need": "Priority Need(s)"}
FIELD_ORDER = ["Data Trend(s)", "Root Cause(s)", "Priority Need"]
SECTION_TITLE = "Data Trends, Root Causes and Priority Needs"
DB_EVIDENCE_VERSION = "dbevidence-v1"


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    """Read-only connection; raises rather than creating or modifying the file."""
    return sqlite3.connect("file:" + urllib.parse.quote(str(db_path)) + "?mode=ro", uri=True)


def load_answers(db_path: str | Path, school_year: str = "2025-26") -> tuple[pd.DataFrame, pd.DataFrame]:
    con = connect_ro(db_path)
    try:
        r = pd.read_sql("select * from responses where school_year = ?", con, params=(school_year,))
        ds = pd.read_sql("select * from doc_status where school_year = ?", con, params=(school_year,))
    finally:
        con.close()
    return r, ds


def clean_cell(t: str | None) -> str:
    """Undo the narrow-column line wrapping of table cells: 'social-\\nemotional' -> 'social-emotional'."""
    t = (t or "").replace("\r", "")
    t = re.sub(r"-\n(?=\w)", "-", t)
    return re.sub(r"\s*\n\s*", " ", t).strip()


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9%]+", (t or "").lower())


def pdf_fields(packet_text: str) -> dict[str, str]:
    """Concatenate the PDF packet's labelled cell text per field (all rows, all pages)."""
    out = {f: [] for f in FIELD_ORDER}
    for line in packet_text.split("\n"):
        m = re.match(r"⟦([^⟧]+)⟧\s*(.*)", line)
        if not m:
            continue
        lab = m.group(1)
        for f, plab in FIELD_LABEL.items():
            if lab.startswith(plab.split("(")[0].strip()):
                out[f].append(m.group(2))
    return {f: " ".join(v) for f, v in out.items()}


def map_tables(school_rows: pd.DataFrame, pdf_packets: dict) -> dict[int, str]:
    """table_no -> priority_id, by matching the table's page to the pages of each priority's E01 packet."""
    pages = {}
    for uid, pk in pdf_packets.items():
        dbn, e, pid = uid.split("|")
        if e == "E01":
            pages[pid] = pk["meta"]["pages"]
    out = {}
    for t, g in school_rows.groupby("table_no"):
        pg = int(g["page"].min())
        hit = [pid for pid, ps in pages.items() if ps and pg in ps]
        if not hit:  # a table that starts one page before the section's first detected page
            hit = [pid for pid, ps in pages.items() if ps and min(ps) - 1 <= pg <= max(ps)]
        if hit:
            out[int(t)] = hit[0]
    return out


def build_db_packets(dbn: str, school_rows: pd.DataFrame, pdf_packets: dict) -> tuple[dict, pd.DataFrame]:
    """Evidence packets for E01-E03 units from database cells, plus a per-table completeness table."""
    tmap = map_tables(school_rows, pdf_packets)
    packets, qual = {}, []
    for t, g in school_rows.groupby("table_no"):
        pid = tmap.get(int(t))
        page = int(g["page"].min())
        cells = {f: " ".join(clean_cell(x) for x in g[g["prompt"] == f].sort_values("row_no")["answer_text"])
                 for f in FIELD_ORDER}
        db_chars = sum(len(c) for c in cells.values())
        pdf_pk = pdf_packets.get(f"{dbn}|E01|{pid}") if pid else None
        pf = pdf_fields(pdf_pk["text"]) if pdf_pk else {f: "" for f in FIELD_ORDER}
        row = {"dbn": dbn, "table_no": int(t), "page": page, "priority_id": pid, "db_rows": int(g["row_no"].nunique()),
               "db_agree": int(g["agree"].min()), "db_empty_cells": int(g["empty"].sum()), "db_chars": db_chars,
               "pdf_field_chars": sum(len(v) for v in pf.values())}
        for f in FIELD_ORDER:
            dw, pw = Counter(_words(cells[f])), Counter(_words(pf[f]))
            inter = sum((dw & pw).values())
            key = f.split("(")[0].strip().lower().replace(" ", "_")
            row[f"{key}_coverage"] = round(inter / sum(pw.values()), 3) if pw else None       # share of PDF words in DB
            row[f"{key}_precision"] = round(inter / sum(dw.values()), 3) if dw else None      # share of DB words in PDF
        qual.append(row)
        if pid is None or db_chars < 20:
            continue
        lines = [f"[PDF page {page} | {pid} | {SECTION_TITLE} (structured answers database, table {int(t)})]"]
        for rno, rg in g.groupby("row_no"):
            for f in FIELD_ORDER:
                txt = " ".join(clean_cell(x) for x in rg[rg["prompt"] == f]["answer_text"])
                if txt:
                    lines.append(f"⟦{FIELD_LABEL[f]}⟧ {txt}")
        text = "\n".join(lines)
        for e in DB_ELEMENTS:
            uid = f"{dbn}|{e}|{pid}"
            base = pdf_packets.get(uid)
            if base is None:
                continue
            meta = dict(base["meta"])
            meta.update(chars_used=len(text), n_pieces=len(lines) - 1, pages=[page], truncated_primary=False,
                        primary_coverage=None, source="answers_database", db_table=int(t))
            packets[uid] = {"packet_id": sha256_text(DB_EVIDENCE_VERSION + text)[:16], "text": text, "meta": meta}
    return packets, pd.DataFrame(qual)
