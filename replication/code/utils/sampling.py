"""Corpus validation (duplicates, DBNs, school year, readability) and reproducible nested sampling."""
from __future__ import annotations

import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .common import now_iso, sha256_file, write_json

DBN_RE = re.compile(r"\b(\d{2}[KMQRX]\d{3})\b")
YEAR_RE = re.compile(r"\b(20\d{2})\s*[-–]\s*(20\d{2})\b")


def _inspect(path: Path) -> dict:
    import pymupdf

    rec = {"file_name": path.name, "original_path": str(path), "size_bytes": path.stat().st_size}
    try:
        rec["sha256"] = sha256_file(path)
    except Exception as e:
        rec.update(sha256=None, readable=False, read_error=f"hash: {e}")
        return rec
    try:
        doc = pymupdf.open(str(path))
        rec["page_count"] = doc.page_count
        first = doc[0].get_text() if doc.page_count else ""
        head = " ".join(doc[i].get_text() for i in range(min(3, doc.page_count)))
        rec["first_page_chars"] = len(first.strip())
        m = re.search(r"DBN[:\s|]*\s*(\d{2}[KMQRX]\d{3})", head) or DBN_RE.search(head)
        rec["dbn"] = m.group(1) if m else None
        y = YEAR_RE.search(first) or YEAR_RE.search(head)
        rec["school_year"] = f"{y.group(1)}-{y.group(2)}" if y else None
        nm = re.search(r"SCHOOL NAME\s*\n\s*(.+)", first)
        rec["school_name"] = nm.group(1).strip() if nm else None
        md = doc.metadata or {}
        rec["pdf_creation_date"] = md.get("creationDate")
        # sample text density across the document (scanned PDFs have ~no text)
        idx = sorted(set([0, doc.page_count // 4, doc.page_count // 2, max(0, doc.page_count - 1)]))
        rec["sampled_text_chars"] = int(sum(len(doc[i].get_text().strip()) for i in idx))
        rec["readable"] = rec["first_page_chars"] > 20 and rec["sampled_text_chars"] > 200
        rec["read_error"] = None if rec["readable"] else "little or no extractable text (possible scan)"
        doc.close()
    except Exception as e:
        rec.update(readable=False, read_error=f"open: {e}")
    m2 = re.search(r"cep_([KMQRX]\d{3})", path.name)
    rec["file_code"] = m2.group(1) if m2 else None
    return rec


def inventory_corpus(raw_dir: str | Path, expected_year: str = "2025-2026", workers: int = 8) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() == ".pdf" and not p.name.startswith("."))
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(_inspect, files))
    df = pd.DataFrame(recs)
    df["year_consistent"] = df["school_year"].eq(expected_year)
    df["dbn_matches_file_code"] = [bool(d and c and d[2:] == c) for d, c in zip(df["dbn"], df["file_code"])]
    return df


def resolve_eligibility(inv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the documented exclusion and one-CEP-per-DBN version rules. Returns (eligible, exclusion_log)."""
    log = []
    df = inv.copy()
    df["eligible"] = True
    df["exclusion_reason"] = ""

    def excl(mask, reason):
        idx = df.index[mask & df["eligible"]]
        df.loc[idx, "eligible"] = False
        df.loc[idx, "exclusion_reason"] = reason

    excl(~df["readable"].fillna(False).astype(bool), "unreadable_or_no_text")
    excl(df["dbn"].isna(), "dbn_not_found_on_cover")
    excl(~df["year_consistent"], "school_year_not_2025-2026")
    # exact duplicates: keep the first file name in sorted order
    dup = df[df["eligible"]].duplicated("sha256", keep="first")
    excl(df.index.isin(dup[dup].index), "exact_duplicate_of_earlier_file")
    # duplicate DBNs with different content: keep the most recent PDF creation date, then larger page count, then name
    elig = df[df["eligible"]].copy()
    multi = elig[elig.duplicated("dbn", keep=False)]
    for dbn, g in multi.groupby("dbn"):
        g = g.sort_values(["pdf_creation_date", "page_count", "file_name"], ascending=[False, False, True])
        keep = g.index[0]
        for i in g.index[1:]:
            df.loc[i, "eligible"] = False
            df.loc[i, "exclusion_reason"] = f"duplicate_dbn_superseded_by:{df.loc[keep, 'file_name']}"
        log.append({"dbn": dbn, "kept": df.loc[keep, "file_name"], "dropped": list(df.loc[g.index[1:], "file_name"]),
                    "rule": "latest PDF creationDate, then more pages, then file name"})
    excluded = df[~df["eligible"]][["file_name", "dbn", "school_year", "sha256", "exclusion_reason", "read_error"]]
    return df, excluded.assign(duplicate_resolution=str(log) if log else "")


def draw_nested_samples(elig: pd.DataFrame, sizes=(25, 50, 100), seed: int = 42) -> pd.DataFrame:
    """One random draw of max(sizes) from a stable DBN-sorted candidate list; nested prefixes form the smaller samples."""
    cand = elig[elig["eligible"]].sort_values(["dbn", "file_name"]).reset_index(drop=True)
    n = max(sizes)
    available = len(cand)
    k = min(n, available)
    rng = random.Random(seed)
    order = rng.sample(range(available), k)
    sel = cand.iloc[order].copy().reset_index(drop=True)
    sel.insert(0, "selection_order", range(1, k + 1))
    for s in sorted(sizes):
        sel[f"in_sample_{s:03d}"] = sel["selection_order"] <= s
    sel["seed"] = seed
    sel["candidate_count"] = available
    return sel


def copy_samples(sel: pd.DataFrame, samples_dir: str | Path, sizes=(25, 50, 100)) -> pd.DataFrame:
    samples_dir = Path(samples_dir)
    rows = []
    for s in sorted(sizes):
        d = samples_dir / f"sample_{s:03d}"
        d.mkdir(parents=True, exist_ok=True)
        used = set()
        for _, r in sel[sel[f"in_sample_{s:03d}"]].iterrows():
            name = r["file_name"]
            if name in used:  # collision guard (should not occur: names unique within the corpus)
                name = f"{r['dbn']}_{name}"
            used.add(name)
            dest = d / name
            if not dest.exists() or sha256_file(dest) != r["sha256"]:
                shutil.copy2(r["original_path"], dest)
            ok = sha256_file(dest) == r["sha256"]
            rows.append({"sample": f"sample_{s:03d}", "selection_order": r["selection_order"], "dbn": r["dbn"],
                         "copied_path": str(dest), "hash_verified": ok})
    return pd.DataFrame(rows)


def build_manifest(sel: pd.DataFrame, copies: pd.DataFrame, sizes=(25, 50, 100)) -> pd.DataFrame:
    wide = copies.pivot_table(index="dbn", columns="sample", values="copied_path", aggfunc="first")
    wide.columns = [f"copied_path_{c}" for c in wide.columns]
    man = sel.merge(wide, left_on="dbn", right_index=True, how="left")
    man["sample_membership"] = man.apply(lambda r: ",".join(str(s) for s in sorted(sizes) if r[f"in_sample_{s:03d}"]), axis=1)
    cols = ["selection_order", "dbn", "school_name", "school_year", "file_name", "original_path", "sha256", "page_count",
            "sample_membership"] + [f"in_sample_{s:03d}" for s in sorted(sizes)] + \
           [c for c in man.columns if c.startswith("copied_path_")] + ["seed", "candidate_count"]
    return man[cols]


def check_nested(man: pd.DataFrame, sizes=(25, 50, 100)) -> dict:
    s = sorted(sizes)
    sets = {k: set(man.loc[man[f"in_sample_{k:03d}"], "dbn"]) for k in s}
    res = {f"size_{k}": len(v) for k, v in sets.items()}
    res["nested"] = all(sets[a] <= sets[b] for a, b in zip(s, s[1:]))
    res["unique_dbn"] = man["dbn"].is_unique
    res["checked_at"] = now_iso()
    return res
