"""Shared helpers: hashing, atomic writes, JSONL persistence, logging, text normalisation."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def hash_obj(obj: Any, n: int | None = None) -> str:
    h = sha256_text(stable_json(obj))
    return h[:n] if n else h


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent, default=str) + "\n")


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file, skipping a possibly torn final line (interrupted write)."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def iter_jsonl_dir(directory: str | Path, pattern: str = "*.jsonl") -> Iterable[dict]:
    for p in sorted(Path(directory).glob(pattern)):
        yield from read_jsonl(p)


class JsonlWriter:
    """Single-writer thread. Workers put (path, record) on a queue; one thread appends + fsyncs.

    This prevents interleaved/corrupted lines when several model workers finish at once.
    """

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._handles: dict[str, Any] = {}
        self.t = threading.Thread(target=self._run, daemon=True, name="jsonl-writer")
        self.errors: list[str] = []
        self.t.start()

    def put(self, path: str | Path, record: dict) -> None:
        self.q.put((str(path), record))

    def _handle(self, path: str):
        h = self._handles.get(path)
        if h is None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            h = open(path, "a", encoding="utf-8")
            self._handles[path] = h
        return h

    def _run(self):
        while not (self._stop.is_set() and self.q.empty()):
            try:
                path, rec = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                h = self._handle(path)
                h.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                h.flush()
                os.fsync(h.fileno())
            except Exception as e:  # pragma: no cover - logged for diagnosis
                self.errors.append(f"{path}: {e}")
            finally:
                self.q.task_done()

    def flush(self):
        self.q.join()

    def close(self):
        self.q.join()
        self._stop.set()
        self.t.join(timeout=5)
        for h in self._handles.values():
            try:
                h.close()
            except Exception:
                pass
        self._handles.clear()


class Logger:
    """Tiny append-only text logger used by long-running stages (also echoes to stdout)."""

    def __init__(self, path: str | Path, echo: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._lock = threading.Lock()

    def __call__(self, *parts: Any) -> None:
        msg = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] " + " ".join(str(p) for p in parts)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if self.echo:
                print(msg, flush=True)


# ---------------------------------------------------------------- text normalisation
_QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"',
           "„": '"', "′": "'", "″": '"', "«": '"', "»": '"'}
_DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-"}
_MARKER_RE = re.compile(r"⟦[^⟧]{0,60}⟧")  # structural column labels ⟦...⟧ inserted by extraction


def normalize_for_match(s: str) -> str:
    """Conservative normalisation for quotation matching.

    Only removes differences caused by line wrapping, whitespace, Unicode punctuation variants,
    case, structural column markers added by our extractor, and soft hyphenation at line ends.
    Words, numbers and their order are never altered.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _MARKER_RE.sub(" ", s)
    s = "".join(_QUOTES.get(c, _DASHES.get(c, c)) for c in s)
    s = s.replace(" ", " ").replace("­", "")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1-\2", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$])\s*", r"\1", s)
    return s.strip().lower()


def strip_outer_quotes(s: str) -> str:
    s = (s or "").strip()
    while len(s) >= 2 and s[0] in "\"'“‘" and s[-1] in "\"'”’":
        s = s[1:-1].strip()
    s = s.strip(" .…")
    s = re.sub(r"^(\.\.\.|…)\s*|\s*(\.\.\.|…)$", "", s)
    return s.strip()


def redact_pii(s: str) -> str:
    """Mask e-mail addresses and phone numbers in shareable outputs (CEPs list staff contact info)."""
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b", "[email]", s)
    s = re.sub(r"(?<!\d)\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)", "[phone]", s)
    return s


class Timer:
    def __init__(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0
