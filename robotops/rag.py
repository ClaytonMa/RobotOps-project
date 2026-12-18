"""Documentation retrieval (the "R" in RAG).

Markdown manuals are split into section chunks at headings and indexed with
BM25. It's dependency-free, deterministic and fast; for a manual of this size
lexical retrieval works well because troubleshooting queries are full of exact
technical terms (error codes, signal names, part numbers).

Drop extra ``.md`` / ``.txt`` files into the docs folder (or set
``ROBOTOPS_DOCS_DIR``) and they are indexed automatically.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCS_DIR = Path(__file__).parent / "data" / "docs"

_STOP = set(
    "a an and are as at be by can for from has have if in into is it its of on or that the then this to was "
    "were will with not no than which when while after before above below more most only per any all each "
    "also may must should under over use used using".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        # also index the parts of compound tokens: e-therm-201 -> e, therm, 201; motor_temp_c -> motor, temp
        if any(c in tok for c in "-_."):
            out += [p for p in re.split(r"[-_.]", tok) if p and p not in _STOP and len(p) > 1]
    return out


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    section: str
    text: str

    def to_dict(self, max_chars: int | None = None) -> dict:
        text = self.text if max_chars is None or len(self.text) <= max_chars else self.text[:max_chars] + " ..."
        return {"id": self.id, "doc": self.doc, "title": self.title, "section": self.section, "text": text}


def _chunk_markdown(doc: str, text: str) -> list[Chunk]:
    title = doc
    chunks: list[Chunk] = []
    section, buf = "Introduction", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
            chunks.append(Chunk(f"{doc}#{slug}", doc, title, section, body))

    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            flush()
            section, buf = line[3:].strip(), []
            continue
        buf.append(line)
    flush()
    return chunks


class DocIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # title and section headings are weighted by repeating them
        self.tfs = [Counter(tokenize(f"{c.title} {c.section} {c.section} {c.text}")) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / len(self.lens) if self.lens else 1.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_dir(cls, *dirs: str | Path) -> "DocIndex":
        dirs = dirs or tuple(
            d for d in (DEFAULT_DOCS_DIR, os.environ.get("ROBOTOPS_DOCS_DIR")) if d
        )
        chunks: list[Chunk] = []
        for d in dirs:
            for path in sorted(Path(d).glob("*")):
                if path.suffix.lower() in (".md", ".txt"):
                    chunks += _chunk_markdown(path.stem, path.read_text(encoding="utf-8"))
        return cls(chunks)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.chunks[i], round(s, 3)) for s, i in scores[:top_k]]

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)

    def list_docs(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self.chunks:
            seen.setdefault(c.doc, {"doc": c.doc, "title": c.title, "sections": []})["sections"].append(c.section)
        return list(seen.values())
