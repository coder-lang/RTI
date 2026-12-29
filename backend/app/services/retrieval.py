"""Small dependency-free BM25 index used to pick the passages relevant to a requirement."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_STOP = set(
    "a an and are as at be been by for from has have in is it its of on or shall should must "
    "that the their this to was were will with which who any all each such than then also may "
    "can not no into per etc ie eg".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    page: int          # 1-based
    text: str


def chunk_pages(pages: list[str], size: int = 1200, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, text in enumerate(pages, start=1):
        text = text.strip()
        if not text:
            continue
        if len(text) <= size:
            chunks.append(Chunk(i, text))
            continue
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):  # prefer to break on a paragraph / sentence / space
                cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end), text.rfind(" ", start, end))
                if cut > start + size // 2:
                    end = cut + 1
            chunks.append(Chunk(i, text[start:end].strip()))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int) -> list[Chunk]:
        q = set(tokenize(query))
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1))
                s += self._idf[t] * f * (self.k1 + 1) / denom
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [self.chunks[i] for _, i in scored[:top_k]]


def build_context(chunks: list[Chunk], max_chars: int) -> str:
    """Join chunks grouped by page, in page order, labelled `[Page N]`, within a char budget."""
    out: list[str] = []
    used = 0
    for c in sorted(chunks, key=lambda c: c.page):
        piece = f"[Page {c.page}]\n{c.text}\n"
        if used + len(piece) > max_chars and out:
            break
        out.append(piece)
        used += len(piece)
    return "\n".join(out)
