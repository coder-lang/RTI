"""Deterministic grounding check: every sentence of a draft must be backed by a verbatim quote from a source.

The model writes the reply as sentences, each with the id of a source and a quote copied from it. Here we check
(1) the quote really occurs in that source and (2) the sentence is largely made of what the quote says.
Sentences failing either test are dropped, so an invented claim cannot reach the letter.
"""
from __future__ import annotations

import re
import unicodedata

_SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"'“”‘’\-–—/|•]+")
_STOP = set("a an and are as at be by for from has have in is it its of on or shall should that the their this to was "
            "were will with which any all each such than then also may can not no into per etc ie eg".split())
_URL = re.compile(r"https?://\S+")
PLACEHOLDER = "[●]"
MIN_QUOTE_TOKENS = 4
MIN_OVERLAP = 0.6


def tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower()
    return [x for x in _SPLIT.split(_URL.sub(" ", t)) if x]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in _STOP]


def squash(text: str) -> str:
    """Letters and digits only, lower-cased: immune to stray spaces, hyphenation and line wraps in OCR/PDF text."""
    t = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in t if ch.isalnum() or "\u0900" <= ch <= "\u097f")


def _contains(haystack: str, needle: str) -> bool:
    return bool(needle) and needle in haystack


def check_sentence(text: str, source: str, quote: str, sources: dict[str, str]) -> tuple[bool, str]:
    """(ok, reason). `sources` maps a source id (e.g. 'RTI-1', 'Excel #7') to its full text."""
    if PLACEHOLDER in text:
        return True, ""                                   # a blank for the CPIO makes no factual claim
    q = tokens(quote)
    if len(q) < MIN_QUOTE_TOKENS:
        return False, "no verifiable quote"
    key = next((k for k in sources if k.lower() == source.strip().lower()), None)
    pool = [sources[key]] if key else list(sources.values())
    needle = squash(quote)
    if not any(_contains(squash(s), needle) for s in pool):
        return False, "quote not found in the cited source"
    s_tok = content_tokens(text)
    if not s_tok:
        return True, ""
    qset = set(content_tokens(quote))
    overlap = sum(1 for t in s_tok if t in qset) / len(s_tok)
    if overlap < MIN_OVERLAP:
        return False, "sentence goes beyond the quoted source"
    return True, ""


def ground(sentences: list[dict], sources: dict[str, str], allowed_links: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Returns (kept sentence texts, dropped 'sentence — reason' notes).

    If `allowed_links` is given, a kept sentence that omits the link its source sentence carries gets it re-attached
    (only when that link is on the approved list)."""
    kept, dropped = [], []
    canon = {re.sub(r"^https?://(www\.)?", "", u).rstrip("/").lower(): u for u in (allowed_links or ())}
    for s in sentences:
        text = str(s.get("text", "")).strip()
        if not text:
            continue
        source, quote = str(s.get("source", "")), str(s.get("quote", ""))
        ok, why = check_sentence(text, source, quote, sources)
        if not ok:
            dropped.append(f"{text} — {why}")
            continue
        if allowed_links and PLACEHOLDER not in text:
            key = next((k for k in sources if k.lower() == source.strip().lower()), None)
            links = [canon[n] for n in (re.sub(r"^https?://(www\.)?", "", u).rstrip("/").lower() for u in source_links(quote, sources[key]))
                     if n in canon] if key else []
            text = attach_links(text, links)
        kept.append(text)
    return kept, dropped


def source_links(quote: str, source_text: str) -> list[str]:
    """Links printed in the source sentence (or the one right after it, for "...at url:" style) that the quote comes from."""
    t = re.sub(r"(https?://\S*[-/_])\s*\n\s*", r"\1", unicodedata.normalize("NFKC", source_text))
    t = re.sub(r"\s*\n\s*", " ", t)
    segs = re.split(r"(?<=[.;])\s+(?=[A-Z0-9\"“(])", t)
    # a quote may span several source sentences; the link sits with the last one
    pieces = [x for x in re.split(r"(?<=[.;])\s+(?=[A-Z0-9\"“(])", quote.strip()) if len(tokens(x)) >= 3]
    needle = squash(pieces[-1] if pieces else quote)
    for i, seg in enumerate(segs):
        if needle and needle in squash(seg):
            window = seg + (" " + segs[i + 1] if i + 1 < len(segs) and re.search(r"(url|at|website|link)[\s\-:]*$", seg, re.I) else "")
            return [u.rstrip(".,;:)") for u in _URL.findall(window)]
    return []


def attach_links(text: str, links: list[str]) -> str:
    """Add the source's link to a sentence that dropped it."""
    if not links or _URL.search(text):
        return text
    return text.rstrip(" .") + " at " + links[0]
