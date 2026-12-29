"""Reuse TRAI's own reply, word for word, when a new application is (almost) identical to one TRAI already answered.

Only the *information sought* text is compared (not names, dates or registration numbers). A match needs a very high
word-overlap, so a different or partial question never gets someone else's answer."""
from __future__ import annotations

import re

from . import rti_text as T

THRESHOLD = 0.85          # words shared / all words, both ways
CONTAINED = 0.90          # a trimmed or lightly re-typed copy: nearly all its words are in the past application...
COVERAGE = 0.60           # ...and it still carries most of that application's words
MIN_WORDS = 8
_END = re.compile(r"\n\s*2\.[\s\u2003]*The Appellate Authority", re.I)
_RANGE = re.compile(r"(?m)^(\d+)\s*(to|&)\s*\n\s*(\d+)\s*\.\s*$")
_LABEL = re.compile(r"(?m)^\s*(\d+(?:\s*(?:to|&)\s*\d+)?)\s*\.\s*$")
_LIST_ITEM = re.compile(r"^(?:[a-d]\)|(?:i|ii|iii|iv|v)\.)\s")
_URL = re.compile(r"https?://[^\s]+")
_FOOTER = re.compile(r"\s*RT-2/\S+\s+I/\d+/\d{4}|\s*Contd\.?\s*on\s+next\s+page\s*(?:\d+\.?)?|\s*::\s*\d+\s*::")   # page furniture of TRAI's PDF


def info_sought(text: str) -> str:
    """The 'Information Sought' part of a portal print-out, or the whole text for pasted questions."""
    t = T.fix_ligatures(text)
    m = re.search(r"Information\s+Sought\s*:?", t, re.I)
    if m:
        t = t[m.end():]
    t = re.split(r"Original RTI Text|Print\s+Save\s+Close", t, flags=re.I)[0]
    return t


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similarity(a: str, b: str) -> float:
    """1.0 = same words. A copy that is shortened or lightly edited still scores high (see CONTAINED / COVERAGE)."""
    wa, wb = _words(info_sought(a)), _words(info_sought(b))
    if len(wa) < MIN_WORDS or len(wb) < MIN_WORDS:
        return 0.0
    common = len(wa & wb)
    jaccard = common / len(wa | wb)
    if common / len(wa) >= CONTAINED and common / len(wb) >= COVERAGE:
        return max(jaccard, THRESHOLD)
    return jaccard


def find_match(precedents: list[dict], text: str, exclude: set[str] | None = None) -> dict | None:
    best, score = None, 0.0
    for p in precedents:
        if p["id"] in (exclude or set()) or p.get("language") != "en" or not p.get("request_text"):
            continue
        s = similarity(text, p["request_text"])
        if s > score:
            best, score = p, s
    return best if best and score >= THRESHOLD else None


def _join(lines: list[str]) -> str:
    out: list[str] = []
    for ln in (x.strip() for x in lines):
        if not ln:
            continue
        if not out or _LIST_ITEM.match(ln):
            out.append(ln)
        elif re.search(r"https?://\S*[-/_]$", out[-1]):      # a link wrapped mid-way
            out[-1] += ln
        else:
            out[-1] += " " + ln
    return "\n".join(out)


def segments(reply_body: str) -> list[tuple[str, str]]:
    """[(row label such as '1 to 3' or '4', reply text)] in TRAI's own order, without the Appellate paragraph."""
    body = _FOOTER.sub("", T.fix_ligatures(reply_body).replace("\u2003", " "))
    m = _END.search(body)
    if m:
        body = body[:m.start()]
    body = _RANGE.sub(lambda x: f"{x.group(1)} {x.group(2)} {x.group(3)}.", body)
    marks = list(_LABEL.finditer(body))
    if not marks:
        return [("1", _join(body.splitlines()))] if body.strip() else []
    out = []
    for i, mk in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.append((re.sub(r"\s+", " ", mk.group(1)).strip(), _join(body[mk.end():end].splitlines())))
    return [(l, t) for l, t in out if t]


def repair_urls(text: str, approved: set[str]) -> str:
    """A link the PDF itself printed wrongly (a dropped '/') is swapped for the approved link with the same characters."""
    flat = {re.sub(r"[^a-z0-9]", "", u.lower()): u for u in approved}

    def fix(m: re.Match) -> str:
        raw = m.group(0)
        core = T.clean_url(raw)
        tail = raw[len(core):] if raw.startswith(core) else ""
        if core in approved:
            return core + tail
        return flat.get(re.sub(r"[^a-z0-9]", "", core.lower()), core) + tail
    return _URL.sub(fix, text)


def _numbers(label: str) -> list[str]:
    n = re.findall(r"\d+", label)
    if len(n) == 2 and "to" in label:
        return [str(i) for i in range(int(n[0]), int(n[1]) + 1)]
    return n


def build_items(prec: dict, questions: list[dict], approved: set[str]) -> list[dict]:
    by_no = {re.sub(r"\D", "", str(q.get("no", ""))): str(q.get("text", "")).strip() for q in questions}
    items = []
    for label, text in segments(prec["reply_body"]):
        text = repair_urls(text, approved)
        qs = [by_no[n] for n in _numbers(label) if by_no.get(n)]
        reply_urls = [u for u in dict.fromkeys(T.extract_urls(text)) if u in approved]
        items.append({
            "no": label, "question": "\n".join(qs) or f"Question(s) {label}", "reply": text, "original_reply": text,
            "sources": [prec["id"]], "urls": reply_urls, "confidence": "high", "support": "direct", "needs_input": False,
            "note": f"Word-for-word the reply TRAI gave to the same application ({prec['id']}).", "warnings": [],
            "edited": False, "unfilled": 0, "exact": True, "similar": [{"id": prec["id"], "theme": prec.get("theme", "")}]})
    return items
