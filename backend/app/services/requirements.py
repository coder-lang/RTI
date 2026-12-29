"""Extract the mandatory, actionable requirements from guideline text."""
from __future__ import annotations

import re

from .llm import LLM

SYSTEM = "You are a policy compliance expert. You reply with a single JSON object only."

PROMPT = """Extract every mandatory, actionable requirement from the guideline excerpt below.

Rules:
- ONLY include requirements that use words like: shall, must, required, mandatory, should (if enforceable),
  or that prescribe a task/deliverable the submitting party has to carry out (e.g. "Task 5: ...").
- Each requirement must be one complete, self-contained sentence (resolve pronouns; keep the section/task reference).
- Ignore: table of contents, figures, examples, definitions, background, contact information.
- Do not invent requirements and do not merge unrelated ones.

Return JSON exactly like:
{{"requirements": [{{"text": "<requirement sentence>", "section": "<section or task number if visible, else empty>"}}]}}
If there are none, return {{"requirements": []}}.

Guideline excerpt (pages {first}-{last}):
{body}
"""


def group_pages(pages: list[str], max_chars: int = 7000) -> list[tuple[int, int, str]]:
    """Group consecutive pages into (first_page, last_page, text) chunks under max_chars."""
    groups: list[tuple[int, int, str]] = []
    cur: list[str] = []
    first = 1
    size = 0
    for i, text in enumerate(pages, start=1):
        if cur and size + len(text) > max_chars:
            groups.append((first, i - 1, "\n\n".join(cur)))
            cur, size, first = [], 0, i
        cur.append(text)
        size += len(text)
    if cur:
        groups.append((first, len(pages), "\n\n".join(cur)))
    return groups


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def extract_requirements(llm: LLM, pages: list[str]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for first, last, body in group_pages(pages):
        if not body.strip():
            continue
        data = llm.json_chat(SYSTEM, PROMPT.format(first=first, last=last, body=body), max_tokens=3000)
        for item in data.get("requirements", []):
            text = (item.get("text") if isinstance(item, dict) else str(item) or "").strip()
            if len(text) < 15:
                continue
            key = _norm(text)
            if key in seen:
                continue
            seen.add(key)
            section = (item.get("section") or "").strip() if isinstance(item, dict) else ""
            out.append({"id": f"R{len(out) + 1}", "text": text, "section": section})
    return out
