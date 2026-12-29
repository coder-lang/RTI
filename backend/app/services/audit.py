"""Audit one requirement against the submitted document."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .llm import LLM
from .retrieval import BM25Index, Chunk, build_context

SYSTEM = "You are a strict, evidence-based compliance auditor. You reply with a single JSON object only."

PROMPT = """Decide whether the requirement below is satisfied by the submitted document excerpts.

Requirement: "{req}"

Submitted document excerpts (each labelled with its page):
{context}

Judge ONLY from the excerpts. Use:
- "satisfied"      : the document clearly addresses the requirement.
- "partial"        : addressed only in part, or vaguely, or key elements are missing.
- "not_satisfied"  : no evidence in the excerpts.

Return JSON exactly like:
{{"status": "satisfied|partial|not_satisfied",
  "evidence": "<short verbatim quote (max 250 chars) from the excerpts, or empty>",
  "pages": [<page numbers where the evidence is, empty if none>],
  "reason": "<one or two sentences explaining the verdict>"}}
"""

VALID = {"satisfied", "partial", "not_satisfied"}


@dataclass
class Finding:
    id: str
    requirement: str
    section: str = ""
    status: str = "error"          # satisfied | partial | not_satisfied | error
    evidence: str = ""
    pages: list[int] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def normalise_status(raw: object) -> str:
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in VALID:
        return s
    if "not" in s:
        return "not_satisfied"
    if "partial" in s:
        return "partial"
    if "satisf" in s:
        return "satisfied"
    return "error"


class Auditor:
    def __init__(self, llm: LLM, pages: list[str], full_context_chars: int, top_k: int, max_chars: int):
        self.llm = llm
        self.top_k, self.max_chars = top_k, max_chars
        total = sum(len(p) for p in pages)
        self._whole: str | None = None
        self._index: BM25Index | None = None
        chunks_all = [Chunk(i, t) for i, t in enumerate(pages, 1) if t.strip()]
        if total <= full_context_chars:
            self._whole = build_context(chunks_all, full_context_chars)
        else:
            from .retrieval import chunk_pages
            self._index = BM25Index(chunk_pages(pages))
        self.n_pages = len(pages)

    def context_for(self, requirement: str) -> str:
        if self._whole is not None:
            return self._whole
        assert self._index is not None
        hits = self._index.search(requirement, self.top_k)
        return build_context(hits, self.max_chars) if hits else "(no relevant passages found)"

    def audit(self, req: dict) -> Finding:
        f = Finding(id=req["id"], requirement=req["text"], section=req.get("section", ""))
        try:
            data = self.llm.json_chat(
                SYSTEM, PROMPT.format(req=req["text"], context=self.context_for(req["text"])), max_tokens=600
            )
            f.status = normalise_status(data.get("status"))
            f.evidence = str(data.get("evidence") or "")[:400]
            f.reason = str(data.get("reason") or "")[:600]
            f.pages = sorted({int(p) for p in data.get("pages") or [] if str(p).isdigit() and 1 <= int(p) <= self.n_pages})
            if f.status == "not_satisfied":
                f.pages, f.evidence = [], ""
        except Exception as e:  # keep the run going; flag for manual review
            f.status, f.reason = "error", f"Automated check failed: {type(e).__name__}"
        return f


def summarise(findings: list[dict]) -> dict:
    n = len(findings)
    c = {k: sum(1 for f in findings if f["status"] == k) for k in ("satisfied", "partial", "not_satisfied", "error")}
    scored = n - c["error"]
    score = round(100 * (c["satisfied"] + 0.5 * c["partial"]) / scored) if scored else 0
    return {"total": n, **c, "score": score}
