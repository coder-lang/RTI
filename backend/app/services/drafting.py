"""Draft a reply to a new RTI application from past TRAI replies and the approved URL list."""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from . import rti_text as T
from .textutil import clean_text
from .grounding import ground
from .kb import KnowledgeBase
from .llm import LLM
from .ocr import configure as configure_ocr, ocr_png
from .pdf import PdfError
from .urlcheck import UrlStatus
from . import verbatim

log = logging.getLogger("rti.draft")
ACTIVE = {"queued", "reading", "drafting"}
NEEDS_INPUT_MARK = "[●]"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ prompts
PARSE_SYSTEM = "You analyse RTI (Right to Information) applications. You reply with a single JSON object only."
PARSE_PROMPT = """Below is the text of an RTI application received by TRAI (it may include a portal header page,
OCR noise and attachments). List every separate item of information the applicant asks for.

Rules:
- Keep the applicant's own numbering ("1", "2(a)", "Q3"...). If none, number 1, 2, 3...
- One entry per question; do not merge unrelated questions; do not invent questions.
- Copy the question text faithfully (may be shortened if very long).
- Ignore addresses, fee/payment details, personal identifiers and boilerplate.
- "language" = the language of the application body: "en" or "hi".

Return JSON: {{"language": "en|hi", "questions": [{{"no": "1", "text": "..."}}], "topic": "<one line>"}}

APPLICATION TEXT:
{text}"""

DRAFT_SYSTEM = ("You are a Central Public Information Officer's (CPIO) drafting assistant at TRAI. "
                "You draft RTI replies strictly from past TRAI replies. You reply with a single JSON object only.")
DRAFT_PROMPT = """Draft TRAI's reply to ONE question of a new RTI application.

QUESTION {no}: {question}
(Application topic: {topic})

=== SUMMARY TABLE OF PAST RTI CASES (theme | TRAI's response | URLs TRAI shared) ===
{table}

=== MOST SIMILAR PAST REPLIES (full text) ===
{precedents}

=== APPROVED URLS (the ONLY links you may include; copy exactly) ===
{urls}

RULES
1. Base the reply ONLY on the past replies / table above. Reuse TRAI's established wording and legal references
   exactly as written there (do not rename regulations or paraphrase their titles).
   Answer ONLY the question asked, in 1-3 short sentences or one short paragraph, like TRAI's own replies do:
   - Do NOT number or list anything, and do NOT copy the reply to other questions that appear in a past reply.
   - Do NOT include the Appellate Authority paragraph (it is added to the letter automatically).
   - Do NOT add the complaint-redressal / TCCRR paragraph unless THIS question is about a complaint or grievance.
   - Do NOT add regulations, links, explanations or background that the matching past reply did not give for this subject.
   - Do NOT state anything about what TRAI does or does not do (e.g. "does not provide copies on request",
     "not maintained in consolidated form") unless a past reply says exactly that about the same subject.
2. First decide "support":
   - "direct"    : a past reply / table row answers the SAME kind of question (same subject), so you can adapt it.
   - "analogous" : sources cover a related subject only; the position may carry over but needs the CPIO's check.
   - "none"      : nothing in the sources covers this subject.
3. If support is "none": do NOT guess and do NOT say that the information is "not available with TRAI" or "not held by
   TRAI" (that would be a factual claim you cannot support - TRAI may well hold it). Instead write exactly:
   "{ph} CPIO to provide the information on: <the question in a few words>" and set needs_officer_input to true.
4. NEVER invent facts, numbers, dates, names, regulation numbers or URLs. Where a specific fact, date or number is
   needed and is not in the sources, write {ph} so the CPIO can fill it in, and set needs_officer_input to true.
5. If the source sentence you rely on contains a link, your sentence MUST contain that same link (copied exactly).
   Include a URL only if it is in the APPROVED URLS list and the matching past replies / table row shared it for the
   same subject. Never shorten or alter one.
6. If the question asks for a specific number, count, amount, date range, list, or copies of documents and NO source
   gives that figure/document, support can be at most "analogous": answer only what the sources do say about where
   such information is published, and write {ph} for the missing figure; set needs_officer_input to true. Never
   deflect with claims about who "maintains" the data unless a source says so.
   When a past reply says "The information sought is not available with TRAI" for the same kind of request, say exactly that.
   Standard positions you MAY use when the question fits them, exactly as in the past replies: information not held by
   TRAI / held by DoT or another authority (Section 6(3) transfer); interrogative or creating-information questions
   (outside Section 2(f)); individual complaints (TRAI Act, 1997 / TCCRR 2012 ladder).
7. Write in {language_name}. Formal government style, concise, no greetings, no signature.
8. "sources" = ids of the past replies (e.g. "RTI-7") and/or "Excel #N" rows you actually relied on (empty if none).

Return JSON exactly like (write the reply as separate sentences; EVERY sentence needs a source and a verbatim quote):
{{"support": "direct|analogous|none",
  "sentences": [{{"text": "<one sentence of the reply>", "source": "RTI-7 or Excel #7", "quote": "<6+ words copied VERBATIM from that source that support this sentence>"}}],
  "needs_officer_input": true|false, "note": "<one line for the CPIO, may be empty>"}}
A sentence you cannot support with a verbatim quote must NOT be written. A sentence that only holds a blank for the CPIO
(containing {ph}) needs no quote. Links go inside sentences exactly as in the source."""

LANG_NAME = {"en": "English", "hi": "Hindi (Devanagari)"}


# ------------------------------------------------------------------ pure helpers
def _norm_url(u: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", T.clean_url(u)).rstrip("/").lower()


def url_guard(reply: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Keep only approved links. A link that differs from an approved one only by http/https, www or a
    trailing slash is replaced by the approved (verified) form; anything else is removed."""
    canon = {_norm_url(a): a for a in allowed}
    removed: list[str] = []

    def sub(m: re.Match) -> str:
        raw = m.group(0)
        u = T.clean_url(raw)
        hit = canon.get(_norm_url(u))
        if hit:
            return hit + raw[len(u):] if raw.startswith(u) else hit
        removed.append(u)
        return "[link removed — not on the approved list]"
    return re.sub(r"https?://[^\s<>\"“”]+", sub, reply), removed


_APPELLATE_TXT = re.compile(r"(?:\d+\.\s*)?(?:The Appellate Authority in TRAI|सूचना का अ\S+ अ\S+,?\s*2005\s*क\S*\s*धारा\s*19).*?(?:110029|110 029)\s*[।.]?", re.S)


def strip_boilerplate(reply: str) -> str:
    """Remove the Appellate paragraph and stray list numbering that models tend to copy from past replies."""
    reply = _APPELLATE_TXT.sub("", reply)
    reply = re.sub(r"(?m)^\s*\d+\.\s+", "", reply)
    return re.sub(r"\n{3,}", "\n\n", reply).strip()


def build_table(kb: KnowledgeBase, url_ok) -> str:
    lines = []
    for r in kb.excel:
        urls = " ".join(u for u in r["urls"] if url_ok(u)) or "—"
        lines.append(f"#{r['row']} | {r['theme']} | {r['response']} | {urls}")
    return "\n".join(lines)


def format_precedents(precs: list[dict]) -> str:
    out = []
    for p in precs:
        ask = re.sub(r"\s+", " ", p["request_text"])[:900] or "(request not included)"
        out.append(f"--- {p['id']} (theme: {p.get('theme') or 'n/a'}) ---\nApplicant asked: {ask}\nTRAI replied:\n{p['reply_body'][:3500]}")
    return "\n\n".join(out)


# ------------------------------------------------------------------ manager
class DraftManager:
    def __init__(self, settings: Settings, llm: LLM | None, kb: KnowledgeBase, urls: UrlStatus):
        self.s, self.llm, self.kb, self.urls = settings, llm, kb, urls
        self.root = settings.data_dir / "drafts"
        self.root.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=settings.max_parallel_analyses, thread_name_prefix="draft")
        self._wlock = threading.Lock()
        for d in self.root.iterdir():
            st = self._read(d.name)
            if st and st["status"] in ACTIVE:
                st.update(status="interrupted", stage="Interrupted by a server restart")
                self._write(st)

    # -- persistence
    def _dir(self, did: str) -> Path:
        return self.root / did

    def _write(self, st: dict) -> None:
        d = self._dir(st["id"])
        with self._wlock:
            tmp = d / "state.json.tmp"
            tmp.write_text(json.dumps(st, ensure_ascii=False))
            tmp.replace(d / "state.json")

    def _read(self, did: str) -> dict | None:
        try:
            return json.loads((self._dir(did) / "state.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError, NotADirectoryError):
            return None

    # -- API
    def create(self, filename: str, data: bytes, reply_language: str = "auto", exclude: list[str] | None = None,
               text: str | None = None) -> dict:
        did = uuid.uuid4().hex[:12]
        self._dir(did).mkdir(parents=True)
        if text is not None:
            (self._dir(did) / "upload.txt").write_text(text, encoding="utf-8")
            filename, data = "Pasted text", text.encode("utf-8")
        else:
            (self._dir(did) / "upload.pdf").write_bytes(data)
        st = {"id": did, "filename": filename, "size_bytes": len(data), "created_at": _now(), "status": "queued",
              "stage": "Queued", "progress": {"done": 0, "total": 0}, "reply_language_choice": reply_language,
              "reply_language": "en", "app_language": "en", "meta": {}, "topic": "", "pages": 0, "warnings": [],
              "items": [], "appellate": "", "letter": {}, "error": "", "exclude_precedents": exclude or []}
        self._write(st)
        self._pool.submit(self._run, did)
        return st

    def get(self, did: str) -> dict | None:
        return self._read(did) if did.isalnum() else None

    def list(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            st = self._read(d.name)
            if st:
                out.append({k: st[k] for k in ("id", "filename", "created_at", "status", "topic")} |
                           {"questions": len(st["items"]), "reg_no": st["meta"].get("reg_no", "")})
        return sorted(out, key=lambda x: x["created_at"], reverse=True)

    def delete(self, did: str) -> bool:
        st = self.get(did)
        if not st or st["status"] in ACTIVE:
            return False
        import shutil
        shutil.rmtree(self._dir(did), ignore_errors=True)
        return True

    def retry(self, did: str) -> dict | None:
        st = self.get(did)
        if not st or st["status"] in ACTIVE:
            return None
        st.update(status="queued", stage="Queued", error="", items=[], warnings=[], progress={"done": 0, "total": 0})
        self._write(st)
        self._pool.submit(self._run, did)
        return st

    def edit(self, did: str, items: dict[str, str] | None, letter: dict | None) -> dict | None:
        st = self.get(did)
        if not st or st["status"] != "completed":
            return None
        for it in st["items"]:
            new = (items or {}).get(str(it["no"]))
            if new is not None and new != it["reply"]:
                it["reply"], it["edited"] = new, True
                it["unfilled"] = it["reply"].count(NEEDS_INPUT_MARK)
        if letter:
            allowed = {"file_no", "date", "applicant", "cpio_name", "reg_no", "app_date", "offline"}
            st["letter"] = {**st.get("letter", {}), **{k: str(v)[:400] for k, v in letter.items() if k in allowed}}
        self._write(st)
        return st

    # -- worker
    def _url_ok(self, u: str) -> bool:
        return not self.urls.known_broken(u)

    def _run(self, did: str) -> None:
        st = self._read(did)
        if not st:
            return
        try:
            if self.llm is None:
                raise RuntimeError("The AI service is not configured on the server.")
            st.update(status="reading", stage="Preparing the reference library…")
            self._write(st)
            if not self.kb.wait_ready(600):
                raise RuntimeError(f"Reference library is not available: {self.kb.error or 'timed out'}")

            st.update(stage="Reading the application…")
            self._write(st)
            try:
                configure_ocr(self.s.tesseract_home)
                ocr = ocr_png
            except Exception:
                ocr = None
            txt_file = self._dir(did) / "upload.txt"
            if txt_file.exists():                       # pasted text instead of a PDF
                pages = [clean_text(txt_file.read_text(encoding="utf-8"))]
            else:
                pages = T.read_pages(self._dir(did) / "upload.pdf", ocr, dpi=self.s.ocr_dpi)
            text = "\n".join(pages).strip()
            if len(text) < 40:
                raise PdfError("No readable text was found in this PDF (it may be a blank or very poor-quality scan).")
            meta = T.parse_request_meta(text)
            parsed = self.llm.json_chat(PARSE_SYSTEM, PARSE_PROMPT.format(text=text[:30000]), 3000)
            questions = [q for q in (parsed.get("questions") or []) if isinstance(q, dict) and str(q.get("text", "")).strip()][:40]
            if not questions:
                raise ValueError("No information requests could be identified in this application.")
            app_lang = parsed.get("language") if parsed.get("language") in ("en", "hi") else T.detect_language(text)
            choice = st["reply_language_choice"]
            reply_lang = app_lang if choice == "auto" else choice
            warnings = []
            if sum(1 for p in pages if not p.strip()):
                warnings.append("Some pages had no readable text and were skipped.")
            if meta.get("life_liberty"):
                warnings.append("The application is marked as concerning life or liberty of a person — the 48-hour timeline applies.")
            st.update(meta=meta, topic=str(parsed.get("topic", ""))[:200], app_language=app_lang, reply_language=reply_lang,
                      pages=len(pages), warnings=warnings, status="drafting", stage="Drafting replies…",
                      progress={"done": 0, "total": len(questions)},
                      appellate=self.kb.latest_appellate(reply_lang))
            self._write(st)

            allowed = {a["url"] for a in self.kb.approved_urls() if self._url_ok(a["url"])}
            table = build_table(self.kb, self._url_ok)
            done: dict[int, dict] = {}

            match = verbatim.find_match(self.kb.precedents, text, set(st.get("exclude_precedents", [])))
            if match:                                   # TRAI already answered this very application: reuse its reply as is
                items = verbatim.build_items(match, questions, allowed)
                if items:
                    st.update(items=items, progress={"done": len(items), "total": len(items)}, exact_match=match["id"],
                              status="completed", stage="Completed", completed_at=_now())
                    self._write(st)
                    return

            def one(idx_q):
                idx, q = idx_q
                return idx, self._draft_one(str(q.get("no") or idx + 1), str(q["text"]), st["topic"], reply_lang, table, allowed,
                                            exclude=set(st.get("exclude_precedents", [])))
            with ThreadPoolExecutor(max_workers=self.s.audit_workers) as ex:
                for idx, item in ex.map(one, list(enumerate(questions))):
                    done[idx] = item
                    st["items"] = [done[i] for i in sorted(done)]
                    st["progress"]["done"] = len(done)
                    self._write(st)
            st.update(status="completed", stage="Completed", completed_at=_now())
            self._write(st)
        except PdfError as e:
            st.update(status="failed", stage="Failed", error=str(e))
            self._write(st)
        except Exception as e:
            log.exception("draft %s failed", did)
            st.update(status="failed", stage="Failed", error=f"{type(e).__name__}: {e}")
            self._write(st)

    def _draft_one(self, no: str, question: str, topic: str, lang: str, table: str, allowed: set[str], exclude: set[str]) -> dict:
        precs = self.kb.search(question, 3, exclude=exclude)
        item = {"no": no, "question": question, "reply": "", "original_reply": "", "sources": [], "urls": [],
                "confidence": "low", "support": "none", "needs_input": True, "note": "", "warnings": [], "edited": False, "unfilled": 0,
                "similar": [{"id": p["id"], "theme": p.get("theme", "")} for p in precs]}
        try:
            urls_txt = "\n".join(sorted(allowed)) or "(none)"
            out = self.llm.json_chat(DRAFT_SYSTEM, DRAFT_PROMPT.format(
                no=no, question=question, topic=topic or "n/a", table=table, precedents=format_precedents(precs),
                urls=urls_txt, language_name=LANG_NAME[lang], ph=NEEDS_INPUT_MARK), 1500)
            sources_txt = {"Excel #%d" % r["row"]: f"{r['theme']}. {r['response']}" for r in self.kb.excel}
            sources_txt.update({p["id"]: p["reply_body"] for p in precs})
            sentences = out.get("sentences") or []
            kept, dropped = ground([x for x in sentences if isinstance(x, dict)], sources_txt, allowed)
            if dropped:
                item["warnings"].append("Removed statements not backed by a past reply: " + " | ".join(dropped)[:700])
            reply = strip_boilerplate(" ".join(kept))
            if not reply:
                out["support"] = "none"
                reply = f"{NEEDS_INPUT_MARK} CPIO to provide the information on: {question[:120]}"
            reply, removed = url_guard(reply, allowed)
            if removed:
                item["warnings"].append(f"Removed {len(removed)} link(s) not on the approved list: " + ", ".join(removed))
            used = [u for u in dict.fromkeys(T.extract_urls(reply)) if u in allowed]
            support = out.get("support") if out.get("support") in ("direct", "analogous", "none") else "none"
            if not precs:
                support = "none"
            conf = {"direct": "high", "analogous": "medium", "none": "low"}[support]
            if dropped and conf == "high":
                conf = "medium"                    # part of the draft could not be backed by a source: ask for a closer look
            if conf == "low":
                used = []                          # no URLs without a supporting precedent
            item.update(reply=reply, original_reply=reply, urls=used, confidence=conf, support=support,
                        needs_input=bool(out.get("needs_officer_input")) or conf == "low" or NEEDS_INPUT_MARK in reply or not reply,
                        sources=list(dict.fromkeys(str(x.get("source", "")).strip() for x in sentences if isinstance(x, dict) and x.get("source")))[:8], note=str(out.get("note", ""))[:300],
                        unfilled=reply.count(NEEDS_INPUT_MARK))
            if not reply:
                item["warnings"].append("The model returned an empty reply — please draft manually.")
        except Exception as e:
            item["warnings"].append(f"Automatic drafting failed ({type(e).__name__}) — please draft manually.")
        return item
