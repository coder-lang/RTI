"""RTI knowledge base: 25 past TRAI replies + the Excel of themes / responses / URLs to share."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from pathlib import Path

import openpyxl

from ..config import Settings
from . import rti_text as T
from .llm import LLM
from .ocr import configure as configure_ocr, ocr_png
from .retrieval import BM25Index, Chunk

log = logging.getLogger("rti.kb")

ALIGN_SYSTEM = "You match RTI case files to summary rows. You reply with a single JSON object only."
ALIGN_PROMPT = """Below is a table of summarised RTI cases (row number, theme, TRAI's response) and ONE case file
(the applicant's request and TRAI's reply). Choose the rows that best describe THIS file's subject matter and TRAI's answer
(a row may cover several files; give no row if none fits). Give up to 3 candidates, best first.

TABLE:
{table}

CASE FILE
Request: {request}
Reply: {reply}

Return JSON: {{"candidates": [{{"row": <number>, "confidence": <0..1>}}]}}"""


def parse_excel(path: Path) -> list[dict]:
    """Rows of the Excel: {row, theme, response, urls_text, urls}. Junk/blank rows are skipped."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = []
    for r in ws.iter_rows(values_only=True):
        if not r or r[0] is None or not str(r[0]).strip().isdigit() or not r[1]:
            continue
        urls_text = str(r[3] or "")
        urls = T.extract_urls(urls_text)
        # The Excel sometimes notes the correct path of a link that is broken in the PDF.
        for m in re.finditer(r"likely\s+/([^\s)]+)", T.fix_ligatures(urls_text)):
            base = next((u.split("files/", 1)[0] + "files/" for u in urls if "files/" in u), "")
            if base:
                urls.append(base + m.group(1))
        rows.append({
            "row": int(str(r[0]).strip()),
            "theme": T.fix_ligatures(str(r[1]).strip()),
            "response": T.fix_ligatures(str(r[2] or "").strip()),
            "urls_text": T.fix_ligatures(urls_text.strip()),
            "urls": urls,
            "url_notes": [u for u in re.findall(r"\(([^)]*(?:truncated|broken)[^)]*)\)", urls_text)],
        })
    wb.close()
    return rows


class KnowledgeBase:
    def __init__(self, settings: Settings, llm: LLM | None):
        self.s, self.llm = settings, llm
        self.status = "idle"      # idle | processing | ready | error
        self.message = ""
        self.error = ""
        self.precedents: list[dict] = []
        self.excel: list[dict] = []
        self._index: BM25Index | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if (self._thread and self._thread.is_alive()) or self.status == "ready":
                return
            self.status, self.error = "processing", ""
            self._thread = threading.Thread(target=self._run, name="kb-build", daemon=True)
            self._thread.start()

    def retry(self) -> None:
        with self._lock:
            if self.status == "processing":
                return
            self.status = "idle"
        self.start()

    def wait_ready(self, timeout: float = 600) -> bool:
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.status in ("ready", "error"):
                return self.status == "ready"
            self._ready.wait(0.3)
        return False

    def snapshot(self) -> dict:
        return {"status": self.status, "message": self.message, "error": self.error,
                "precedents": len(self.precedents), "excel_rows": len(self.excel)}

    # ------------------------------------------------------------ build
    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        for f in sorted([*self.s.rti_replies_dir.glob("*.pdf"), self.s.rti_excel]):
            if f.is_file():
                h.update(f.name.encode()); h.update(str(f.stat().st_size).encode())
        return h.hexdigest()[:12]

    def _run(self) -> None:
        try:
            if not self.s.rti_excel.exists() or not list(self.s.rti_replies_dir.glob("*.pdf")):
                raise FileNotFoundError(f"RTI reference files not found under {self.s.rti_dir}")
            cache = self.s.data_dir / "cache" / f"rti_kb_{self._fingerprint()}.json"
            if cache.exists():
                data = json.loads(cache.read_text())
            else:
                data = self._build()
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            self._load(data)
            self.status, self.message = "ready", f"{len(self.precedents)} past replies, {len(self.excel)} Excel rows"
            self._ready.set()
        except Exception as e:
            log.exception("knowledge base build failed")
            self.status, self.error = "error", str(e)

    def _build(self) -> dict:
        self.message = "Reading the Excel…"
        excel = parse_excel(self.s.rti_excel)
        try:
            configure_ocr(self.s.tesseract_home)
            ocr = ocr_png
        except Exception:
            ocr = None
        files = sorted(self.s.rti_replies_dir.glob("*.pdf"),
                       key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
        precedents = []
        for i, f in enumerate(files, 1):
            self.message = f"Reading past replies ({i}/{len(files)})…"
            pages = T.read_pages(f, ocr, dpi=self.s.ocr_dpi)
            req, rep = T.split_request_reply(pages)
            lang = T.detect_language(rep)
            body = T.reply_body(rep)
            precedents.append({
                "id": f.stem, "file": f.name, "language": lang,
                **T.parse_request_meta(req), **T.parse_reply_meta(rep),
                "request_text": req, "reply_text": rep, "reply_body": body,
                "appellate": T.appellate_paragraph(rep, lang),
                "urls_in_reply": T.extract_urls(rep),
                "excel_rows": [],
            })
        if self.llm is not None:
            self._align(precedents, excel)
        return {"excel": excel, "precedents": precedents}

    def _align(self, precedents: list[dict], excel: list[dict]) -> None:
        """Link each past reply to the Excel row(s) that summarise it (up to 2, confident matches only).

        Not forced one-to-one: the Excel is a hand-made summary, so one row can cover several replies
        and some rows have no file. Drafting always sees the whole table regardless of these links.
        """
        table = "\n".join(f"{r['row']}. {r['theme']} — {r['response'][:200]}" for r in excel)
        valid = {r["row"] for r in excel}
        for i, p in enumerate(precedents, 1):
            self.message = f"Matching replies to the Excel ({i}/{len(precedents)})…"
            try:
                out = self.llm.json_chat(ALIGN_SYSTEM, ALIGN_PROMPT.format(
                    table=table, request=(p["request_text"] or "(not included)")[:1500], reply=p["reply_body"][:1500]), 200)
                cands = sorted(((float(c.get("confidence", 0)), int(c["row"])) for c in out.get("candidates") or []
                                if str(c.get("row", "")).isdigit() and int(c["row"]) in valid), reverse=True)
                p["excel_rows"] = [row for conf, row in cands if conf >= 0.5][:2]
            except Exception:
                p["excel_rows"] = []

    def _load(self, data: dict) -> None:
        self.excel = data["excel"]
        self.precedents = data["precedents"]
        by_row = {r["row"]: r for r in self.excel}
        for p in self.precedents:
            rows = [by_row[n] for n in p.get("excel_rows", []) if n in by_row]
            p["theme"] = " / ".join(r["theme"] for r in rows)
            p["summary"] = " ".join(r["response"] for r in rows)
            p["excel_urls"] = list(dict.fromkeys(u for r in rows for u in r["urls"]))
        self._index = BM25Index([Chunk(i + 1, self._doc(p)) for i, p in enumerate(self.precedents)])

    @staticmethod
    def _doc(p: dict) -> str:
        return f"{p.get('theme','')} {p['request_text'][:3000]} {p['reply_body'][:3000]}"

    # ------------------------------------------------------------ queries
    def get(self, pid: str) -> dict | None:
        return next((p for p in self.precedents if p["id"] == pid), None)

    def search(self, text: str, k: int = 3, exclude: set[str] | None = None) -> list[dict]:
        if not self._index:
            return []
        hits = self._index.search(text, k + len(exclude or ()))
        out = [self.precedents[c.page - 1] for c in hits]
        return [p for p in out if p["id"] not in (exclude or set())][:k]

    def approved_urls(self) -> list[dict]:
        """Every URL TRAI has shared (Excel + past replies), de-duplicated, with where it came from."""
        urls: dict[str, dict] = {}
        for r in self.excel:
            for u in r["urls"]:
                urls.setdefault(u, {"url": u, "label": r["theme"], "sources": []})["sources"].append(f"Excel #{r['row']}")
        for p in self.precedents:
            for u in p["urls_in_reply"]:
                urls.setdefault(u, {"url": u, "label": p.get("theme", ""), "sources": []})["sources"].append(p["id"])
        return list(urls.values())

    def latest_appellate(self, language: str) -> str:
        cands = [p for p in self.precedents if p["language"] == language and p["appellate"]]
        if not cands and language != "en":
            cands = [p for p in self.precedents if p["language"] == "en" and p["appellate"]]
        return cands[-1]["appellate"] if cands else ""
