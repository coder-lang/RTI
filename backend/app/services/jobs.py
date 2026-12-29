"""Analysis jobs: run in the background, persisted to disk so results survive restarts."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from .audit import Auditor, summarise
from .guideline import GuidelineService
from .llm import LLM
from .pdf import PdfError, extract_pages

log = logging.getLogger("rti.jobs")
ACTIVE = {"queued", "extracting", "auditing"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AnalysisManager:
    def __init__(self, settings: Settings, llm: LLM | None, guideline: GuidelineService):
        self.s, self.llm, self.guideline = settings, llm, guideline
        self.root = settings.data_dir / "analyses"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=settings.max_parallel_analyses, thread_name_prefix="analysis")
        self._recover()

    # -- persistence ----------------------------------------------------------
    def _dir(self, aid: str) -> Path:
        return self.root / aid

    def _write(self, st: dict) -> None:
        d = self._dir(st["id"])
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(st))
        tmp.replace(d / "state.json")          # atomic

    def _read(self, aid: str) -> dict | None:
        f = self._dir(aid) / "state.json"
        try:
            return json.loads(f.read_text())
        except (FileNotFoundError, json.JSONDecodeError, NotADirectoryError):
            return None

    def _recover(self) -> None:
        """After a restart, jobs that were mid-flight are flagged so the user can re-run them."""
        for d in self.root.iterdir() if self.root.exists() else []:
            st = self._read(d.name)
            if st and st["status"] in ACTIVE:
                st.update(status="interrupted", stage="Interrupted by a server restart", error="")
                self._write(st)

    # -- API ------------------------------------------------------------------
    def create(self, filename: str, data: bytes) -> dict:
        aid = uuid.uuid4().hex[:12]
        d = self._dir(aid)
        d.mkdir(parents=True)
        (d / "upload.pdf").write_bytes(data)
        st = {
            "id": aid, "filename": filename, "size_bytes": len(data), "created_at": _now(),
            "status": "queued", "stage": "Queued", "progress": {"done": 0, "total": 0},
            "pages": 0, "warnings": [], "findings": [], "summary": None, "error": "",
        }
        self._write(st)
        self._pool.submit(self._run, aid)
        return st

    def get(self, aid: str) -> dict | None:
        return self._read(aid) if aid.isalnum() else None

    def list(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            st = self._read(d.name)
            if st:
                out.append({k: st[k] for k in ("id", "filename", "created_at", "status", "pages", "summary")})
        return sorted(out, key=lambda x: x["created_at"], reverse=True)

    def delete(self, aid: str) -> bool:
        st = self.get(aid)
        if not st or st["status"] in ACTIVE:
            return False
        shutil.rmtree(self._dir(aid), ignore_errors=True)
        return True

    def retry(self, aid: str) -> dict | None:
        st = self.get(aid)
        if not st or st["status"] in ACTIVE or not (self._dir(aid) / "upload.pdf").exists():
            return None
        st.update(status="queued", stage="Queued", progress={"done": 0, "total": 0},
                  warnings=[], findings=[], summary=None, error="")
        self._write(st)
        self._pool.submit(self._run, aid)
        return st

    # -- worker ---------------------------------------------------------------
    def _update(self, st: dict, **kw) -> None:
        st.update(kw)
        self._write(st)

    def _run(self, aid: str) -> None:
        st = self._read(aid)
        if not st:
            return
        try:
            if self.llm is None:
                raise RuntimeError("The AI service is not configured on the server.")
            self._update(st, status="extracting", stage="Preparing guideline…")
            if not self.guideline.wait_ready(timeout=900):
                raise RuntimeError(f"Guideline is not available: {self.guideline.error or 'timed out'}")
            reqs = self.guideline.requirements

            self._update(st, stage="Reading your PDF…")
            pages = extract_pages(self._dir(aid) / "upload.pdf", self.s.max_pages)
            empty = sum(1 for p in pages if not p.strip())
            warnings = []
            if empty == len(pages):
                raise PdfError("No text could be extracted — this looks like a scanned PDF without a text layer.")
            if empty:
                warnings.append(f"{empty} of {len(pages)} pages have no extractable text (scanned images) and were not checked.")
            self._update(st, pages=len(pages), warnings=warnings, status="auditing",
                         stage="Checking requirements…", progress={"done": 0, "total": len(reqs)})

            auditor = Auditor(self.llm, pages, self.s.full_context_chars,
                              self.s.retrieval_top_k, self.s.retrieval_max_chars)
            results: dict[str, dict] = {}
            with ThreadPoolExecutor(max_workers=self.s.audit_workers) as ex:
                for f in ex.map(auditor.audit, reqs):
                    results[f.id] = f.to_dict()
                    st["findings"] = [results[r["id"]] for r in reqs if r["id"] in results]
                    st["progress"]["done"] = len(results)
                    if len(results) % 3 == 0 or len(results) == len(reqs):
                        self._write(st)
            findings = [results[r["id"]] for r in reqs]
            self._update(st, findings=findings, summary=summarise(findings), status="completed",
                         stage="Completed", completed_at=_now())
        except PdfError as e:
            self._update(st, status="failed", stage="Failed", error=str(e))
        except Exception as e:
            log.exception("analysis %s failed", aid)
            self._update(st, status="failed", stage="Failed", error=f"{type(e).__name__}: {e}")
