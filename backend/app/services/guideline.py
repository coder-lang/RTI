"""Guideline loading: OCR (vision) + requirement extraction, cached on disk by file hash."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import Settings
from .llm import LLM
from .ocr import configure as configure_ocr, ocr_png
from .pdf import extract_pages, render_pages_png
from .requirements import extract_requirements
from .textutil import clean_text

log = logging.getLogger("rti.guideline")


class GuidelineService:
    """Prepares the guideline once; survives restarts via the on-disk cache."""

    def __init__(self, settings: Settings, llm: LLM | None):
        self.s = settings
        self.llm = llm
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = "idle"        # idle | processing | ready | error
        self.message = ""
        self.error = ""
        self.pages: list[str] = []
        self.requirements: list[dict] = []
        self.sha = ""
        self.excerpt = ""

    # -- public ---------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive() or self.status == "ready":
                return
            self.status, self.error = "processing", ""
            self._thread = threading.Thread(target=self._run, name="guideline-prep", daemon=True)
            self._thread.start()

    def retry(self) -> None:
        with self._lock:
            if self.status == "processing":
                return
            self.status = "idle"
        self.start()

    def wait_ready(self, timeout: float = 900) -> bool:
        """Block until ready; returns early (False) if preparation failed."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.status == "ready":
                return True
            if self.status == "error":
                return False
            self._ready.wait(0.5)
        return False

    def snapshot(self, include_requirements: bool = True) -> dict:
        d = {
            "status": self.status,
            "message": self.message,
            "error": self.error,
            "pages": len(self.pages),
            "requirement_count": len(self.requirements),
            "filename": self.s.guideline_pdf.name,
        }
        if self.status == "error" and self.excerpt:
            d["excerpt"] = self.excerpt
        if include_requirements:
            d["requirements"] = self.requirements
        return d

    # -- internals ------------------------------------------------------------
    def _cache(self, name: str) -> Path:
        return self.s.data_dir / "cache" / f"guideline_{self.sha[:12]}.{name}.json"

    def _run(self) -> None:
        try:
            path = self.s.guideline_pdf
            if not path.exists():
                raise FileNotFoundError(f"Guideline PDF not found: {path}")
            self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
            (self.s.data_dir / "cache").mkdir(parents=True, exist_ok=True)

            self.pages = self._load_pages(path)
            self.requirements = self._load_requirements()
            self.status, self.message = "ready", f"{len(self.requirements)} requirements from {len(self.pages)} pages"
            self._ready.set()
            log.info("guideline ready: %s", self.message)
        except Exception as e:  # surfaced in the UI; user can retry
            log.exception("guideline preparation failed")
            self.status, self.error = "error", str(e)

    def _load_pages(self, path: Path) -> list[str]:
        f = self._cache("pages")
        if f.exists():
            return json.loads(f.read_text())
        # Digital PDF -> use the text layer; scanned PDF -> Tesseract OCR on page images.
        text_pages = extract_pages(path, self.s.max_pages)
        if sum(len(t) for t in text_pages) > 200 * len(text_pages):
            pages = text_pages
        else:
            configure_ocr(self.s.tesseract_home)
            images = render_pages_png(path, self.s.ocr_dpi)
            done = 0

            def one(png: bytes) -> str:
                nonlocal done
                txt = clean_text(ocr_png(png))
                done += 1
                self.message = f"Reading guideline page {done}/{len(images)}…"
                return txt

            with ThreadPoolExecutor(max_workers=3) as ex:
                pages = list(ex.map(one, images))
        f.write_text(json.dumps(pages))
        return pages

    def _load_requirements(self) -> list[dict]:
        f = self._cache("requirements")
        if f.exists():
            return json.loads(f.read_text())
        if self.llm is None:
            raise RuntimeError("No LLM configured to extract requirements.")
        self.message = "Extracting requirements from the guideline…"
        reqs = extract_requirements(self.llm, self.pages)
        if not reqs:
            self.excerpt = "\n\n".join(self.pages)[:2000]
            raise RuntimeError("No requirements could be extracted from the guideline.")
        f.write_text(json.dumps(reqs, indent=1))
        return reqs
