"""Live check of the approved URL list (cached on disk; never blocks drafting)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = "Mozilla/5.0 (compatible; RTI-link-checker/1.0)"


def check_url(url: str, timeout: float = 12) -> dict:
    last = ""
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return {"ok": 200 <= r.status < 400, "status": r.status, "checked_at": time.time()}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if method == "GET" or e.code not in (403, 405, 501):
                return {"ok": False, "status": e.code, "error": last, "checked_at": time.time()}
        except Exception as e:  # DNS, timeout, TLS ...
            last = type(e).__name__
            if method == "GET":
                return {"ok": False, "status": 0, "error": last, "checked_at": time.time()}
    return {"ok": False, "status": 0, "error": last, "checked_at": time.time()}


class UrlStatus:
    def __init__(self, cache_file: Path, checker=check_url):
        self.file, self._check = cache_file, checker
        self._lock = threading.Lock()
        self.running = False
        try:
            self.data: dict[str, dict] = json.loads(cache_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            self.data = {}

    def get(self, url: str) -> dict | None:
        return self.data.get(url)

    def known_broken(self, url: str) -> bool:
        s = self.data.get(url)
        return bool(s) and not s["ok"] and s.get("status") in (404, 410)

    def refresh(self, urls: list[str], background: bool = True) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True

        def run():
            try:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    for u, res in zip(urls, ex.map(self._check, urls)):
                        self.data[u] = res
                self.file.parent.mkdir(parents=True, exist_ok=True)
                self.file.write_text(json.dumps(self.data, indent=1))
            finally:
                self.running = False

        if background:
            threading.Thread(target=run, name="url-check", daemon=True).start()
        else:
            run()
