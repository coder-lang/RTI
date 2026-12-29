"""FastAPI application factory. Serves the JSON API and the built React UI on one port."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .config import Settings
from .services.drafting import DraftManager
from .services.guideline import GuidelineService
from .services.kb import KnowledgeBase
from .services.urlcheck import UrlStatus
from .services.jobs import AnalysisManager
from .services.llm import LLM, AzureLLM

log = logging.getLogger("rti")


def _check_urls_when_ready(kb: KnowledgeBase, urls: UrlStatus) -> None:
    import time
    if kb.wait_ready(900):
        fresh = urls.data and time.time() - min(v["checked_at"] for v in urls.data.values()) < 24 * 3600
        if not fresh:
            urls.refresh([a["url"] for a in kb.approved_urls()])


def create_app(settings: Settings | None = None, llm: LLM | None | str = "auto", autostart: bool = True,
               autostart_urlcheck: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    if llm == "auto":
        try:
            llm = AzureLLM(settings)
        except RuntimeError as e:
            log.error("AI service disabled: %s", e)
            llm = None
    guideline = GuidelineService(settings, llm)
    analyses = AnalysisManager(settings, llm, guideline)
    kb = KnowledgeBase(settings, llm)
    urls = UrlStatus(settings.data_dir / "cache" / "url_status.json")
    drafts = DraftManager(settings, llm, kb, urls)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if autostart and llm is not None:
            guideline.start()          # warm the guideline in the background (disk-cached after first run)
            kb.start()
            if autostart_urlcheck:
                threading.Thread(target=_check_urls_when_ready, args=(kb, urls), daemon=True).start()
        yield

    app = FastAPI(title="Guideline Compliance Checker", docs_url="/api/docs",
                  openapi_url="/api/openapi.json", lifespan=lifespan)
    app.state.svc = SimpleNamespace(settings=settings, llm=llm, guideline=guideline, analyses=analyses,
                                  kb=kb, urls=urls, drafts=drafts)
    app.include_router(router)

    dist = settings.frontend_dist
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")
    return app


def app_factory() -> FastAPI:   # for `uvicorn --factory`
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
