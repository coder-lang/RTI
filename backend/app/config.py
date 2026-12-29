"""Runtime configuration, read from environment / .env (never hard-coded)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def _azure_v1_base_url(endpoint: str) -> str:
    """Accept any Azure OpenAI endpoint style and return the `/openai/v1/` base URL.

    Works for `https://x.openai.azure.com`, `https://x.openai.azure.com/` and full
    URLs such as `https://x.openai.azure.com/openai/v1/responses`.
    """
    p = urlparse(endpoint.strip())
    if not p.scheme or not p.netloc:
        raise ValueError(f"AZURE_OPENAI_ENDPOINT is not a valid URL: {endpoint!r}")
    return f"{p.scheme}://{p.netloc}/openai/v1/"


@dataclass(frozen=True)
class Settings:
    azure_endpoint: str = ""
    azure_api_key: str = field(default="", repr=False)
    azure_deployment: str = ""
    guideline_pdf: Path = ROOT / "assets" / "guidelines.pdf"
    data_dir: Path = ROOT / "data"
    frontend_dist: Path = ROOT / "frontend" / "dist"
    max_upload_mb: int = 100
    max_pages: int = 1500
    audit_workers: int = 6
    max_parallel_analyses: int = 2
    full_context_chars: int = 60_000   # docs smaller than this are sent whole
    retrieval_top_k: int = 8
    retrieval_max_chars: int = 14_000
    ocr_dpi: int = 300
    rti_dir: Path = ROOT / "assets" / "rti"
    tesseract_home: Path | None = ROOT / "vendor" / "tesseract"

    @property
    def rti_replies_dir(self) -> Path:
        return self.rti_dir / "replies"

    @property
    def rti_excel(self) -> Path:
        return self.rti_dir / "urls_and_responses.xlsx"

    @property
    def base_url(self) -> str:
        return _azure_v1_base_url(self.azure_endpoint)

    def missing(self) -> list[str]:
        out = []
        if not self.azure_endpoint:
            out.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_api_key:
            out.append("AZURE_OPENAI_API_KEY")
        if not self.azure_deployment:
            out.append("AZURE_OPENAI_DEPLOYMENT")
        return out

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        g = os.getenv
        return cls(
            azure_endpoint=g("AZURE_OPENAI_ENDPOINT", ""),
            azure_api_key=g("AZURE_OPENAI_API_KEY", ""),
            azure_deployment=g("AZURE_OPENAI_DEPLOYMENT", ""),
            guideline_pdf=Path(g("GUIDELINE_PDF", str(ROOT / "assets" / "guidelines.pdf"))),
            data_dir=Path(g("DATA_DIR", str(ROOT / "data"))),
            max_upload_mb=int(g("MAX_UPLOAD_MB", "100")),
            audit_workers=int(g("AUDIT_WORKERS", "6")),
            tesseract_home=Path(g("TESSERACT_HOME", str(ROOT / "vendor" / "tesseract"))),
        )
