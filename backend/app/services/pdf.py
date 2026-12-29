"""PDF reading: page text for user uploads, page images for scanned guidelines."""
from __future__ import annotations

from pathlib import Path

import pymupdf

from .textutil import clean_text


class PdfError(ValueError):
    """The file is not a usable PDF (user-facing message)."""


def looks_like_pdf(data: bytes) -> bool:
    return data[:1024].lstrip().startswith(b"%PDF")


def extract_pages(path: Path, max_pages: int) -> list[str]:
    """Return cleaned text per page (empty string for pages without a text layer)."""
    try:
        doc = pymupdf.open(str(path))
    except Exception as e:  # corrupt / not a pdf
        raise PdfError(f"Could not open the PDF: {e}") from e
    with doc:
        if doc.needs_pass:
            raise PdfError("The PDF is password-protected.")
        if doc.page_count == 0:
            raise PdfError("The PDF has no pages.")
        if doc.page_count > max_pages:
            raise PdfError(f"The PDF has {doc.page_count} pages; the limit is {max_pages}.")
        return [clean_text(p.get_text("text")) for p in doc]


def render_pages_png(path: Path, dpi: int) -> list[bytes]:
    with pymupdf.open(str(path)) as doc:
        return [p.get_pixmap(dpi=dpi).tobytes("png") for p in doc]
