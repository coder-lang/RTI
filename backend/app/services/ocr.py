"""Tesseract OCR (pytesseract) over PyMuPDF-rendered pages.

Tesseract may be a system install or a self-contained copy unpacked under TESSERACT_HOME
(no root needed); in that case its library/data paths are wired up here.
"""
from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import pytesseract
from PIL import Image


class OcrUnavailable(RuntimeError):
    pass


def configure(tesseract_home: Path | None) -> str:
    """Locate tesseract and set env vars; returns the executable path."""
    os.environ["OMP_THREAD_LIMIT"] = "1"   # one thread per process; pages are OCR'd in parallel instead
    if tesseract_home and (tesseract_home / "usr/bin/tesseract").exists():
        lib = str(tesseract_home / "usr/lib/x86_64-linux-gnu")
        os.environ["LD_LIBRARY_PATH"] = lib + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
        os.environ["TESSDATA_PREFIX"] = str(tesseract_home / "usr/share/tesseract-ocr/5/tessdata")
        exe = str(tesseract_home / "usr/bin/tesseract")
    else:
        exe = shutil.which("tesseract") or ""
    if not exe:
        raise OcrUnavailable("Tesseract is not installed (set TESSERACT_HOME or install tesseract-ocr).")
    pytesseract.pytesseract.tesseract_cmd = exe
    return exe


def ocr_png(png: bytes, lang: str = "eng") -> str:
    with Image.open(io.BytesIO(png)) as im:
        return pytesseract.image_to_string(im.convert("L"), lang=lang)
