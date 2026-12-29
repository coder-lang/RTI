"""Reading and parsing RTI documents (applications and TRAI replies)."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Callable

import pymupdf

from .pdf import PdfError
from .textutil import clean_text

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
OcrFn = Callable[[bytes, str], str]


def has_devanagari(text: str, threshold: int = 120) -> bool:
    """True for pages with a real Hindi body. Bilingual letterheads (~40 chars) stay on the text layer."""
    return len(DEVANAGARI.findall(text)) > threshold


def read_pages(path: Path, ocr: OcrFn | None, dpi: int = 300, max_ocr_pages: int = 60, max_pages: int = 400) -> list[str]:
    """Text per page. Pages with a Hindi text layer (often garbled legacy fonts) or no text are OCR'd."""
    try:
        doc = pymupdf.open(str(path))
    except Exception as e:
        raise PdfError(f"Could not open the PDF: {e}") from e
    with doc:
        if doc.needs_pass:
            raise PdfError("The PDF is password-protected.")
        if doc.page_count == 0:
            raise PdfError("The PDF has no pages.")
        if doc.page_count > max_pages:
            raise PdfError(f"The PDF has {doc.page_count} pages; the limit is {max_pages}.")
        out: list[str] = []
        used = 0
        for page in doc:
            txt = clean_text(page.get_text("text"))
            needs_ocr = has_devanagari(txt) or (len(txt) < 25 and page.get_images())
            if needs_ocr and ocr is not None and used < max_ocr_pages:
                used += 1
                lang = "hin+eng" if (has_devanagari(txt) or not txt) else "eng"
                try:
                    txt = clean_text(ocr(page.get_pixmap(dpi=dpi).tobytes("png"), lang))
                except Exception:
                    pass  # keep whatever text layer we had
            out.append(txt)
        return out


# ---------------------------------------------------------------- URLs
_URL = re.compile(r"https?://[^\s<>\"“”]+", re.I)


def fix_ligatures(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)            # ﬁ -> fi, ﬂ -> fl ...
    return s.replace("\u2011", "-").replace("\u2010", "-").replace("\u2212", "-")


def clean_url(u: str) -> str:
    u = fix_ligatures(u).strip().rstrip(".,;:)]}'\"”’")
    return u


def extract_urls(text: str) -> list[str]:
    """URLs in order of appearance, re-joined where the PDF wrapped them across lines."""
    t = fix_ligatures(text)
    t = re.sub(r"(https?://[^\s]*[-/_])\s*\n\s*(?=\S)", r"\1", t)     # wrapped after - / _
    seen, out = set(), []
    for m in _URL.finditer(t):
        raw = m.group(0)
        if "…" in raw or raw.rstrip(")").endswith("..."):          # truncated in the source
            continue
        u = clean_url(raw)
        if u not in seen and len(u) > 12:
            seen.add(u)
            out.append(u)
    return out


# ---------------------------------------------------------------- precedent parsing
_FNO = re.compile(r"^[^\n]*RT-2/\d+/[^\n]*$", re.M)
_HDR = re.compile(r"Telecom Regulatory Authority of India\s*\n\s*\[|भारतीय दूरसंचार\s*(?:वि|ि)")


def split_request_reply(pages: list[str]) -> tuple[str, str]:
    """Split a combined PDF (portal request page + TRAI reply letter) into (request, reply)."""
    text = "\n".join(pages)
    m = _FNO.search(text)
    if not m:
        return text, ""
    start = m.start()
    hdr = [h for h in _HDR.finditer(text, max(0, start - 400), start)]
    cut = hdr[0].start() if hdr else start
    return text[:cut].strip(), text[cut:].strip()


def parse_request_meta(text: str) -> dict:
    def grab(pat: str) -> str:
        m = re.search(pat, text)
        return m.group(1).strip() if m else ""
    return {
        "reg_no": grab(r"Registration No\.\s*:\s*([A-Z0-9/]+)"),
        "date_received": grab(r"Date of Receipt\s*:\s*([\d/]+)"),
        "transferred_from": grab(r"Transferred From\s*:\s*([^\n]+)"),
        "life_liberty": bool(re.search(r"Liberty of a Person\s*\?\s*:\s*\n?\s*Yes", text, re.I)),
        "language_field": grab(r"Language of\s*Request\s*:\s*\n?\s*(\w+)"),
    }


def parse_reply_meta(text: str) -> dict:
    m = re.search(r"RT-2/\d+/\((\d+)\)/(\d{4})-\S+", text)
    d = re.search(r"(?:Dated|िदनांक|दिनांक)\s*:?\s*([\d-]{8,10})", text)
    return {"file_no": m.group(0) if m else "", "reply_date": d.group(1) if d else ""}


def reply_body(reply: str) -> str:
    """The numbered answers only (between the S.No./Reply header and the closing)."""
    m = re.search(r"S\.?\s*No\.?\s*\n\s*Reply\s*\n|उ\S*\s*\n", reply)
    body = reply[m.end():] if m else reply
    body = re.split(r"Yours faithfully|भवदीय", body)[0]
    return body.strip()


_APPELLATE = re.compile(r"(?:\d+\.\s*)?The Appellate Authority in TRAI.*?(?:110029|110 029)\s*\.?", re.S)
_APPELLATE_HI = re.compile(r"(?:\d+\.\s*)?सूचना का अ\S+ अ\S+,?\s*2005\s*क\S*\s*धारा\s*19.*?110029\s*[।.]?", re.S)


def appellate_paragraph(reply_text: str, language: str = "en") -> str:
    rx = _APPELLATE_HI if language == "hi" else _APPELLATE
    m = rx.search(reply_text)
    if not m:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"^\d+\.\s*", "", m.group(0))).strip()


def detect_language(text: str) -> str:
    dev = len(DEVANAGARI.findall(text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return "hi" if dev > max(50, lat * 0.5) else "en"
