import pytest

from app.config import Settings, _azure_v1_base_url
from app.services.audit import normalise_status, summarise
from app.services.export import findings_csv
from app.services.llm import parse_json_loose
from app.services.requirements import group_pages
from app.services.retrieval import BM25Index, build_context, chunk_pages, tokenize
from app.services.textutil import clean_text


@pytest.mark.parametrize("ep", [
    "https://r.openai.azure.com", "https://r.openai.azure.com/", "https://r.openai.azure.com/openai/v1/responses"])
def test_base_url_normalised(ep):
    assert _azure_v1_base_url(ep) == "https://r.openai.azure.com/openai/v1/"


def test_base_url_invalid():
    with pytest.raises(ValueError):
        _azure_v1_base_url("not a url")


def test_settings_missing():
    assert Settings().missing() == ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"]


def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Sure! {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(Exception):
        parse_json_loose("no json here")


def test_clean_text():
    assert clean_text("a\u2019s  \u201cx\u201d\n\n\n\nb\x00 ") == 'a\'s "x"\n\nb'


@pytest.mark.parametrize("raw,exp", [
    ("Satisfied", "satisfied"), ("NOT SATISFIED", "not_satisfied"), ("not-satisfied", "not_satisfied"),
    ("partially satisfied", "partial"), ("PARTIAL", "partial"), ("", "error"), (None, "error"), ("???", "error")])
def test_normalise_status(raw, exp):
    assert normalise_status(raw) == exp


def test_summarise():
    f = [{"status": s} for s in ["satisfied", "partial", "not_satisfied", "error"]]
    s = summarise(f)
    assert s == {"total": 4, "satisfied": 1, "partial": 1, "not_satisfied": 1, "error": 1, "score": 50}
    assert summarise([])["score"] == 0


def test_group_pages_respects_limit_and_ranges():
    g = group_pages(["x" * 600] * 5, max_chars=1000)
    assert [(a, b) for a, b, _ in g] == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    g = group_pages(["x" * 100] * 5, max_chars=1000)
    assert [(a, b) for a, b, _ in g] == [(1, 5)]


def test_chunking_keeps_page_numbers_and_covers_text():
    pages = ["alpha " * 600, "", "beta short"]
    ch = chunk_pages(pages, size=500, overlap=50)
    assert {c.page for c in ch} == {1, 3}
    assert all(len(c.text) <= 520 for c in ch)


def test_bm25_ranks_relevant_page_first():
    pages = ["metro station platform design and layout", "ridership forecast and demand model",
             "signalling and telecom systems", "financial analysis"]
    idx = BM25Index(chunk_pages(pages))
    top = idx.search("ridership demand forecast", 2)
    assert top[0].page == 2
    assert idx.search("zzzz unknown", 3) == []


def test_build_context_orders_by_page_and_caps():
    pages = ["a " * 100, "b " * 100, "c " * 100]
    ch = chunk_pages(pages)
    ctx = build_context(list(reversed(ch)), 10_000)
    assert ctx.index("[Page 1]") < ctx.index("[Page 3]")
    assert "[Page 3]" not in build_context(ch, 300)


def test_tokenize_drops_stopwords():
    assert tokenize("The DPR shall include a station plan") == ["dpr", "include", "station", "plan"]


def test_csv_neutralises_formulas():
    st = {"findings": [{"id": "R1", "section": "", "requirement": "=HYPERLINK(\"x\")", "status": "partial",
                        "pages": [1, 2], "evidence": "+cmd", "reason": "ok"}]}
    out = findings_csv(st)
    assert "'=HYPERLINK" in out and "'+cmd" in out and "Partially satisfied" in out and "1, 2" in out


def test_ocr_reads_text_from_png():
    """Real Tesseract round-trip on a rendered page (skipped if tesseract is unavailable)."""
    import pymupdf
    from conftest import make_pdf
    from app.config import ROOT
    from app.services import ocr
    try:
        ocr.configure(ROOT / "vendor" / "tesseract")
    except ocr.OcrUnavailable:
        pytest.skip("tesseract not installed")
    with pymupdf.open(stream=make_pdf(["The operator shall submit a disaster management plan."]), filetype="pdf") as d:
        png = d[0].get_pixmap(dpi=300).tobytes("png")
    assert "disaster management plan" in ocr.ocr_png(png).lower()
