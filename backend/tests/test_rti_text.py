from pathlib import Path

from app.services import rti_text as T
from app.services.drafting import url_guard
from conftest import REPLY_PAGE, REQUEST_PAGE, make_pdf


def test_ligatures_fixed_in_urls():
    assert T.extract_urls("see https://trai.gov.in/sites/default/\ufb01les/2024-09/CR.pdf") == ["https://trai.gov.in/sites/default/files/2024-09/CR.pdf"]


def test_wrapped_urls_are_rejoined_and_punctuation_trimmed():
    t = "link: https://www.trai.gov.in/release-\npublication/qos-reports/pmr-reports. Next sentence."
    assert T.extract_urls(t) == ["https://www.trai.gov.in/release-publication/qos-reports/pmr-reports"]


def test_truncated_urls_are_dropped():
    assert T.extract_urls("https://trai.gov.in/sites/default/files/2025-\u2026 (kept as in file)") == []
    assert T.extract_urls("https://trai.gov.in/x/2025-...") == []


def test_multiple_and_duplicate_urls():
    t = "A: https://a.gov.in/x • B: http://b.gov.in/y and again https://a.gov.in/x"
    assert T.extract_urls(t) == ["https://a.gov.in/x", "http://b.gov.in/y"]


def test_split_request_reply_and_meta():
    req, rep = T.split_request_reply([REQUEST_PAGE, REPLY_PAGE])
    assert "Information Sought" in req and "Supply of information" not in req
    assert rep.startswith("Telecom Regulatory Authority of India")
    m = T.parse_request_meta(req)
    assert m["reg_no"] == "TRAOI/R/E/25/00001" and m["date_received"] == "01/09/2025" and not m["life_liberty"]
    r = T.parse_reply_meta(rep)
    assert r["file_no"] == "RT-2/7/(1)/2025-RTI" and r["reply_date"] == "01-10-2025"


def test_offline_file_number_format_is_recognised():
    req, rep = T.split_request_reply(["Letter body\n", "Telecom Regulatory Authority of India\n[Gov]\nF.No. RT-2/6/(86)/2025-RTI  Dated: 08-09-2025\nreply"])
    assert req.startswith("Letter body") and "RT-2/6/(86)" in rep


def test_no_reply_marker_returns_everything_as_request():
    req, rep = T.split_request_reply(["just a request"])
    assert req == "just a request" and rep == ""


def test_appellate_and_body_extraction():
    _, rep = T.split_request_reply([REQUEST_PAGE, REPLY_PAGE])
    body = T.reply_body(rep)
    assert body.startswith("1.") and "Yours faithfully" not in body
    ap = T.appellate_paragraph(rep)
    assert ap.startswith("The Appellate Authority in TRAI") and ap.endswith("110029.") and "\n" not in ap


def test_language_detection():
    assert T.detect_language("This is an English sentence about telecom.") == "en"
    assert T.detect_language("यह एक हिंदी वाक्य है जो दूरसंचार के बारे में बहुत कुछ कहता है " * 5) == "hi"


def test_read_pages_uses_ocr_only_for_hindi_or_empty_pages(tmp_path):
    f = tmp_path / "a.pdf"
    f.write_bytes(make_pdf(["Plain English page with enough text to count as text."]))
    calls = []
    out = T.read_pages(f, lambda png, lang: calls.append(lang) or "x")
    assert out == ["Plain English page with enough text to count as text."] and calls == []


def test_url_guard_removes_unapproved_links_only():
    allowed = {"https://www.trai.gov.in/release-publication/regulations"}
    txt, removed = url_guard("See https://www.trai.gov.in/release-publication/regulations/ and https://evil.example/x.", allowed)
    assert removed == ["https://evil.example/x"]
    assert "https://www.trai.gov.in/release-publication/regulations" in txt and "evil.example" not in txt
    assert "link removed" in txt
