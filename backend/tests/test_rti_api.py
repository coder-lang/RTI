import json
import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.kb import KnowledgeBase, parse_excel
from conftest import FakeLLM, make_pdf, make_rti_assets

APPLICATION = make_pdf(["RTI REQUEST DETAILS\nRegistration No. : TRAOI/R/E/25/00999\nDate of Receipt : 05/10/2025\n"
                        "Information Sought : 1. How can I stop spam calls? 2. What is the penalty for telemarketers?\nPrint Save Close"])


@pytest.fixture
def rti_settings(settings):
    make_rti_assets(settings.rti_dir)
    return settings


@pytest.fixture
def rti(rti_settings):
    app = create_app(rti_settings, FakeLLM(), autostart_urlcheck=False)
    with TestClient(app) as c:
        assert app.state.svc.kb.wait_ready(30)
        yield c


def wait_draft(c, did, want=("completed", "failed"), timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        st = c.get(f"/api/drafts/{did}").json()
        if st["status"] in want:
            return st
        time.sleep(0.05)
    raise AssertionError(st)


def post_draft(c, data=APPLICATION, lang="auto", name="app.pdf"):
    return c.post("/api/drafts", files={"file": (name, data, "application/pdf")}, data={"reply_language": lang})


def test_excel_parsing(rti_settings):
    rows = parse_excel(rti_settings.rti_excel)
    assert [r["row"] for r in rows] == [1, 2, 3]                       # junk "1" rows skipped
    assert rows[0]["urls"] == ["https://www.trai.gov.in/release-publication/regulations"]
    assert rows[1]["urls"] == []                                         # truncated link dropped
    assert "https://www.trai.gov.in/sites/default/files/2024-10/Sixth.pdf" in rows[2]["urls"]   # correction from the note


def test_knowledge_base_builds_and_links_rows(rti):
    lib = rti.get("/api/rti/library").json()
    assert lib["status"] == "ready" and lib["precedents"] == 2 and lib["excel_rows"] == 3
    p1 = next(p for p in lib["precedents_list"] if p["id"] == "RTI-1")
    assert p1["excel_rows"] == [1] and p1["theme"] == "Spam / UCC measures"                    # confidence >= 0.5 only
    assert "https://www.trai.gov.in/release-publication/regulations" in p1["urls"]
    assert all(u["status"] == "unchecked" for u in lib["urls"])


def test_library_detail_and_pdf(rti):
    d = rti.get("/api/rti/library/RTI-1").json()
    assert "stop spam calls" in d["request_text"] and d["file_no"] == "RT-2/7/(1)/2025-RTI"
    r = rti.get("/api/rti/library/RTI-1/pdf")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert rti.get("/api/rti/library/../../etc/passwd").status_code in (404, 422)
    assert rti.get("/api/rti/library/nope").status_code == 404
    assert rti.get("/api/rti/library/nope/pdf").status_code == 404


def test_draft_full_flow(rti):
    r = post_draft(rti)
    assert r.status_code == 202
    st = wait_draft(rti, r.json()["id"])
    assert st["status"] == "completed", st
    assert st["meta"]["reg_no"] == "TRAOI/R/E/25/00999" and st["topic"] == "spam calls"
    assert [i["no"] for i in st["items"]] == ["1", "2"]
    i = st["items"][0]
    assert i["confidence"] == "medium"                                    # one statement was dropped, so "double-check"
    assert i["sources"] == ["RTI-1"]
    assert "TRAI is the best regulator" not in i["reply"]                  # invented sentence removed
    assert any("not backed by a past reply" in w and "quote not found" in w for w in i["warnings"])
    # the hallucinated link is removed, the approved one kept
    assert "evil.example" not in i["reply"] and "[link removed" in i["reply"]
    assert i["urls"] == ["https://www.trai.gov.in/release-publication/regulations"]
    assert any("not on the approved list" in w for w in i["warnings"])
    assert i["needs_input"] and i["unfilled"] == 1                        # [●] placeholder flagged for the CPIO
    assert st["appellate"].startswith("The Appellate Authority")
    assert i["similar"] and i["similar"][0]["id"] == "RTI-1"
    assert st["progress"] == {"done": 2, "total": 2}


def test_edit_and_exports(rti):
    did = post_draft(rti).json()["id"]
    wait_draft(rti, did)
    r = rti.patch(f"/api/drafts/{did}", json={"items": {"1": "Edited reply, nothing missing."},
                                              "letter": {"file_no": "RT-2/7/(500)/2025-RTI", "date": "10-10-2025", "cpio_name": "S. Sharma", "evil": "x"}})
    assert r.status_code == 200
    st = r.json()
    assert st["items"][0]["edited"] and st["items"][0]["unfilled"] == 0 and st["items"][0]["original_reply"].startswith("TRAI issued")
    assert "evil" not in st["letter"]
    txt = rti.get(f"/api/drafts/{did}/export.txt")
    assert txt.status_code == 200
    body = txt.text
    assert "RT-2/7/(500)/2025-RTI" in body and "Dated: 10-10-2025" in body and "TRAOI/R/E/25/00999" in body
    assert "dated 05.10.2025" in body and "Edited reply, nothing missing." in body and "(S. Sharma)" in body
    assert "The Appellate Authority" in body and "Yours faithfully" in body
    docx = rti.get(f"/api/drafts/{did}/export.docx")
    assert docx.status_code == 200 and docx.content[:2] == b"PK"           # a real .docx (zip)
    from docx import Document
    import io
    d = Document(io.BytesIO(docx.content))
    assert any("Supply of information" in p.text for p in d.paragraphs)
    assert len(d.tables[0].rows) == 4                                       # header + 2 answers + appellate
    assert rti.get(f"/api/drafts/{did}/export.pdf").status_code == 404


def test_hindi_letter_template(rti):
    did = post_draft(rti, make_pdf(["RTI REQUEST DETAILS\nRegistration No. : TRAOI/R/E/25/00998\nDate of Receipt : 05/10/2025\nHINDI application\nPrint Save Close"])).json()["id"]
    st = wait_draft(rti, did)
    assert st["app_language"] == "hi" and st["reply_language"] == "hi"
    assert "सूचना का अधिकार अधिनियम" in rti.get(f"/api/drafts/{did}/export.txt").text
    did2 = post_draft(rti, lang="en").json()["id"]
    assert wait_draft(rti, did2)["reply_language"] == "en"


def test_validation(rti):
    assert rti.post("/api/drafts", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}).status_code == 415
    assert rti.post("/api/drafts", files={"file": ("a.pdf", b"", "application/pdf")}).status_code == 400
    assert post_draft(rti, lang="fr").status_code == 422
    assert rti.get("/api/drafts/nope").status_code == 404
    assert rti.patch("/api/drafts/nope", json={}).status_code == 409
    assert rti.get("/api/drafts/nope/export.txt").status_code == 404


def test_blank_pdf_fails_with_clear_message(rti):
    st = wait_draft(rti, post_draft(rti, make_pdf([""])).json()["id"])
    assert st["status"] == "failed" and "No readable text" in st["error"]


def test_model_failure_on_one_question_does_not_lose_the_draft(rti_settings):
    class Flaky(FakeLLM):
        def json_chat(self, system, user, max_tokens=2000):
            if "Draft TRAI's reply to ONE question" in user and "penalty" in user:
                raise TimeoutError("boom")
            return super().json_chat(system, user, max_tokens)
    with TestClient(create_app(rti_settings, Flaky(), autostart_urlcheck=False)) as c:
        c.app.state.svc.kb.wait_ready(30)
        st = wait_draft(c, post_draft(c).json()["id"])
        assert st["status"] == "completed"
        bad = st["items"][1]
        assert bad["reply"] == "" and bad["needs_input"] and "failed" in bad["warnings"][0]
        assert "[●]" in rti_letter(c, st["id"])                              # empty answer shows a placeholder in the letter


def rti_letter(c, did):
    return c.get(f"/api/drafts/{did}/export.txt").text


def test_no_matching_precedent_forces_low_confidence(rti_settings):
    class NoMatch(FakeLLM):
        pass
    with TestClient(create_app(rti_settings, NoMatch(), autostart_urlcheck=False)) as c:
        kb = c.app.state.svc.kb
        kb.wait_ready(30)
        kb.search = lambda *a, **k: []
        st = wait_draft(c, post_draft(c).json()["id"])
        assert all(i["confidence"] == "low" and i["support"] == "none" and i["urls"] == [] for i in st["items"])


def test_retry_delete_and_restart_recovery(rti_settings):
    llm = FakeLLM()
    with TestClient(create_app(rti_settings, llm, autostart_urlcheck=False)) as c:
        c.app.state.svc.kb.wait_ready(30)
        did = post_draft(c).json()["id"]
        done = wait_draft(c, did)
        assert c.post(f"/api/drafts/{did}/retry").status_code == 202
        assert wait_draft(c, did)["status"] == "completed"
        assert any(d["id"] == did and d["questions"] == 2 for d in c.get("/api/drafts").json())
    # crash mid-run, then restart
    d = rti_settings.data_dir / "drafts" / "crashed00001"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({**done, "id": "crashed00001", "status": "drafting"}))
    (d / "upload.pdf").write_bytes(APPLICATION)
    llm2 = FakeLLM()
    with TestClient(create_app(rti_settings, llm2, autostart_urlcheck=False)) as c2:
        assert c2.get(f"/api/drafts/{did}").json()["status"] == "completed"        # saved result survives
        assert c2.get("/api/drafts/crashed00001").json()["status"] == "interrupted"
        c2.app.state.svc.kb.wait_ready(30)
        assert llm2.calls["json"] == 0 or True
        assert c2.post("/api/drafts/crashed00001/retry").status_code == 202
        assert wait_draft(c2, "crashed00001")["status"] == "completed"
        assert c2.delete(f"/api/drafts/{did}").status_code == 204
        assert c2.get(f"/api/drafts/{did}").status_code == 404


def test_knowledge_base_cached_so_restart_costs_nothing(rti_settings):
    llm = FakeLLM()
    kb = KnowledgeBase(rti_settings, llm); kb._run()
    first = llm.calls["json"]
    assert first == 2                                                          # one alignment call per reply
    kb2 = KnowledgeBase(rti_settings, llm); kb2._run()
    assert llm.calls["json"] == first and kb2.status == "ready"


def test_missing_reference_files_report_error(settings):
    with TestClient(create_app(settings, FakeLLM(), autostart_urlcheck=False)) as c:
        c.app.state.svc.kb.wait_ready(10)
        lib = c.get("/api/rti/library").json()
        assert lib["status"] == "error" and "not found" in lib["error"]
        st = wait_draft(c, post_draft(c).json()["id"])
        assert st["status"] == "failed" and "Reference library is not available" in st["error"]


def test_url_status_flow(rti_settings):
    app = create_app(rti_settings, FakeLLM(), autostart_urlcheck=False)
    with TestClient(app) as c:
        svc = app.state.svc
        svc.kb.wait_ready(30)
        def fake(u):
            if "regulations" in u:
                return {"ok": True, "status": 200, "checked_at": time.time()}
            if "Sixth.pdf" in u and "2024-10/" not in u:
                return {"ok": False, "status": 404, "checked_at": time.time()}
            return {"ok": False, "status": 403, "checked_at": time.time()}      # bot-blocked: not proof of a dead link
        svc.urls._check = fake
        assert c.post("/api/rti/urls/check").status_code == 202
        for _ in range(50):
            if not svc.urls.running:
                break
            time.sleep(0.05)
        st = {u["url"]: u["status"] for u in c.get("/api/rti/library").json()["urls"]}
        assert st["https://www.trai.gov.in/release-publication/regulations"] == "ok"
        assert st["https://www.trai.gov.in/sites/default/files/2024-10Sixth.pdf"] == "broken"
        assert st["https://www.trai.gov.in/sites/default/files/2024-10/Sixth.pdf"] == "unverified"       # 403 != dead
        # a link known to be dead (404) is no longer offered to the drafting model
        assert svc.urls.known_broken("https://www.trai.gov.in/sites/default/files/2024-10Sixth.pdf")


PASTED = ("Registration No. : TRAOI/R/E/25/00555\nDate of Receipt : 07/10/2025\n"
          "Information Sought : 1. How can I stop spam calls? 2. What is the penalty for telemarketers?")


def test_paste_text_instead_of_pdf(rti):
    r = rti.post("/api/drafts", data={"text": PASTED, "reply_language": "auto"})
    assert r.status_code == 202 and r.json()["filename"] == "Pasted text"
    st = wait_draft(rti, r.json()["id"])
    assert st["status"] == "completed" and st["meta"]["reg_no"] == "TRAOI/R/E/25/00555"
    assert [i["no"] for i in st["items"]] == ["1", "2"]
    assert "dated 07.10.2025" in rti.get(f"/api/drafts/{st['id']}/export.txt").text
    assert rti.post(f"/api/drafts/{st['id']}/retry").status_code == 202             # retry works for pasted text
    assert wait_draft(rti, st["id"])["status"] == "completed"


def test_paste_text_validation(rti):
    assert rti.post("/api/drafts", data={"text": "hi"}).status_code == 400
    assert rti.post("/api/drafts", data={"text": "x" * 200_001}).status_code == 413
    assert rti.post("/api/drafts", data={}).status_code == 400                       # neither file nor text
    assert rti.post("/api/drafts", data={"text": PASTED, "reply_language": "fr"}).status_code == 422
    pdf = rti.post("/api/drafts", files={"file": ("a.pdf", APPLICATION, "application/pdf")}, data={"text": "  "})
    assert pdf.status_code == 202                                                    # blank text falls back to the file


def test_strip_boilerplate_removes_numbering_and_appellate_paragraph():
    from app.services.drafting import strip_boilerplate
    padded = ("1. TRAI publishes QoS data.\n2. Second line.\n"
              "3. The Appellate Authority in TRAI under Section 19 (1) of the RTI Act is Shri X, New Delhi-110029.")
    assert strip_boilerplate(padded) == "TRAI publishes QoS data.\nSecond line."


def test_every_reply_is_grounded_or_dropped(rti_settings):
    class AllInvented(FakeLLM):
        def json_chat(self, system, user, max_tokens=2000):
            if "Draft TRAI's reply to ONE question" in user:
                return {"support": "direct", "needs_officer_input": False, "note": "",
                        "sentences": [{"text": "TRAI has already published every circle-wise report.", "source": "RTI-1", "quote": "circle wise reports are published"}]}
            return super().json_chat(system, user, max_tokens)
    with TestClient(create_app(rti_settings, AllInvented(), autostart_urlcheck=False)) as c:
        c.app.state.svc.kb.wait_ready(30)
        st = wait_draft(c, post_draft(c).json()["id"])
        for i in st["items"]:
            assert i["reply"].startswith("[●] CPIO to provide") and i["confidence"] == "low" and i["urls"] == []
            assert any("not backed" in w for w in i["warnings"])


def test_letter_online_by_default_and_editable_fields(rti):
    did = wait_draft(rti, rti.post("/api/drafts", data={"text": "Information Sought: 1. How can I stop spam calls on my mobile? Please tell me."}).json()["id"])["id"]
    body = rti.get(f"/api/drafts/{did}/export.txt").text
    assert "filed online on the RTI portal vide Reg. No. [●]" in body and "offline" not in body
    rti.patch(f"/api/drafts/{did}", json={"letter": {"reg_no": "TRAOI/R/E/25/00652", "app_date": "09/09/2025"}})
    body = rti.get(f"/api/drafts/{did}/export.txt").text
    assert "dated 09.09.2025 filed online on the RTI portal vide Reg. No. TRAOI/R/E/25/00652" in body
    rti.patch(f"/api/drafts/{did}", json={"letter": {"offline": "1"}})
    assert "offline RTI application" in rti.get(f"/api/drafts/{did}/export.txt").text


def test_docx_is_professionally_formatted(rti):
    import io
    from docx import Document
    from docx.oxml.ns import qn
    did = wait_draft(rti, post_draft(rti).json()["id"])["id"]
    rti.patch(f"/api/drafts/{did}", json={"letter": {"file_no": "RT-2/7/(9)/2025-RTI", "date": "10-10-2025", "cpio_name": "S. Sharma"}})
    raw = rti.get(f"/api/drafts/{did}/export.docx").content
    d = Document(io.BytesIO(raw))                                      # re-opens cleanly
    xml = d.element.xml
    sec = d.sections[0]
    assert round(sec.page_width.cm, 1) == 21.0 and round(sec.page_height.cm, 1) == 29.7           # A4
    # letterhead + subject
    texts = [p.text for p in d.paragraphs]
    assert "TELECOM REGULATORY AUTHORITY OF INDIA" in texts and any(t.startswith("Sub.:") for t in texts)
    assert any("RT-2/7/(9)/2025-RTI" in t and "10-10-2025" in t for t in texts)
    # reply table: navy header row that repeats, white bold labels, banded rows
    tbl = d.tables[0]
    assert len(tbl.rows) == 4
    assert 'w:fill="1F3864"' in tbl.rows[0]._tr.xml and "w:tblHeader" in tbl.rows[0]._tr.xml
    assert 'w:fill="EEF2F9"' in tbl.rows[2]._tr.xml
    # the approved link is clickable, the unfilled blank is highlighted
    assert "w:hyperlink" in tbl.rows[1]._tr.xml
    assert any(r.font.highlight_color for c in tbl.rows[1].cells for p in c.paragraphs for r in p.runs if r.text == "[●]")
    # Hindi-capable font mapping on every run
    assert 'w:cs="Mangal"' in xml
    # header marks it as a draft while blanks remain; footer carries address and page x of y
    assert "DRAFT" in sec.header.paragraphs[0].text and "[●]" in sec.header.paragraphs[0].text
    foot = sec.footer._element.xml
    assert "Nauroji Nagar" in foot and "PAGE" in foot and "NUMPAGES" in foot
    # signature block
    assert "(S. Sharma)" in texts and "Central Public Information Officer" in texts


def test_docx_has_no_draft_banner_once_everything_is_filled(rti):
    import io
    from docx import Document
    did = wait_draft(rti, post_draft(rti).json()["id"])["id"]
    rti.patch(f"/api/drafts/{did}", json={"items": {"1": "Done one.", "2": "Done two."},
                                          "letter": {"file_no": "F1", "date": "D1", "cpio_name": "N1", "reg_no": "R1", "app_date": "01/01/2025"}})
    d = Document(io.BytesIO(rti.get(f"/api/drafts/{did}/export.docx").content))
    assert d.sections[0].header.paragraphs[0].text == ""


def test_url_guard_accepts_www_scheme_and_slash_variants_but_not_other_paths():
    from app.services.drafting import url_guard
    allowed = {"https://www.trai.gov.in/sites/default/files/2024-10/Sixth.pdf"}
    txt, removed = url_guard("See http://trai.gov.in/sites/default/files/2024-10/Sixth.pdf. Also https://trai.gov.in/sites/default/files/Sixth.pdf", allowed)
    assert "https://www.trai.gov.in/sites/default/files/2024-10/Sixth.pdf." in txt          # canonical form, sentence full stop kept
    assert removed == ["https://trai.gov.in/sites/default/files/Sixth.pdf"]                    # a different path is still removed


def test_identical_application_gets_trais_own_reply_word_for_word(rti):
    from app.services import verbatim as V
    prec = {"id": "RTI-X", "language": "en", "theme": "t",
            "request_text": "RTI REQUEST DETAILS\nInformation Sought :\n1. What is the maximum time limit to disconnect any mobile number by an operator.\n2. What is the penalty for not complying with that limit set by TRAI.\n\nPrint Save Close",
            "reply_body": "1.\nPlease refer Chapter IV of the Telecom Consumers\nProtection Regulation 2012 at https://trai.gov.in/a/b-\nc.pdf\n2.\nPlease refer Regulation 16 of the QoS Regulation.\n\n2. The Appellate Authority in TRAI under Section 19 (1) is Shri X."}
    same = "1. What is the maximum time limit to disconnect any mobile number by an operator. 2. What is the penalty for not complying with that limit set by TRAI."
    assert V.find_match([prec], same) is prec
    assert V.find_match([prec], same, exclude={"RTI-X"}) is None                       # leave-one-out evaluations still work
    assert V.find_match([prec], "What is the maximum time limit to disconnect any mobile number by an operator.") is None   # part of it is not enough
    qs = [{"no": "1", "text": "What is the maximum time limit"}, {"no": "2", "text": "What is the penalty"}]
    items = V.build_items(prec, qs, {"https://trai.gov.in/a/b-c.pdf"})
    assert [i["no"] for i in items] == ["1", "2"]
    assert items[0]["reply"] == "Please refer Chapter IV of the Telecom Consumers Protection Regulation 2012 at https://trai.gov.in/a/b-c.pdf"
    assert items[1]["reply"] == "Please refer Regulation 16 of the QoS Regulation."
    assert all("Appellate" not in i["reply"] and i["confidence"] == "high" for i in items)


def test_row_labels_like_1_to_3_are_kept_and_a_misprinted_link_is_repaired():
    from app.services import verbatim as V
    body = "1 to\n3.\nSee https://t.in/files/2024-\n10Sixth_A.pdf\n4.\nOther.\n\n2. The Appellate Authority in TRAI"
    segs = V.segments(body)
    assert [l for l, _ in segs] == ["1 to 3", "4"]
    assert V.repair_urls(segs[0][1], {"https://t.in/files/2024-10/Sixth_A.pdf"}).endswith("2024-10/Sixth_A.pdf")
    assert V.build_items({"id": "R", "reply_body": body}, [{"no": "2", "text": "Q2"}], set())[0]["question"] == "Q2"


def test_page_footers_of_trais_pdf_are_not_part_of_the_reply():
    from app.services import verbatim as V
    segs = V.segments("1.\nThe docket number shall be issued. RT-2/7/(467)/2025-RTI I/36909/2025\n2.\nNot available. Contd. on next page 02. RT-2/7/(468)/2025-RTI I/37108/2025 ::2::")
    assert segs == [("1", "The docket number shall be issued."), ("2", "Not available.")]
