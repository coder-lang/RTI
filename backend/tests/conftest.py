import io
import textwrap
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for raw in text.split("\n"):
            for line in (textwrap.wrap(raw, 85) or [""]):   # wrap so nothing runs off the page
                c.drawString(40, y, line)
                y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


class FakeLLM:
    """Deterministic stand-in: a requirement is 'satisfied' if its keyword appears in the excerpts."""

    def __init__(self):
        self.calls = {"json": 0}

    def json_chat(self, system: str, user: str, max_tokens: int = 2000) -> dict:
        self.calls["json"] += 1
        if "every separate item of information" in user:
            return {"language": "hi" if "HINDI" in user else "en", "topic": "spam calls",
                    "questions": [{"no": "1", "text": "How can I stop spam calls?"}, {"no": "2", "text": "What is the penalty for telemarketers?"}]}
        if "summarised RTI cases" in user:
            return {"candidates": [{"row": 1, "confidence": 0.9}, {"row": 2, "confidence": 0.1}]}
        if "Draft TRAI's reply to ONE question" in user:
            if "BOOM" in user:
                raise TimeoutError("boom")
            return {"support": "direct", "needs_officer_input": False, "note": "", "sentences": [
                {"text": "TRAI issued TCCCPR 2018, see https://www.trai.gov.in/release-publication/regulations and https://evil.example.com/fake.",
                 "source": "RTI-1", "quote": "TRAI issued TCCCPR 2018. Link"},
                {"text": "TRAI is the best regulator in the world and keeps all complaint data.", "source": "RTI-1",
                 "quote": "TRAI keeps every complaint record forever"},                 # invented: quote is not in the source
                {"text": "The count is [●].", "source": "", "quote": ""}]}
        if "Extract every mandatory" in user:
            return {"requirements": [
                {"text": "The DPR shall include a station plan.", "section": "1.2.5"},
                {"text": "The DPR shall include a disaster management plan.", "section": "1.2.15"},
                {"text": "The DPR shall include a station plan.", "section": "dup"},     # duplicate
                {"text": "short", "section": ""},                                       # too short
            ]}
        req = user.split('Requirement: "')[1].split('"\n')[0]
        key = "station" if "station" in req else "disaster"
        if key in user.split("Submitted document excerpts")[1].lower():
            return {"status": "Satisfied", "evidence": f"{key} text", "pages": [1, 999], "reason": "found"}
        return {"status": "not_satisfied", "evidence": "x", "pages": [1], "reason": "absent"}


REPLY_PAGE = (
    "Telecom Regulatory Authority of India\n[Government of India]\n"
    "F.No. RT-2/7/(1)/2025-RTI   Dated: 01-10-2025\nSub.: Supply of information under the provisions of the RTI Act, 2005.\n"
    "S.No.\nReply\n1.\nTo curb unsolicited commercial communication TRAI issued TCCCPR 2018. Link: https://www.trai.gov.in/release-\n"
    "publication/regulations\n2. The Appellate Authority in TRAI under Section 19 (1) of the Right to Information Act, 2005 is "
    "Shri A. Kumar, Adviser, TRAI, World Trade Centre, Nauroji Nagar, New Delhi-110029.\nYours faithfully,\nCPIO")
REQUEST_PAGE = ("RTI REQUEST DETAILS\nRegistration No. : TRAOI/R/E/25/00001\nDate of Receipt : 01/09/2025\n"
                "Information Sought : How can I stop spam calls on my mobile number?\nPrint Save Close")


def make_rti_assets(root: Path) -> None:
    import openpyxl
    (root / "replies").mkdir(parents=True)
    (root / "replies" / "RTI-1.pdf").write_bytes(make_pdf([REQUEST_PAGE, REPLY_PAGE]))
    (root / "replies" / "RTI-2.pdf").write_bytes(make_pdf([
        REQUEST_PAGE.replace("spam calls", "tariff plans"), REPLY_PAGE.replace("unsolicited commercial communication", "tariff")]))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["#", "Type of query", "Response", "URLs"])
    ws.append(["1", "Spam / UCC measures", "TCCCPR 2018: register preferences, complain", "Regs: https://www.trai.gov.in/release-publication/regulations"])
    ws.append([None, None, None, "1"])
    ws.append(["2", "Tariff", "Tariff order 1999", "(PDF shows a truncated path) https://trai.gov.in/sites/default/\ufb01les/2025-\u2026"])
    ws.append(["3", "Broken link row", "x", "Sixth: https://www.trai.gov.in/sites/default/\ufb01les/2024-10Sixth.pdf (broken in PDF; likely /2024-10/Sixth.pdf)"])
    wb.save(root / "urls_and_responses.xlsx")


@pytest.fixture
def settings(tmp_path):
    guideline = tmp_path / "g.pdf"
    guideline.write_bytes(make_pdf(["Guideline page one. The DPR shall include a station plan." * 5] * 2))
    return Settings(azure_endpoint="https://x.openai.azure.com", azure_api_key="k", azure_deployment="d",
                    guideline_pdf=guideline, data_dir=tmp_path / "data", rti_dir=tmp_path / "rti", frontend_dist=tmp_path / "nodist",
                    audit_workers=2)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(settings, llm):
    app = create_app(settings, llm)
    with TestClient(app) as c:
        c.app_ = app
        yield c


def wait_for(client, aid, want=("completed", "failed"), timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get(f"/api/analyses/{aid}").json()
        if st["status"] in want:
            return st
        time.sleep(0.05)
    raise AssertionError(f"timeout, last={st}")
