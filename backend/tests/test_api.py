import json
import time

from fastapi.testclient import TestClient

from app.main import create_app
from conftest import FakeLLM, make_pdf, wait_for


def upload(client, data, name="doc.pdf", ctype="application/pdf"):
    return client.post("/api/analyses", files={"file": (name, data, ctype)})


def wait_guideline(client):
    for _ in range(200):
        if client.get("/api/guideline").json()["status"] in ("ready", "error"):
            break
        time.sleep(0.05)
    return client.get("/api/guideline").json()


def test_health_and_guideline_ready(client):
    h = client.get("/api/health").json()
    assert h["ok"] and h["ai_configured"]
    g = wait_guideline(client)
    assert g["status"] == "ready" and g["pages"] == 2
    # duplicates and too-short items were dropped, ids are sequential
    assert [r["id"] for r in g["requirements"]] == ["R1", "R2"]


def test_full_flow_and_export(client):
    wait_guideline(client)
    r = upload(client, make_pdf(["Our station plan is attached.", "Nothing else here."]))
    assert r.status_code == 202
    st = wait_for(client, r.json()["id"])
    assert st["status"] == "completed", st
    by = {f["id"]: f for f in st["findings"]}
    assert by["R1"]["status"] == "satisfied" and by["R1"]["pages"] == [1]       # page 999 filtered out
    assert by["R2"]["status"] == "not_satisfied" and by["R2"]["pages"] == []
    assert st["summary"]["score"] == 50 and st["summary"]["total"] == 2
    assert st["pages"] == 2 and st["progress"] == {"done": 2, "total": 2}
    csv = client.get(f"/api/analyses/{st['id']}/export.csv")
    assert csv.status_code == 200 and "Satisfied" in csv.text
    assert [a["id"] for a in client.get("/api/analyses").json()] == [st["id"]]


def test_rejects_non_pdf_empty_and_oversize(client, settings):
    assert upload(client, b"hello world", "x.pdf").status_code == 415
    assert upload(client, b"", "x.pdf").status_code == 400
    big = b"%PDF-" + b"0" * (settings.max_upload_mb * 1024 * 1024)
    assert upload(client, big).status_code == 413


def test_corrupt_pdf_fails_gracefully(client):
    wait_guideline(client)
    r = upload(client, b"%PDF-1.4 garbage that is not a pdf")
    st = wait_for(client, r.json()["id"])
    assert st["status"] == "failed" and "PDF" in st["error"]


def test_scanned_pdf_without_text_is_reported(client):
    wait_guideline(client)
    r = upload(client, make_pdf(["", ""]))
    st = wait_for(client, r.json()["id"])
    assert st["status"] == "failed" and "scanned" in st["error"]


def test_partially_scanned_pdf_warns(client):
    wait_guideline(client)
    r = upload(client, make_pdf(["station plan", ""]))
    st = wait_for(client, r.json()["id"])
    assert st["status"] == "completed" and "1 of 2 pages" in st["warnings"][0]


def test_unknown_and_malicious_ids(client):
    assert client.get("/api/analyses/doesnotexist").status_code == 404
    assert client.get("/api/analyses/..%2f..%2fetc").status_code in (404, 422)
    assert client.get("/api/analyses/ab-cd").status_code == 404
    assert client.delete("/api/analyses/nope").status_code == 409


def test_delete_and_retry(client):
    wait_guideline(client)
    aid = upload(client, make_pdf(["station plan"])).json()["id"]
    wait_for(client, aid)
    assert client.post(f"/api/analyses/{aid}/retry").status_code == 202
    assert wait_for(client, aid)["status"] == "completed"
    assert client.delete(f"/api/analyses/{aid}").status_code == 204
    assert client.get(f"/api/analyses/{aid}").status_code == 404


def test_llm_errors_become_manual_review_not_a_crash(settings):
    class Flaky(FakeLLM):
        def json_chat(self, system, user, max_tokens=2000):
            if "Extract every mandatory" in user:
                return super().json_chat(system, user, max_tokens)
            raise TimeoutError("boom")
    with TestClient(create_app(settings, Flaky())) as c:
        wait_guideline(c)
        st = wait_for(c, upload(c, make_pdf(["station plan"])).json()["id"])
        assert st["status"] == "completed"
        assert {f["status"] for f in st["findings"]} == {"error"}
        assert st["summary"]["error"] == 2 and st["summary"]["score"] == 0


def test_state_survives_restart_and_interrupted_jobs_are_flagged(settings):
    llm = FakeLLM()
    with TestClient(create_app(settings, llm)) as c:
        wait_guideline(c)
        done = wait_for(c, upload(c, make_pdf(["station plan"])).json()["id"])
    # Simulate a crash mid-run by writing an active state to disk.
    d = settings.data_dir / "analyses" / "crashed00001"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({**done, "id": "crashed00001", "status": "auditing"}))
    (d / "upload.pdf").write_bytes(make_pdf(["disaster plan"]))

    llm2 = FakeLLM()
    with TestClient(create_app(settings, llm2)) as c2:       # "server restart"
        g = wait_guideline(c2)
        assert g["status"] == "ready"
        assert llm2.calls == {"json": 0}            # guideline served from disk cache, no AI cost
        assert c2.get(f"/api/analyses/{done['id']}").json()["status"] == "completed"
        assert c2.get("/api/analyses/crashed00001").json()["status"] == "interrupted"
        assert c2.post("/api/analyses/crashed00001/retry").status_code == 202
        assert wait_for(c2, "crashed00001")["status"] == "completed"


def test_scanned_guideline_is_ocrd_with_tesseract(settings, tmp_path, monkeypatch):
    from dataclasses import replace
    import app.services.guideline as g
    ocr_calls = []
    monkeypatch.setattr(g, "configure_ocr", lambda home: "tesseract")
    monkeypatch.setattr(g, "ocr_png", lambda png: ocr_calls.append(1) or "The DPR shall include a station plan.")
    blank = tmp_path / "scan.pdf"
    blank.write_bytes(make_pdf(["", ""]))
    s = replace(settings, guideline_pdf=blank)
    llm = FakeLLM()
    with TestClient(create_app(s, llm)) as c:
        gl = wait_guideline(c)
        assert gl["status"] == "ready" and len(ocr_calls) == 2


def test_missing_ai_config_is_reported(settings):
    from dataclasses import replace
    with TestClient(create_app(replace(settings, azure_api_key=""))) as c:
        h = c.get("/api/health").json()
        assert not h["ai_configured"] and "AZURE_OPENAI_API_KEY" in h["missing_config"]
        assert upload(c, make_pdf(["x"])).status_code == 503


def test_missing_guideline_file_surfaces_error(settings, tmp_path):
    from dataclasses import replace
    with TestClient(create_app(replace(settings, guideline_pdf=tmp_path / "nope.pdf"), FakeLLM())) as c:
        g = wait_guideline(c)
        assert g["status"] == "error" and "not found" in g["error"]


def test_serves_built_frontend_with_spa_fallback(settings, tmp_path):
    from dataclasses import replace
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>APP</html>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    with TestClient(create_app(replace(settings, frontend_dist=dist), FakeLLM())) as c:
        assert "APP" in c.get("/").text
        assert "APP" in c.get("/some/client/route").text
        assert c.get("/assets/a.js").text == "console.log(1)"
        assert "APP" in c.get("/..%2f..%2fetc/passwd").text          # no traversal
        assert c.get("/api/health").json()["ok"]


def test_analysis_fails_fast_when_guideline_failed(settings, tmp_path):
    from dataclasses import replace
    with TestClient(create_app(replace(settings, guideline_pdf=tmp_path / "nope.pdf"), FakeLLM())) as c:
        wait_guideline(c)
        t0 = time.time()
        st = wait_for(c, upload(c, make_pdf(["x"])).json()["id"])
        assert st["status"] == "failed" and "Guideline is not available" in st["error"]
        assert time.time() - t0 < 5


def test_no_requirements_exposes_excerpt_for_debugging(settings):
    class Empty(FakeLLM):
        def json_chat(self, system, user, max_tokens=2000):
            return {"requirements": []}
    with TestClient(create_app(settings, Empty())) as c:
        g = wait_guideline(c)
        assert g["status"] == "error" and "No requirements" in g["error"]
        assert "station plan" in g["excerpt"]
