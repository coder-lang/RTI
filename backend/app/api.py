"""HTTP routes (all under /api)."""
from __future__ import annotations

import re

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from .services.export import findings_csv
from .services.letter import to_docx, to_text
from .services.pdf import looks_like_pdf

router = APIRouter(prefix="/api")


def _svc(request: Request):
    return request.app.state.svc


@router.get("/health")
def health(request: Request):
    svc = _svc(request)
    return {"ok": True, "ai_configured": svc.llm is not None, "guideline": svc.guideline.status,
            "missing_config": svc.settings.missing(), "rti_library": svc.kb.status}


@router.get("/guideline")
def guideline(request: Request):
    return _svc(request).guideline.snapshot()


@router.post("/guideline/retry", status_code=202)
def guideline_retry(request: Request):
    _svc(request).guideline.retry()
    return {"ok": True}


@router.get("/analyses")
def list_analyses(request: Request):
    return _svc(request).analyses.list()


@router.post("/analyses", status_code=202)
async def create_analysis(request: Request, file: UploadFile):
    svc = _svc(request)
    if svc.llm is None:
        raise HTTPException(503, "The AI service is not configured on the server.")
    limit = svc.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {svc.settings.max_upload_mb} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    if not looks_like_pdf(data):
        raise HTTPException(415, "Only PDF files are supported.")
    name = re.sub(r"[^\w.\- ()]", "_", file.filename or "document.pdf")[:120]
    return svc.analyses.create(name, data)


@router.get("/analyses/{aid}")
def get_analysis(aid: str, request: Request):
    st = _svc(request).analyses.get(aid)
    if not st:
        raise HTTPException(404, "Analysis not found.")
    return st


@router.post("/analyses/{aid}/retry", status_code=202)
def retry_analysis(aid: str, request: Request):
    st = _svc(request).analyses.retry(aid)
    if not st:
        raise HTTPException(409, "Analysis cannot be re-run.")
    return st


@router.delete("/analyses/{aid}", status_code=204)
def delete_analysis(aid: str, request: Request):
    if not _svc(request).analyses.delete(aid):
        raise HTTPException(409, "Analysis not found or still running.")
    return Response(status_code=204)


@router.get("/analyses/{aid}/export.csv")
def export_csv(aid: str, request: Request):
    st = _svc(request).analyses.get(aid)
    if not st:
        raise HTTPException(404, "Analysis not found.")
    return Response(findings_csv(st), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="compliance-{aid}.csv"'})


# ----------------------------------------------------------------- RTI reference library
def _url_rows(svc):
    out = []
    for a in svc.kb.approved_urls():
        st = svc.urls.get(a["url"])
        status = ("unchecked" if not st else "ok" if st["ok"] else "broken" if st.get("status") in (404, 410) else "unverified")
        out.append({**a, "status": status,
                    "http": st.get("status") if st else None, "checked_at": st.get("checked_at") if st else None})
    return out


@router.get("/rti/library")
def rti_library(request: Request):
    svc = _svc(request)
    kb = svc.kb
    precedents = [{"id": p["id"], "file": p["file"], "language": p["language"], "reg_no": p["reg_no"],
                   "date_received": p["date_received"], "reply_date": p["reply_date"], "theme": p["theme"],
                   "summary": p["summary"], "excel_rows": p["excel_rows"], "urls": p["urls_in_reply"],
                   "preview": " ".join(p["reply_body"].split())[:260]} for p in kb.precedents]
    return {**kb.snapshot(), "precedents_list": precedents, "excel": kb.excel, "urls": _url_rows(svc),
            "url_check_running": svc.urls.running}


@router.get("/rti/library/{pid}")
def rti_precedent(pid: str, request: Request):
    p = _svc(request).kb.get(pid)
    if not p:
        raise HTTPException(404, "Reply not found.")
    return {k: p[k] for k in ("id", "file", "language", "reg_no", "date_received", "reply_date", "file_no", "theme",
                              "summary", "excel_rows", "request_text", "reply_text", "urls_in_reply")}


@router.get("/rti/library/{pid}/pdf")
def rti_precedent_pdf(pid: str, request: Request):
    svc = _svc(request)
    p = svc.kb.get(pid)
    if not p:
        raise HTTPException(404, "Reply not found.")
    return FileResponse(svc.settings.rti_replies_dir / p["file"], media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{p["file"]}"'})


@router.post("/rti/library/retry", status_code=202)
def rti_library_retry(request: Request):
    _svc(request).kb.retry()
    return {"ok": True}


@router.post("/rti/urls/check", status_code=202)
def rti_check_urls(request: Request):
    svc = _svc(request)
    svc.urls.refresh([a["url"] for a in svc.kb.approved_urls()])
    return {"ok": True}


# ----------------------------------------------------------------- RTI reply drafts
@router.get("/drafts")
def list_drafts(request: Request):
    return _svc(request).drafts.list()


@router.post("/drafts", status_code=202)
async def create_draft(request: Request, file: UploadFile | None = None, text: str = Form(""),
                       reply_language: str = Form("auto")):
    """Draft from an uploaded PDF, or from pasted application text (give one of `file` / `text`)."""
    svc = _svc(request)
    if svc.llm is None:
        raise HTTPException(503, "The AI service is not configured on the server.")
    if reply_language not in ("auto", "en", "hi"):
        raise HTTPException(422, "reply_language must be auto, en or hi.")
    if text.strip():
        if len(text) > 200_000:
            raise HTTPException(413, "The pasted text is too long (limit 200,000 characters).")
        if len(text.strip()) < 20:
            raise HTTPException(400, "The pasted text is too short to contain an RTI request.")
        return svc.drafts.create("Pasted text", b"", reply_language, text=text.strip())
    if file is None:
        raise HTTPException(400, "Upload a PDF or paste the application text.")
    limit = svc.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {svc.settings.max_upload_mb} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    if not looks_like_pdf(data):
        raise HTTPException(415, "Only PDF files are supported.")
    name = re.sub(r"[^\w.\- ()]", "_", file.filename or "application.pdf")[:120]
    return svc.drafts.create(name, data, reply_language)


@router.get("/drafts/{did}")
def get_draft(did: str, request: Request):
    st = _svc(request).drafts.get(did)
    if not st:
        raise HTTPException(404, "Draft not found.")
    return st


@router.patch("/drafts/{did}")
async def edit_draft(did: str, request: Request):
    body = await request.json()
    st = _svc(request).drafts.edit(did, body.get("items"), body.get("letter"))
    if not st:
        raise HTTPException(409, "Draft not found or not ready to edit.")
    return st


@router.post("/drafts/{did}/retry", status_code=202)
def retry_draft(did: str, request: Request):
    st = _svc(request).drafts.retry(did)
    if not st:
        raise HTTPException(409, "Draft cannot be re-run.")
    return st


@router.delete("/drafts/{did}", status_code=204)
def delete_draft(did: str, request: Request):
    if not _svc(request).drafts.delete(did):
        raise HTTPException(409, "Draft not found or still running.")
    return Response(status_code=204)


@router.get("/drafts/{did}/export.{fmt}")
def export_draft(did: str, fmt: str, request: Request):
    st = _svc(request).drafts.get(did)
    if not st or st["status"] != "completed":
        raise HTTPException(404, "Draft not found or not completed.")
    if fmt == "docx":
        return Response(to_docx(st), media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="RTI-reply-draft-{did}.docx"'})
    if fmt == "txt":
        return Response(to_text(st), media_type="text/plain; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="RTI-reply-draft-{did}.txt"'})
    raise HTTPException(404, "Unknown format.")
