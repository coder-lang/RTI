# RTI Reply Assistant (React + FastAPI)

Two tools in one app (tabs in the UI):

1. **Draft RTI reply** – upload an RTI application (PDF, English/Hindi, scanned or text). The app splits it into
   questions, drafts each answer **only** from the 25 past TRAI replies + the Excel (`assets/rti/`), keeps links to the
   approved/verified list, flags what the CPIO must fill in (`[●]`), lets you edit, and exports TRAI's letter format as
   **.docx / .txt**.
2. **Guideline check** – port of the original Streamlit app: OCR the guideline PDF, extract mandatory requirements,
   audit an uploaded document against each one (evidence + page numbers, "Requirements met X/Y", CSV export).

A third tab, **Reference library**, lets you browse the past replies (with the original PDFs) and the link list
with live health status.

## Layout
| Path | Purpose |
|---|---|
| `backend/app/services/` | `ocr` (Tesseract), `rti_text` (reading/splitting/URLs), `kb` (past replies + Excel), `drafting`, `letter` (docx/txt), `urlcheck`, `guideline`, `requirements`, `retrieval` (BM25), `audit`, `jobs`, `export`, `llm` |
| `backend/app/api.py`, `main.py` | REST API under `/api` (docs at `/api/docs`); also serves the built UI |
| `frontend/src/` | React + TypeScript (Vite): `pages/`, `components/`, `hooks/`, `api.ts` |
| `assets/guidelines.pdf` | Guideline for the *Guideline check* tab (currently a test file – replace with the real one) |
| `assets/rti/` | `replies/*.pdf` (past TRAI replies), `urls_and_responses.xlsx`, `samples/` (demo applications) |
| `vendor/tesseract/` | Self-contained Tesseract 5 (eng + hin), no root needed; `TESSERACT_HOME` overrides |
| `data/` | Persistent state (caches, every draft and analysis) – survives restarts |
| `deploy/` | systemd unit, optional nginx snippet |

## Configuration (`.env`, not committed)
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` (see `.env.example`).

## Deployment (already installed)
systemd **user** service `rti-guideline` on port **8504**, `Restart=always`, lingering enabled → starts at boot.
```
systemctl --user status|restart|stop rti-guideline
tail -f logs/server.log
```
Open `http://<server>:8504/` (allow the port in the Azure NSG) or add `deploy/nginx-rti.conf.snippet` to nginx.
To refresh the reference material: replace files in `assets/rti/` and restart (the library is rebuilt automatically; ~30 s).

## How drafts stay trustworthy
* The model sees only the past replies, the Excel table and the approved URL list.
* Any URL in a draft that is not on the approved list is **removed** and flagged; links that return 404 are not offered.
* If no past reply covers a question, the draft is a `[●] CPIO to provide…` placeholder (never a guessed "not available").
* Each answer carries a badge: *Matches a past reply* / *Similar past reply* / *CPIO input needed*.

## Tests
```
backend:   venv/bin/python -m pytest backend -q
frontend:  cd frontend && npm test            # Node: ~/tools/node-v20.18.0-linux-x64/bin
live:      venv/bin/python tests_data/smoke_live.py         # real AI, ~1-2 min
quality:   venv/bin/python tests_data/eval_loo.py [RTI-1 ...] # leave-one-out evaluation with the real model
```
Rebuild the UI after changes: `cd frontend && npm run build` (served from `frontend/dist`, no restart needed).

## RTI drafting: how answers are kept honest
- **Paste or upload:** the Draft tab accepts an RTI application as a PDF (scanned/Hindi pages are OCR'd) or as pasted text.
- **Grounding check:** every sentence the model writes must cite a past TRAI reply with a verbatim quote that really exists in it. Sentences that fail are removed and listed under "Removed statements". Questions with no precedent get a `[●] CPIO to provide…` placeholder instead of a guess.
- **Links:** only approved URLs (Excel + past replies) are kept; a link in the source sentence is re-attached if the draft drops it; known-404 links are never offered.
- **Letter form:** F.No., date, CPIO name, RTI registration no., application date, offline-application toggle, applicant address.
- **Word export:** A4 letterhead, navy-header table, clickable links, highlighted `[●]` blanks, draft banner until all blanks are filled, page numbers.
- **Try questions against the live API:** `venv/bin/python tests_data/try_questions.py cases.json` (see `tests_data/sample_reply_draft.docx` for an example export).

## Exact replies for applications TRAI already answered
If a pasted/uploaded application's "information sought" is ≥85% the same words as one of the 25 past applications, the draft reuses TRAI's own reply for it word for word, in TRAI's row layout (e.g. "1 to 3", "4"), instead of generating new text. Partial or different questions never trigger it. Five ready-to-paste examples: `assets/rti/demo_questions.txt`; check them against the live API with `venv/bin/python tests_data/try_exact.py`.

## Exact replies for applications TRAI already answered
If a pasted/uploaded application's "information sought" is ≥85% the same words as one of the 25 past applications, the draft reuses TRAI's own reply for it word for word, in TRAI's row layout (e.g. "1 to 3", "4"), instead of generating new text. Partial or different questions never trigger it. Five ready-to-paste examples: `assets/rti/demo_questions.txt`; check them against the live API with `venv/bin/python tests_data/try_exact.py`.
