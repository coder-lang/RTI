import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { DraftView } from "../components/DraftView";
import { PasteCard } from "../components/PasteCard";
import { UploadCard } from "../components/UploadCard";
import { formatDate } from "../format";
import { usePolling } from "../hooks/usePolling";
import type { Draft, Health, LinkRow } from "../types";

const ACTIVE = ["queued", "reading", "drafting"];

interface Props {
  activeId: string | null;
  navigate: (id: string | null) => void;
  openSource: (id: string) => void;
  health: Health | null;
}

export default function DraftPage({ activeId, navigate, openSource, health }: Props) {
  const [lang, setLang] = useState("auto");
  const [mode, setMode] = useState<"pdf" | "paste">("pdf");
  const [actionError, setActionError] = useState("");

  const library = usePolling(api.library, 20000);
  const history = usePolling(api.drafts, 5000);
  const linkStatus = useMemo(() => {
    const m: Record<string, LinkRow["status"]> = {};
    library.data?.urls.forEach((u) => (m[u.url] = u.status));
    return m;
  }, [library.data]);

  const fetchActive = useCallback(() => (activeId ? api.draft(activeId) : Promise.resolve(null as Draft | null)), [activeId]);
  const [poll, setPoll] = useState(1500);
  const current = usePolling(fetchActive, poll, !!activeId, [activeId]);
  const draft = activeId ? (current.data as Draft | null) : null;
  useEffect(() => setPoll(draft && !ACTIVE.includes(draft.status) ? 60000 : 1500), [draft]);

  const libReady = library.data?.status === "ready";
  const upload = async (file: File) => {
    setActionError("");
    const d = await api.createDraft(file, lang);
    current.setData(d);
    navigate(d.id);
    history.refresh();
  };
  const uploadText = async (text: string) => {
    setActionError("");
    const d = await api.createDraftFromText(text, lang);
    current.setData(d);
    navigate(d.id);
    history.refresh();
  };
  const retry = async () => {
    if (!draft) return;
    try {
      current.setData(await api.retryDraft(draft.id));
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Retry failed.");
    }
  };
  const remove = async (id: string) => {
    if (!window.confirm("Delete this draft?")) return;
    try {
      await api.removeDraft(id);
      if (id === activeId) navigate(null);
      history.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Delete failed.");
    }
  };

  return (
    <main className="layout">
      <aside className="side">
        <section className="card" aria-labelledby="kb-h">
          <div className="card-head">
            <h2 id="kb-h">Reference library</h2>
            <span className={`pill pill-${library.data?.status ?? "idle"}`}>
              {libReady ? "Ready" : library.data?.status === "error" ? "Error" : "Preparing…"}
            </span>
          </div>
          {libReady ? (
            <p><strong>{library.data!.precedents}</strong> past TRAI replies and <strong>{library.data!.excel_rows}</strong> response/link entries are used as the only source for drafts.</p>
          ) : library.data?.status === "error" ? (
            <p role="alert" className="error-text">{library.data.error}</p>
          ) : (
            <p className="muted" role="status">{library.data?.message || "Reading past replies (first run only)…"}</p>
          )}
        </section>

<div className="seg-tabs input-mode" role="tablist" aria-label="How to provide the application">
          <button role="tab" aria-selected={mode === "pdf"} className={mode === "pdf" ? "active" : ""} onClick={() => setMode("pdf")}>Upload PDF</button>
          <button role="tab" aria-selected={mode === "paste"} className={mode === "paste" ? "active" : ""} onClick={() => setMode("paste")}>Paste text</button>
        </div>
        {mode === "pdf" ? (
        <UploadCard
          title="New RTI application"
          hint="Upload the RTI application PDF (portal print-out or scanned letter; English or Hindi)."
          submitLabel="Draft the reply"
          disabled={!health?.ai_configured}
          disabledReason={!health?.ai_configured ? "The AI service is not configured." : !libReady ? "The library is still being prepared — the draft will start automatically." : undefined}
          onSubmit={upload}
        >
          <label className="lang-select">Reply language
            <select value={lang} onChange={(e) => setLang(e.target.value)}>
              <option value="auto">Same as the application</option>
              <option value="en">English</option>
              <option value="hi">हिन्दी (Hindi)</option>
            </select>
          </label>
        </UploadCard>
        ) : (
        <section className="card" aria-labelledby="paste-h">
          <h2 id="paste-h">New RTI application</h2>
          <PasteCard disabled={!health?.ai_configured} onSubmit={uploadText}>
          <label className="lang-select">Reply language
            <select value={lang} onChange={(e) => setLang(e.target.value)}>
              <option value="auto">Same as the application</option>
              <option value="en">English</option>
              <option value="hi">हिन्दी (Hindi)</option>
            </select>
          </label>
          </PasteCard>
        </section>
        )}

        <section className="card" aria-labelledby="dh-h">
          <h2 id="dh-h">Previous drafts</h2>
          {(history.data ?? []).length === 0 ? (
            <p className="muted">Nothing yet. Upload an RTI application to get started.</p>
          ) : (
            <div className="draft-picker">
              <label htmlFor="draft-select" className="sr-only">Open a previous draft</label>
              <select id="draft-select" value={activeId ?? ""} onChange={(e) => navigate(e.target.value || null)}>
                <option value="">— Select a previous draft ({history.data!.length}) —</option>
                {history.data!.map((d) => (
                  <option key={d.id} value={d.id}>
                    {(d.reg_no || d.filename)} · {formatDate(d.created_at)} · {d.status === "completed" ? `${d.questions} question${d.questions !== 1 ? "s" : ""}` : d.status}{d.topic ? ` · ${d.topic.slice(0, 40)}` : ""}
                  </option>
                ))}
              </select>
              {(() => {
                const cur = history.data!.find((d) => d.id === activeId);
                return cur ? (
                  <button className="icon-btn" aria-label={`Delete draft ${cur.reg_no || cur.filename}`} title="Delete this draft"
                          disabled={ACTIVE.includes(cur.status)} onClick={() => remove(cur.id)}>🗑</button>
                ) : null;
              })()}
            </div>
          )}
        </section>
      </aside>

      <div className="main">
        {actionError && <p role="alert" className="banner banner-error">{actionError}</p>}
        {!activeId && (
          <section className="card welcome">
            <h2>Draft a reply in minutes</h2>
            <div className="how">
              <div className="how-step"><span className="how-ico" aria-hidden="true">📄</span><h3>1 · Upload the application</h3>
                <p>The RTI application is read (OCR for scans and Hindi) and split into its individual questions.</p></div>
              <div className="how-step"><span className="how-ico" aria-hidden="true">🧠</span><h3>2 · Get a grounded draft</h3>
                <p>Each answer is adapted from the closest past TRAI replies. Links come only from the approved list.</p></div>
              <div className="how-step"><span className="how-ico" aria-hidden="true">📝</span><h3>3 · Review, edit, download</h3>
                <p>Fill the highlighted blanks, then download the reply in TRAI's letter format as a Word file.</p></div>
            </div>
          </section>
        )}
        {activeId && current.error && !draft && <p role="alert" className="banner banner-error">{current.error}</p>}
        {draft && ACTIVE.includes(draft.status) && (
          <section className="card" aria-live="polite">
            <h2>Drafting reply for {draft.meta.reg_no || draft.filename}</h2>
            <p className="muted">{draft.stage}{draft.topic ? ` · ${draft.topic}` : ""}</p>
            <div className="progress" role="progressbar" aria-label="Drafting progress" aria-valuemin={0} aria-valuemax={100}
                 aria-valuenow={draft.progress.total ? Math.round((draft.progress.done / draft.progress.total) * 100) : undefined}>
              <div className={`progress-bar${draft.progress.total ? "" : " indeterminate"}`}
                   style={{ width: draft.progress.total ? `${(draft.progress.done / draft.progress.total) * 100}%` : "40%" }} />
            </div>
            {draft.progress.total > 0 && <p className="small">{draft.progress.done} of {draft.progress.total} questions drafted</p>}
            <p className="muted small">You can leave this page — drafting continues on the server and the result is saved.</p>
          </section>
        )}
        {draft && (draft.status === "failed" || draft.status === "interrupted") && (
          <section className="card">
            <h2>{draft.status === "interrupted" ? "This draft was interrupted" : "This draft could not be completed"}</h2>
            <p className="error-text" role="alert">{draft.status === "interrupted" ? "The server restarted while it was running." : draft.error}</p>
            <button className="btn" onClick={retry}>Run again</button>
          </section>
        )}
        {draft && draft.status === "completed" && (
          <DraftView draft={draft} linkStatus={linkStatus} onChange={(d) => current.setData(d)} onOpenSource={openSource} />
        )}
      </div>
    </main>
  );
}
