import { useMemo, useState } from "react";
import { api } from "../api";
import { formatDate } from "../format";
import type { Draft, LetterFields, LinkRow } from "../types";
import { QuestionCard } from "./QuestionCard";

interface Props {
  draft: Draft;
  linkStatus: Record<string, LinkRow["status"]>;
  onChange: (d: Draft) => void;
  onOpenSource: (id: string) => void;
}

const FIELDS: { key: keyof LetterFields; label: string; placeholder: string }[] = [
  { key: "file_no", label: "F.No.", placeholder: "RT-2/7/(___)/2025-RTI" },
  { key: "date", label: "Reply date", placeholder: "DD-MM-YYYY" },
  { key: "cpio_name", label: "CPIO name", placeholder: "Name of the CPIO" },
  { key: "reg_no", label: "RTI registration no.", placeholder: "TRAOI/R/E/25/00000" },
  { key: "app_date", label: "Application date", placeholder: "DD/MM/YYYY" },
];

export function DraftView({ draft, linkStatus, onChange, onOpenSource }: Props) {
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [letter, setLetter] = useState<LetterFields>(draft.letter ?? {});

  const stats = useMemo(() => ({
    total: draft.items.length,
    input: draft.items.filter((i) => i.confidence === "low" || i.reply.includes("[●]")).length,
    review: draft.items.filter((i) => i.confidence === "medium").length,
  }), [draft.items]);

  const saveItem = async (no: string, text: string) => {
    onChange(await api.editDraft(draft.id, { items: { [no]: text } }));
  };
  const saveLetter = async () => {
    try {
      onChange(await api.editDraft(draft.id, { letter }));
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not save.");
    }
  };
  const copyAll = async () => {
    const res = await fetch(api.draftExportUrl(draft.id, "txt"));
    await navigator.clipboard.writeText(await res.text());
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <section className="card" aria-labelledby="draft-h">
      <div className="card-head">
        <div>
          <h2 id="draft-h">Draft reply</h2>
          <p className="muted small">
            {draft.meta.reg_no || "Offline application"} · received {draft.meta.date_received || "—"} · {draft.pages} page{draft.pages > 1 ? "s" : ""} ·
            replying in {draft.reply_language === "hi" ? "Hindi" : "English"} · {formatDate(draft.created_at)}
          </p>
          {draft.topic && <p className="topic">📌 {draft.topic}</p>}
        </div>
        <div className="actions">
          <a className="btn" href={api.draftExportUrl(draft.id, "docx")} download>Download Word (.docx)</a>
          <button className="btn btn-secondary" onClick={copyAll}>{copied ? "Copied ✓" : "Copy as text"}</button>
        </div>
      </div>

      {draft.warnings.map((w) => <p key={w} className="banner banner-warn" role="status">{w}</p>)}
      {error && <p className="banner banner-error" role="alert">{error}</p>}

      <div className="draft-stats">
        <span className="stat"><strong>{stats.total}</strong> question{stats.total !== 1 ? "s" : ""}</span>
        <span className={`stat ${stats.input ? "stat-bad" : "stat-ok"}`}><strong>{stats.input}</strong> need CPIO input</span>
        <span className={`stat ${stats.review ? "stat-warn" : "stat-ok"}`}><strong>{stats.review}</strong> to double-check</span>
      </div>
      <p className="muted small">
        Drafts are generated only from past TRAI replies and the approved link list. Review every answer and fill in the
        <code> [●] </code> blanks before sending.
      </p>

      <fieldset className="letter-form">
        <legend>Letter details</legend>
        {FIELDS.map((f) => (
          <label key={f.key}>{f.label}
            <input value={letter[f.key] ?? ""} placeholder={f.placeholder}
                   onChange={(e) => setLetter({ ...letter, [f.key]: e.target.value })} onBlur={saveLetter} />
          </label>
        ))}
        <label className="check wide">
          <input type="checkbox" checked={letter.offline === "1"}
                 onChange={(e) => { const next = { ...letter, offline: e.target.checked ? "1" : "" }; setLetter(next); api.editDraft(draft.id, { letter: next }).then(onChange).catch(() => setError("Could not save.")); }} />
          Paper (offline) application — use the “received in TRAI” wording
        </label>
        <label className="wide">Applicant name &amp; address
          <textarea rows={2} value={letter.applicant ?? ""} placeholder="As shown on the RTI portal"
                    onChange={(e) => setLetter({ ...letter, applicant: e.target.value })} onBlur={saveLetter} />
        </label>
      </fieldset>

      <table className="reply-table">
        <caption className="sr-only">Replies by question</caption>
        <thead><tr><th scope="col" className="sno">S.No.</th><th scope="col">Reply</th></tr></thead>
        <tbody>
          {draft.items.map((it) => (
            <QuestionCard key={it.no} item={it} linkStatus={linkStatus} onSave={saveItem} onOpenSource={onOpenSource} />
          ))}
        </tbody>
      </table>

      {draft.appellate && (
        <div className="appellate">
          <h3>Appellate Authority paragraph <span className="muted small">(copied from the latest past reply — verify it is current)</span></h3>
          <p>{draft.appellate}</p>
        </div>
      )}
    </section>
  );
}
