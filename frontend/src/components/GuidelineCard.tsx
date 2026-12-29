import { useState } from "react";
import type { GuidelineInfo } from "../types";

interface Props {
  info: GuidelineInfo | null;
  onRetry: () => void;
}

export function GuidelineCard({ info, onRetry }: Props) {
  const [open, setOpen] = useState(false);
  if (!info) return <section className="card"><p className="muted">Loading guideline…</p></section>;
  const ready = info.status === "ready";
  return (
    <section className="card" aria-labelledby="guideline-h">
      <div className="card-head">
        <h2 id="guideline-h">Reference guideline</h2>
        <span className={`pill pill-${info.status}`}>
          {ready ? "Ready" : info.status === "error" ? "Error" : "Preparing…"}
        </span>
      </div>
      <p className="muted">{info.filename}</p>
      {ready && (
        <>
          <p>
            <strong>{info.requirement_count}</strong> mandatory requirements extracted from{" "}
            <strong>{info.pages}</strong> pages.
          </p>
          <button className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
            {open ? "Hide requirements" : "View requirements"}
          </button>
          {open && (
            <ol className="req-list">
              {info.requirements?.map((r) => (
                <li key={r.id}>
                  {r.section && <span className="tag">{r.section}</span>} {r.text}
                </li>
              ))}
            </ol>
          )}
        </>
      )}
      {info.status === "processing" && (
        <p className="muted" role="status">
          {info.message || "Reading the guideline (first run only, ~1 minute)…"}
        </p>
      )}
      {info.status === "error" && (
        <>
          <p role="alert" className="error-text">{info.error}</p>
          {info.excerpt && (
            <label className="excerpt">
              Guideline text read (first 2000 characters) — for debugging
              <textarea readOnly rows={8} value={info.excerpt} />
            </label>
          )}
          <button onClick={onRetry}>Retry</button>
        </>
      )}
    </section>
  );
}
