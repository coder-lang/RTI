import type { Analysis } from "../types";

export function ProgressCard({ a }: { a: Analysis }) {
  const { done, total } = a.progress;
  const pct = total ? Math.round((done / total) * 100) : 0;
  return (
    <section className="card" aria-live="polite">
      <h2>Checking {a.filename}</h2>
      <p className="muted">{a.stage}{a.pages ? ` · ${a.pages} pages read` : ""}</p>
      <div
        className="progress"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={total ? pct : undefined}
        aria-label="Compliance check progress"
      >
        <div className={`progress-bar${total ? "" : " indeterminate"}`} style={{ width: total ? `${pct}%` : "40%" }} />
      </div>
      {total > 0 && <p className="small">{done} of {total} requirements checked ({pct}%)</p>}
      <p className="muted small">You can leave this page — the check continues on the server and results are saved.</p>
    </section>
  );
}
