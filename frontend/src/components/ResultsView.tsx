import { api } from "../api";
import { formatDate } from "../format";
import type { Analysis } from "../types";
import { FindingsTable } from "./FindingsTable";
import { SummaryCards } from "./SummaryCards";

export function ResultsView({ a }: { a: Analysis }) {
  return (
    <section className="card" aria-labelledby="res-h">
      <div className="card-head">
        <div>
          <h2 id="res-h">Compliance findings</h2>
          <p className="muted small">{a.filename} · {a.pages} pages · {formatDate(a.created_at)}</p>
        </div>
        <a className="btn btn-secondary" href={api.exportUrl(a.id)} download>Export CSV</a>
      </div>
      {a.warnings.map((w) => <p key={w} className="banner banner-warn" role="status">{w}</p>)}
      {a.summary && <SummaryCards s={a.summary} />}
      <FindingsTable findings={a.findings} />
      <p className="muted small done-caption">Guideline verification completed.</p>
    </section>
  );
}
