import { ANALYSIS_LABEL, formatDate } from "../format";
import type { AnalysisListItem } from "../types";

interface Props {
  items: AnalysisListItem[];
  activeId: string | null;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
}

export function HistoryList({ items, activeId, onOpen, onDelete }: Props) {
  return (
    <section className="card" aria-labelledby="hist-h">
      <h2 id="hist-h">Previous checks</h2>
      {items.length === 0 ? (
        <p className="muted">Nothing yet. Upload a document to get started.</p>
      ) : (
        <ul className="history">
          {items.map((i) => (
            <li key={i.id} className={i.id === activeId ? "active" : ""}>
              <button className="history-open" onClick={() => onOpen(i.id)} aria-current={i.id === activeId}>
                <span className="history-name">{i.filename}</span>
                <span className="muted small">
                  {formatDate(i.created_at)} · {ANALYSIS_LABEL[i.status]}
                  {i.summary ? ` · ${i.summary.score}%` : ""}
                </span>
              </button>
              <button
                className="icon-btn"
                aria-label={`Delete ${i.filename}`}
                title="Delete"
                disabled={i.status === "queued" || i.status === "extracting" || i.status === "auditing"}
                onClick={() => window.confirm(`Delete the check for “${i.filename}”?`) && onDelete(i.id)}
              >
                🗑
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
