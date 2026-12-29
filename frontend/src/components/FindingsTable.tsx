import { useMemo, useState } from "react";
import { STATUS_LABEL } from "../format";
import type { Finding, FindingStatus } from "../types";
import { StatusBadge } from "./StatusBadge";

type Filter = "all" | FindingStatus;

export function filterFindings(findings: Finding[], filter: Filter, query: string): Finding[] {
  const q = query.trim().toLowerCase();
  return findings.filter(
    (f) =>
      (filter === "all" || f.status === filter) &&
      (!q || `${f.id} ${f.section} ${f.requirement} ${f.reason} ${f.evidence}`.toLowerCase().includes(q)),
  );
}

export function FindingsTable({ findings }: { findings: Finding[] }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<Set<string>>(new Set());

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: findings.length };
    findings.forEach((f) => (c[f.status] = (c[f.status] ?? 0) + 1));
    return c;
  }, [findings]);
  const rows = useMemo(() => filterFindings(findings, filter, query), [findings, filter, query]);

  const toggle = (id: string) =>
    setOpen((prev) => {
      const n = new Set(prev);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });

  const filters: Filter[] = ["all", "satisfied", "partial", "not_satisfied", "error"];
  return (
    <div>
      <div className="toolbar">
        <div role="group" aria-label="Filter by status" className="chips">
          {filters.map((f) => (
            <button
              key={f}
              className={`chip${filter === f ? " active" : ""}`}
              aria-pressed={filter === f}
              onClick={() => setFilter(f)}
              disabled={f !== "all" && !counts[f]}
            >
              {f === "all" ? "All" : STATUS_LABEL[f]} <span className="chip-n">{counts[f] ?? 0}</span>
            </button>
          ))}
        </div>
        <input
          type="search"
          placeholder="Search requirements…"
          aria-label="Search requirements"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>
      {rows.length === 0 ? (
        <p className="muted empty">No requirements match the current filter.</p>
      ) : (
        <ul className="findings">
          {rows.map((f) => {
            const isOpen = open.has(f.id);
            return (
              <li key={f.id} className={`finding finding-${f.status}`}>
                <button className="finding-head" aria-expanded={isOpen} onClick={() => toggle(f.id)}>
                  <span className="fid">{f.id}</span>
                  <span className="ftext">
                    {f.section && <span className="tag">{f.section}</span>} {f.requirement}
                  </span>
                  <StatusBadge status={f.status} />
                </button>
                {isOpen && (
                  <div className="finding-body">
                    {f.reason && <p><strong>Assessment:</strong> {f.reason}</p>}
                    {f.evidence && (
                      <blockquote>
                        “{f.evidence}”
                        {f.pages.length > 0 && <cite> — page{f.pages.length > 1 ? "s" : ""} {f.pages.join(", ")}</cite>}
                      </blockquote>
                    )}
                    {!f.reason && !f.evidence && <p className="muted">No further detail.</p>}
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
