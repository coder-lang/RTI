import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { LinkChip } from "../components/LinkChip";
import { usePolling } from "../hooks/usePolling";
import type { PrecedentDetail } from "../types";

export function filterPrecedents<T extends { id: string; theme: string; preview?: string; reg_no: string }>(items: T[], q: string): T[] {
  const s = q.trim().toLowerCase();
  return s ? items.filter((p) => `${p.id} ${p.theme} ${p.preview ?? ""} ${p.reg_no}`.toLowerCase().includes(s)) : items;
}

interface Props {
  activeId: string | null;
  navigate: (id: string | null) => void;
}

export default function LibraryPage({ activeId, navigate }: Props) {
  const [tab, setTab] = useState<"replies" | "links">("replies");
  const [query, setQuery] = useState("");
  const lib = usePolling(api.library, 4000);
  const [detail, setDetail] = useState<PrecedentDetail | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    setDetail(null);
    setErr("");
    if (activeId) api.precedent(activeId).then(setDetail).catch((e) => setErr(e.message));
  }, [activeId]);

  const rows = useMemo(() => filterPrecedents(lib.data?.precedents_list ?? [], query), [lib.data, query]);
  const links = lib.data?.urls ?? [];
  const broken = links.filter((l) => l.status === "broken").length;
  const unverified = links.filter((l) => l.status === "unverified").length;

  const recheck = async () => {
    await api.checkLinks();
    lib.refresh();
  };

  if (lib.data && lib.data.status !== "ready") {
    return (
      <main className="layout single">
        <section className="card">
          <h2>Reference library</h2>
          {lib.data.status === "error"
            ? <p role="alert" className="error-text">{lib.data.error}</p>
            : <p className="muted" role="status">{lib.data.message || "Preparing the library (first run only)…"}</p>}
        </section>
      </main>
    );
  }

  return (
    <main className="layout single">
      <div className="main">
        <section className="card">
          <div className="card-head">
            <div>
              <h2>Reference library</h2>
              <p className="muted small">{lib.data?.precedents ?? "…"} past TRAI replies · {links.length} links TRAI has shared · {lib.data?.excel_rows ?? "…"} Excel entries</p>
            </div>
            <div className="seg-tabs" role="tablist">
              <button role="tab" aria-selected={tab === "replies"} className={tab === "replies" ? "active" : ""} onClick={() => setTab("replies")}>Past replies</button>
              <button role="tab" aria-selected={tab === "links"} className={tab === "links" ? "active" : ""} onClick={() => setTab("links")}>Links to share</button>
            </div>
          </div>

          {tab === "replies" && (
            <>
              <input type="search" aria-label="Search past replies" placeholder="Search by topic, reg. no…" value={query} onChange={(e) => setQuery(e.target.value)} />
              {rows.length === 0 ? <p className="muted empty">No replies match.</p> : (
                <ul className="lib-list">
                  {rows.map((p) => (
                    <li key={p.id} className={p.id === activeId ? "active" : ""}>
                      <button onClick={() => navigate(p.id === activeId ? null : p.id)} aria-expanded={p.id === activeId}>
                        <span className="fid">{p.id}</span>
                        <span className="lib-main">
                          <strong>{p.theme || "(no matching Excel row)"}</strong>
                          <span className="muted small">{p.preview}…</span>
                        </span>
                        <span className="muted small">{p.language === "hi" ? "हिन्दी" : "EN"}</span>
                      </button>
                      {p.id === activeId && (
                        <div className="lib-detail">
                          {err && <p role="alert" className="error-text">{err}</p>}
                          {!detail && !err && <p className="muted">Loading…</p>}
                          {detail && (
                            <>
                              <p className="muted small">
                                {detail.reg_no && <>Reg. {detail.reg_no} · </>}{detail.file_no && <>F.No. {detail.file_no} · </>}
                                <a href={api.precedentPdfUrl(detail.id)} target="_blank" rel="noopener noreferrer">Open original PDF ↗</a>
                              </p>
                              {detail.summary && <p className="note small">📋 Excel summary: {detail.summary}</p>}
                              <h3>Application</h3>
                              <pre className="doc-text">{detail.request_text || "(request not included in this file)"}</pre>
                              <h3>TRAI's reply</h3>
                              <pre className="doc-text">{detail.reply_text}</pre>
                            </>
                          )}
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </>
          )}

          {tab === "links" && (
            <>
              <div className="toolbar">
                <p className="muted small">
                  {broken > 0 ? `${broken} link${broken > 1 ? "s" : ""} return 404 — not offered in new drafts. ` : "Only these links can appear in a draft. "}
                  {unverified > 0 && `${unverified} could not be verified from the server (often bot-blocking) — open them to confirm.`}
                </p>
                <button className="btn btn-secondary" onClick={recheck} disabled={lib.data?.url_check_running}>
                  {lib.data?.url_check_running ? "Checking…" : "Re-check links"}
                </button>
              </div>
              <table className="link-table">
                <thead><tr><th>Link</th><th>Used for</th><th>Source</th></tr></thead>
                <tbody>
                  {links.map((l) => (
                    <tr key={l.url}>
                      <td><LinkChip url={l.url} status={l.status} /></td>
                      <td>{l.label || "—"}</td>
                      <td className="muted small">{l.sources.slice(0, 3).join(", ")}{l.sources.length > 3 ? ` +${l.sources.length - 3}` : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
