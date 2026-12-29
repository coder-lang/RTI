import type { LinkRow } from "../types";

export function LinkChip({ url, status }: { url: string; status?: LinkRow["status"] }) {
  const icon = status === "ok" ? "✓" : status === "broken" ? "✕" : status === "unverified" ? "?" : "•";
  const label = status === "ok" ? "link verified" : status === "broken" ? "link not found (404)"
    : status === "unverified" ? "could not be verified from the server" : "not checked yet";
  return (
    <a className={`link-chip link-${status ?? "unchecked"}`} href={url} target="_blank" rel="noopener noreferrer" title={`${url} (${label})`}>
      <span aria-hidden="true">{icon}</span> {url.replace(/^https?:\/\/(www\.)?/, "")}
      <span className="sr-only"> ({label})</span>
    </a>
  );
}
