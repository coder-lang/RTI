import type { Analysis } from "../types";

interface Props {
  a: Analysis;
  onRetry: () => void;
}

export function FailedCard({ a, onRetry }: Props) {
  const interrupted = a.status === "interrupted";
  return (
    <section className="card">
      <h2>{interrupted ? "This check was interrupted" : "This check could not be completed"}</h2>
      <p className="error-text" role="alert">
        {interrupted ? "The server restarted while this check was running." : a.error || "Unknown error."}
      </p>
      <button className="btn" onClick={onRetry}>Run again</button>
    </section>
  );
}
