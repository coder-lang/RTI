import { useState } from "react";

interface Props {
  disabled: boolean;
  onSubmit: (text: string) => Promise<void>;
  children?: React.ReactNode;
}

export const MIN_CHARS = 20;

export function PasteCard({ disabled, onSubmit, children }: Props) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const ready = text.trim().length >= MIN_CHARS;

  const submit = async () => {
    setBusy(true);
    setError("");
    try {
      await onSubmit(text.trim());
      setText("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not start the draft.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <label className="qlabel" htmlFor="paste-box">Paste the RTI application text</label>
      <textarea id="paste-box" className="reply-box" rows={9} value={text} onChange={(e) => setText(e.target.value)}
                placeholder="Paste the “Information Sought” text, or the whole application / email, in English or Hindi." />
      <p className="muted small">{text.trim().length.toLocaleString()} characters{text.trim().length > 0 && !ready ? ` · at least ${MIN_CHARS} needed` : ""}</p>
      {children}
      {error && <p role="alert" className="error-text">{error}</p>}
      <button className="btn" disabled={!ready || busy || disabled} onClick={submit}>{busy ? "Starting…" : "Draft the reply"}</button>
    </>
  );
}
