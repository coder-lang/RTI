import { useRef, useState } from "react";
import { formatBytes, validatePdf } from "../format";

interface Props {
  disabled: boolean;
  disabledReason?: string;
  onSubmit: (file: File) => Promise<void>;
  title?: string;
  hint?: string;
  submitLabel?: string;
  children?: React.ReactNode;
}

export function UploadCard({ disabled, disabledReason, onSubmit, title = "Upload a document",
  hint = "Text-based PDFs up to 100 MB (hundreds of pages are fine).", submitLabel = "Run compliance check", children }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);

  const choose = (f: File | undefined | null) => {
    if (!f) return;
    const problem = validatePdf(f);
    setError(problem ?? "");
    setFile(problem ? null : f);
  };

  const submit = async () => {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      await onSubmit(file);
      setFile(null);
      if (input.current) input.current.value = "";
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card" aria-labelledby="upload-h">
      <h2 id="upload-h">{title}</h2>
      <div
        className={`dropzone${drag ? " drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); }}
      >
        <p>Drag a PDF here, or</p>
        <label className="btn btn-secondary">
          Choose PDF
          <input
            ref={input}
            type="file"
            accept="application/pdf,.pdf"
            aria-label="PDF file"
            hidden
            onChange={(e) => choose(e.target.files?.[0])}
          />
        </label>
        <p className="muted small">{hint}</p>
      </div>
      {children}
      {file && (
        <p className="file-line">
          <strong>{file.name}</strong> <span className="muted">({formatBytes(file.size)})</span>
        </p>
      )}
      {error && <p role="alert" className="error-text">{error}</p>}
      {disabled && disabledReason && <p className="muted small">{disabledReason}</p>}
      <button className="btn" disabled={!file || busy || disabled} onClick={submit}>
        {busy ? "Uploading…" : submitLabel}
      </button>
    </section>
  );
}
