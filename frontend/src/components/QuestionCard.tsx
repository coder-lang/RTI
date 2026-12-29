import { useEffect, useState } from "react";
import type { DraftItem, LinkRow } from "../types";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { LinkChip } from "./LinkChip";

interface Props {
  item: DraftItem;
  linkStatus: Record<string, LinkRow["status"]>;
  onSave: (no: string, text: string) => Promise<void>;
  onOpenSource: (id: string) => void;
}

export function QuestionCard({ item, linkStatus, onSave, onOpenSource }: Props) {
  const [text, setText] = useState(item.reply);
  const [state, setState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [saved, setSaved] = useState(item.reply);
  useEffect(() => { setText(item.reply); setSaved(item.reply); }, [item.reply]);

  const dirty = text !== saved;
  const unfilled = (text.match(/\[●\]/g) ?? []).length;

  const save = async (value = text) => {
    if (value === saved) return;
    setState("saving");
    try {
      await onSave(item.no, value);
      setSaved(value);
      setState("saved");
    } catch {
      setState("error");
    }
  };

  const sources = item.sources.filter((s) => /^RTI-/.test(s));
  const exact = !!item.exact;
  return (
    <tr className={`reply-row reply-${item.confidence}`} aria-label={`Question ${item.no}`}>
      <th scope="row" className="sno">{item.no}</th>
      <td>
        <p className="qtext">{item.question}</p>
        <label className="sr-only" htmlFor={`reply-${item.no}`}>Draft reply</label>
        <textarea
          id={`reply-${item.no}`}
          className="reply-box"
          value={text}
          rows={Math.min(16, Math.max(3, Math.ceil(text.length / 95) + text.split("\n").length))}
          onChange={(e) => { setText(e.target.value); setState("idle"); }}
          onBlur={() => save()}
        />
        <div className="qmeta">
          {exact && <span className="muted small">TRAI's original reply ({item.sources[0]})</span>}
          {!exact && <ConfidenceBadge level={item.confidence} />}
          {item.edited && <span className="edited-tag">edited</span>}
          {unfilled > 0 && <span className="pill pill-idle" role="status">{unfilled} blank{unfilled > 1 ? "s" : ""} [●] to fill in</span>}
          {state === "saving" && <span className="muted small" role="status">Saving…</span>}
          {state === "saved" && !dirty && <span className="muted small" role="status">Saved ✓</span>}
          {state === "error" && <span className="error-text small" role="alert">Could not save — try again.</span>}
          {item.edited && (
            <button className="link" onClick={() => { setText(item.original_reply); save(item.original_reply); }}>Reset to AI draft</button>
          )}
        </div>
        {!exact && item.note && <p className="note small">💡 {item.note}</p>}
        {item.warnings.map((w) => <p key={w} className="banner banner-warn small" role="status">{w}</p>)}
        {!exact && (item.urls.length > 0 || sources.length > 0) && (
          <div className="qsources">
            {item.urls.length > 0 && (
              <div><span className="muted small">Links in this reply:</span>{" "}
                {item.urls.map((u) => <LinkChip key={u} url={u} status={linkStatus[u]} />)}</div>
            )}
            {sources.length > 0 && (
              <div><span className="muted small">Based on:</span>{" "}
                {sources.map((s) => <button key={s} className="src-chip" onClick={() => onOpenSource(s)}>{s}</button>)}</div>
            )}
          </div>
        )}
      </td>
    </tr>
  );
}
