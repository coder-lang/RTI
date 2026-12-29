import type { Confidence } from "../types";

const LABEL: Record<Confidence, { text: string; icon: string; title: string }> = {
  high: { text: "Matches a past reply", icon: "✓", title: "A past TRAI reply answers the same kind of question." },
  medium: { text: "Similar past reply", icon: "◐", title: "Only a related past reply was found — please check carefully." },
  low: { text: "CPIO input needed", icon: "!", title: "No past reply covers this — the CPIO must provide the answer." },
};

export function ConfidenceBadge({ level }: { level: Confidence }) {
  const l = LABEL[level];
  return (
    <span className={`badge conf-${level}`} title={l.title}>
      <span aria-hidden="true">{l.icon}</span> {l.text}
    </span>
  );
}
