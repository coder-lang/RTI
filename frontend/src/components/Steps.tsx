import type { GuidelineInfo } from "../types";

const STEPS = ["Guideline ready", "Upload document", "Review findings"];

export function Steps({ guideline, hasAnalysis }: { guideline: GuidelineInfo | null; hasAnalysis: boolean }) {
  const current = hasAnalysis ? 2 : guideline?.status === "ready" ? 1 : 0;
  return (
    <ol className="steps-light" aria-label="Progress">
      {STEPS.map((s, i) => (
        <li key={s} className={i < current ? "done" : i === current ? "current" : ""} aria-current={i === current ? "step" : undefined}>
          <span className="step-dot">{i < current ? "✓" : i + 1}</span>
          <span>{s}</span>
        </li>
      ))}
    </ol>
  );
}
