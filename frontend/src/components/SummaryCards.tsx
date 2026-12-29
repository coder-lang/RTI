import type { Summary } from "../types";

const ITEMS = [
  { key: "satisfied", label: "Satisfied", icon: "✓" },
  { key: "partial", label: "Partially satisfied", icon: "◐" },
  { key: "not_satisfied", label: "Not satisfied", icon: "✕" },
  { key: "error", label: "Needs review", icon: "!" },
] as const;

export function SummaryCards({ s }: { s: Summary }) {
  const R = 44;
  const C = 2 * Math.PI * R;
  const tone = s.score >= 75 ? "good" : s.score >= 40 ? "mid" : "low";
  const pct = (n: number) => (s.total ? (n / s.total) * 100 : 0);
  return (
    <div className="summary">
      <div className={`score score-${tone}`} role="img" aria-label={`Compliance score ${s.score} percent`}>
        <svg viewBox="0 0 100 100" width="132" height="132" aria-hidden="true">
          <circle cx="50" cy="50" r={R} className="ring-bg" />
          <circle cx="50" cy="50" r={R} className="ring-fg" strokeDasharray={`${(s.score / 100) * C} ${C}`}
                  transform="rotate(-90 50 50)" />
        </svg>
        <div className="score-num"><strong>{s.score}%</strong><span>compliance</span></div>
      </div>
      <div className="summary-main">
        <div
          className="stack"
          role="img"
          aria-label={`${s.satisfied} satisfied, ${s.partial} partial, ${s.not_satisfied} not satisfied, ${s.error} need review`}
        >
          {ITEMS.map((i) => s[i.key] > 0 && <span key={i.key} className={`seg seg-${i.key}`} style={{ width: `${pct(s[i.key])}%` }} />)}
        </div>
        <p className="met"><strong>Requirements met:</strong> <span className="met-n">{s.satisfied}/{s.total}</span></p>
        <ul className="counts">
          {ITEMS.map((i) => (
            <li key={i.key} className={`count count-${i.key}`}>
              <span className="count-n">{s[i.key]}</span>
              <span className="count-l"><span aria-hidden="true">{i.icon}</span> {i.label}</span>
            </li>
          ))}
          <li className="count count-total"><span className="count-n">{s.total}</span><span className="count-l">Total requirements</span></li>
        </ul>
        <p className="muted small">Score = (satisfied + ½ × partially satisfied) ÷ requirements checked.</p>
      </div>
    </div>
  );
}
