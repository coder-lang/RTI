import type { Health } from "../types";
import type { View } from "../hooks/useRoute";

const TABS: { view: View; label: string; icon: string }[] = [
  { view: "draft", label: "Draft RTI reply", icon: "✍️" },
  { view: "check", label: "Guideline check", icon: "✅" },
  { view: "library", label: "Reference library", icon: "📚" },
];

interface Props {
  health: Health | null;
  view: View;
  onNavigate: (v: View) => void;
}

export function Header({ health, view, onNavigate }: Props) {
  return (
    <header className="hero-banner">
      <div className="hero-inner">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M9 11l3 3L22 4" /><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />
            </svg>
          </span>
          <div>
            <h1>RTI Reply Assistant</h1>
            <p>Draft replies to RTI applications from past TRAI replies, and audit documents against a guideline.</p>
          </div>
        </div>
        <nav className="tabs" aria-label="Sections">
          {TABS.map((t) => (
            <button key={t.view} className={`tab${view === t.view ? " active" : ""}`} aria-current={view === t.view ? "page" : undefined}
                    onClick={() => onNavigate(t.view)}>
              <span aria-hidden="true">{t.icon}</span> {t.label}
            </button>
          ))}
        </nav>
      </div>
      {health && !health.ai_configured && (
        <div role="alert" className="banner banner-error hero-alert">
          The AI service is not configured on the server (missing: {health.missing_config.join(", ")}).
        </div>
      )}
    </header>
  );
}
