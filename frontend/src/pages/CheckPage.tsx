import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { FailedCard } from "../components/FailedCard";
import { GuidelineCard } from "../components/GuidelineCard";
import { Steps } from "../components/Steps";
import { HistoryList } from "../components/HistoryList";
import { ProgressCard } from "../components/ProgressCard";
import { ResultsView } from "../components/ResultsView";
import { UploadCard } from "../components/UploadCard";
import { isActive } from "../format";
import { usePolling } from "../hooks/usePolling";
import type { Analysis } from "../types";

interface Props {
  activeId: string | null;
  navigate: (id: string | null) => void;
}

export default function CheckPage({ activeId, navigate }: Props) {
  const [actionError, setActionError] = useState("");

  const health = usePolling(api.health, 30000);
  const guidelineReady = (g: { status: string } | null) => g?.status === "ready";
  const [gPoll, setGPoll] = useState(2000);
  const guideline = usePolling(api.guideline, gPoll);
  useEffect(() => setGPoll(guidelineReady(guideline.data) ? 60000 : 2000), [guideline.data]);

  const history = usePolling(api.list, 5000);

  const fetchActive = useCallback(() => (activeId ? api.get(activeId) : Promise.resolve(null as Analysis | null)), [activeId]);
  const [aPoll, setAPoll] = useState(1500);
  const current = usePolling(fetchActive, aPoll, !!activeId, [activeId]);
  const analysis = activeId ? (current.data as Analysis | null) : null;
  useEffect(() => setAPoll(analysis && !isActive(analysis.status) ? 60000 : 1500), [analysis]);

  const upload = async (file: File) => {
    setActionError("");
    const a = await api.upload(file);
    current.setData(a);
    navigate(a.id);
    history.refresh();
  };
  const retry = async () => {
    if (!analysis) return;
    try {
      current.setData(await api.retry(analysis.id));
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Retry failed.");
    }
  };
  const remove = async (id: string) => {
    try {
      await api.remove(id);
      if (id === activeId) navigate(null);
      history.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Delete failed.");
    }
  };

  const ready = guidelineReady(guideline.data);
  const loadError = activeId && current.error;

  return (
    <>
      <div className="page-steps"><Steps guideline={guideline.data} hasAnalysis={!!analysis} /></div>
      <main className="layout">
        <aside className="side">
          <GuidelineCard info={guideline.data} onRetry={() => api.retryGuideline().then(guideline.refresh)} />
          <UploadCard
            disabled={!health.data?.ai_configured}
            disabledReason={!health.data?.ai_configured ? "The AI service is not configured." : !ready ? "The guideline is still being prepared — you can upload now and the check will start automatically." : undefined}
            onSubmit={upload}
          />
          <HistoryList
            items={history.data ?? []}
            activeId={activeId}
            onOpen={navigate}
            onDelete={remove}
          />
        </aside>
        <div className="main">
          {actionError && <p role="alert" className="banner banner-error">{actionError}</p>}
          {!activeId && (
            <section className="card welcome">
              <h2>How it works</h2>
              <div className="how">
                <div className="how-step"><span className="how-ico" aria-hidden="true">📘</span><h3>1 · Learn the guideline</h3>
                  <p>The guideline is read with OCR and its mandatory requirements are extracted once, then reused.</p></div>
                <div className="how-step"><span className="how-ico" aria-hidden="true">📤</span><h3>2 · Upload a document</h3>
                  <p>Drop in the PDF to be reviewed — hundreds of pages are fine.</p></div>
                <div className="how-step"><span className="how-ico" aria-hidden="true">🔍</span><h3>3 · Review the findings</h3>
                  <p>Each requirement is audited with an evidence quote and page reference. Export to CSV.</p></div>
              </div>
            </section>
          )}
          {loadError && !analysis && (
            <p role="alert" className="banner banner-error">{current.error}</p>
          )}
          {analysis && isActive(analysis.status) && <ProgressCard a={analysis} />}
          {analysis && (analysis.status === "failed" || analysis.status === "interrupted") && (
            <FailedCard a={analysis} onRetry={retry} />
          )}
          {analysis && analysis.status === "completed" && <ResultsView a={analysis} />}
        </div>
      </main>
      <footer className="app-footer">Results are AI-assisted and should be reviewed by a subject-matter expert.</footer>
    </>
  );
}
