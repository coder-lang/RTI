import type { AnalysisStatus, FindingStatus } from "./types";

export const STATUS_LABEL: Record<FindingStatus, string> = {
  satisfied: "Satisfied",
  partial: "Partially satisfied",
  not_satisfied: "Not satisfied",
  error: "Needs manual review",
};

export const STATUS_ICON: Record<FindingStatus, string> = {
  satisfied: "✓",
  partial: "◐",
  not_satisfied: "✕",
  error: "!",
};

export const ANALYSIS_LABEL: Record<AnalysisStatus, string> = {
  queued: "Queued",
  extracting: "Reading",
  auditing: "Checking",
  completed: "Completed",
  failed: "Failed",
  interrupted: "Interrupted",
};

export const isActive = (s: AnalysisStatus) => s === "queued" || s === "extracting" || s === "auditing";

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function formatDate(iso: string): string {
  const d = new Date(iso);
  return isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function validatePdf(file: File, maxMb = 100): string | null {
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") return "Please choose a PDF file.";
  if (file.size === 0) return "That file is empty.";
  if (file.size > maxMb * 1024 * 1024) return `File is larger than ${maxMb} MB.`;
  return null;
}
