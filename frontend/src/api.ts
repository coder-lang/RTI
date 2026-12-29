import type {
  Analysis, AnalysisListItem, Draft, DraftListItem, GuidelineInfo, Health, LetterFields, Library, PrecedentDetail,
} from "./types";

// Relative URLs: works at "/" and behind any reverse-proxy prefix.
const BASE = "api";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "Cannot reach the server. Check your connection and try again.");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

export const api = {
  health: () => call<Health>("/health"),
  guideline: () => call<GuidelineInfo>("/guideline"),
  retryGuideline: () => call<void>("/guideline/retry", { method: "POST" }),
  list: () => call<AnalysisListItem[]>("/analyses"),
  get: (id: string) => call<Analysis>(`/analyses/${encodeURIComponent(id)}`),
  retry: (id: string) => call<Analysis>(`/analyses/${encodeURIComponent(id)}/retry`, { method: "POST" }),
  remove: (id: string) => call<void>(`/analyses/${encodeURIComponent(id)}`, { method: "DELETE" }),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<Analysis>("/analyses", { method: "POST", body: fd });
  },
  // RTI reply drafting
  drafts: () => call<DraftListItem[]>("/drafts"),
  draft: (id: string) => call<Draft>(`/drafts/${encodeURIComponent(id)}`),
  createDraft: (file: File, replyLanguage: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("reply_language", replyLanguage);
    return call<Draft>("/drafts", { method: "POST", body: fd });
  },
  createDraftFromText: (text: string, replyLanguage: string) => {
    const fd = new FormData();
    fd.append("text", text);
    fd.append("reply_language", replyLanguage);
    return call<Draft>("/drafts", { method: "POST", body: fd });
  },
  editDraft: (id: string, body: { items?: Record<string, string>; letter?: LetterFields }) =>
    call<Draft>(`/drafts/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  retryDraft: (id: string) => call<Draft>(`/drafts/${encodeURIComponent(id)}/retry`, { method: "POST" }),
  removeDraft: (id: string) => call<void>(`/drafts/${encodeURIComponent(id)}`, { method: "DELETE" }),
  draftExportUrl: (id: string, fmt: "docx" | "txt") => `${BASE}/drafts/${encodeURIComponent(id)}/export.${fmt}`,
  // Reference library
  library: () => call<Library>("/rti/library"),
  precedent: (id: string) => call<PrecedentDetail>(`/rti/library/${encodeURIComponent(id)}`),
  precedentPdfUrl: (id: string) => `${BASE}/rti/library/${encodeURIComponent(id)}/pdf`,
  checkLinks: () => call<void>("/rti/urls/check", { method: "POST" }),
  exportUrl: (id: string) => `${BASE}/analyses/${encodeURIComponent(id)}/export.csv`,
};
