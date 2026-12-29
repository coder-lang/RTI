export type FindingStatus = "satisfied" | "partial" | "not_satisfied" | "error";
export type AnalysisStatus = "queued" | "extracting" | "auditing" | "completed" | "failed" | "interrupted";

export interface Requirement {
  id: string;
  text: string;
  section: string;
}

export interface GuidelineInfo {
  status: "idle" | "processing" | "ready" | "error";
  message: string;
  error: string;
  pages: number;
  requirement_count: number;
  filename: string;
  requirements?: Requirement[];
  excerpt?: string;
}

export interface Finding {
  id: string;
  requirement: string;
  section: string;
  status: FindingStatus;
  evidence: string;
  pages: number[];
  reason: string;
}

export interface Summary {
  total: number;
  satisfied: number;
  partial: number;
  not_satisfied: number;
  error: number;
  score: number;
}

export interface Analysis {
  id: string;
  filename: string;
  size_bytes: number;
  created_at: string;
  status: AnalysisStatus;
  stage: string;
  progress: { done: number; total: number };
  pages: number;
  warnings: string[];
  findings: Finding[];
  summary: Summary | null;
  error: string;
}

export type AnalysisListItem = Pick<Analysis, "id" | "filename" | "created_at" | "status" | "pages" | "summary">;

export interface Health {
  ok: boolean;
  ai_configured: boolean;
  guideline: string;
  missing_config: string[];
}

// ---------------------------------------------------------------- RTI drafting
export type Confidence = "high" | "medium" | "low";
export type DraftStatus = "queued" | "reading" | "drafting" | "completed" | "failed" | "interrupted";

export interface DraftItem {
  exact?: boolean;
  no: string;
  question: string;
  reply: string;
  original_reply: string;
  sources: string[];
  urls: string[];
  confidence: Confidence;
  support: "direct" | "analogous" | "none";
  needs_input: boolean;
  note: string;
  warnings: string[];
  edited: boolean;
  unfilled: number;
  similar: { id: string; theme: string }[];
}

export interface LetterFields {
  file_no?: string;
  date?: string;
  applicant?: string;
  cpio_name?: string;
  reg_no?: string;
  app_date?: string;
  offline?: string;
}

export interface Draft {
  id: string;
  filename: string;
  created_at: string;
  status: DraftStatus;
  stage: string;
  progress: { done: number; total: number };
  app_language: "en" | "hi";
  reply_language: "en" | "hi";
  meta: { reg_no?: string; date_received?: string; transferred_from?: string; life_liberty?: boolean };
  topic: string;
  pages: number;
  warnings: string[];
  items: DraftItem[];
  appellate: string;
  letter: LetterFields;
  error: string;
}

export interface DraftListItem {
  id: string;
  filename: string;
  created_at: string;
  status: DraftStatus;
  topic: string;
  questions: number;
  reg_no: string;
}

export interface PrecedentSummary {
  id: string;
  file: string;
  language: "en" | "hi";
  reg_no: string;
  date_received: string;
  reply_date: string;
  theme: string;
  summary: string;
  excel_rows: number[];
  urls: string[];
  preview: string;
}

export interface PrecedentDetail extends Omit<PrecedentSummary, "urls" | "preview" | "summary"> {
  file_no: string;
  summary: string;
  request_text: string;
  reply_text: string;
  urls_in_reply: string[];
}

export interface LinkRow {
  url: string;
  label: string;
  sources: string[];
  status: "ok" | "broken" | "unverified" | "unchecked";
  http: number | null;
  checked_at: number | null;
}

export interface Library {
  status: "idle" | "processing" | "ready" | "error";
  message: string;
  error: string;
  precedents: number;
  excel_rows: number;
  precedents_list: PrecedentSummary[];
  excel: { row: number; theme: string; response: string; urls: string[] }[];
  urls: LinkRow[];
  url_check_running: boolean;
}
