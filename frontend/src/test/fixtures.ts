import type { Analysis, Draft, DraftItem, Finding, GuidelineInfo, Library } from "../types";

export const finding = (o: Partial<Finding> = {}): Finding => ({
  id: "R1", requirement: "The DPR shall include a station plan.", section: "1.2.5",
  status: "satisfied", evidence: "Station layouts consider pedestrians", pages: [4], reason: "Clearly covered.", ...o,
});

export const guideline: GuidelineInfo = {
  status: "ready", message: "", error: "", pages: 13, requirement_count: 2, filename: "guidelines.pdf",
  requirements: [
    { id: "R1", text: "The DPR shall include a station plan.", section: "1.2.5" },
    { id: "R2", text: "The DPR shall include a disaster plan.", section: "1.2.15" },
  ],
};

export const completed: Analysis = {
  id: "abc123", filename: "dpr.pdf", size_bytes: 1000, created_at: "2026-12-23T10:00:00+00:00",
  status: "completed", stage: "Completed", progress: { done: 2, total: 2 }, pages: 6, warnings: [], error: "",
  findings: [finding(), finding({ id: "R2", status: "not_satisfied", requirement: "The DPR shall include a disaster plan.", evidence: "", pages: [], reason: "Absent." })],
  summary: { total: 2, satisfied: 1, partial: 0, not_satisfied: 1, error: 0, score: 50 },
};

export const draftItem = (o: Partial<DraftItem> = {}): DraftItem => ({
  no: "1", question: "How can I stop spam calls?", reply: "Register on DND via 1909. Count: [●].", original_reply: "Register on DND via 1909. Count: [●].",
  sources: ["RTI-7", "Excel #7"], urls: ["https://www.trai.gov.in/release-publication/regulations"], confidence: "high", support: "direct",
  needs_input: true, note: "Check the count", warnings: [], edited: false, unfilled: 1, similar: [{ id: "RTI-7", theme: "Spam" }], ...o,
});

export const draft: Draft = {
  id: "d1", filename: "app.pdf", created_at: "2026-12-23T10:00:00+00:00", status: "completed", stage: "Completed",
  progress: { done: 2, total: 2 }, app_language: "en", reply_language: "en",
  meta: { reg_no: "TRAOI/R/E/25/00999", date_received: "05/10/2025" }, topic: "spam calls", pages: 2, warnings: [],
  items: [draftItem(), draftItem({ no: "2", question: "Penalty for telemarketers?", reply: "[●] CPIO to provide the information on: penalty", confidence: "low", support: "none", urls: [], sources: [] })],
  appellate: "The Appellate Authority in TRAI under Section 19 (1) is Shri X.", letter: {}, error: "",
};

export const library: Library = {
  status: "ready", message: "", error: "", precedents: 2, excel_rows: 2, url_check_running: false,
  precedents_list: [
    { id: "RTI-7", file: "RTI-7.pdf", language: "en", reg_no: "TRAOI/R/E/25/00662", date_received: "12/09/2025", reply_date: "06-10-2025", theme: "Measures against spam/UCC", summary: "TCCCPR 2018", excel_rows: [7], urls: [], preview: "To curb Unsolicited Commercial Communication" },
    { id: "RTI-9", file: "RTI-9.pdf", language: "en", reg_no: "", date_received: "", reply_date: "", theme: "Tariff hike criteria", summary: "TTO 1999", excel_rows: [9], urls: [], preview: "Tariffs are governed by Telecom Tariff Order" },
  ],
  excel: [],
  urls: [
    { url: "https://www.trai.gov.in/release-publication/regulations", label: "Regulations index", sources: ["Excel #5", "RTI-7"], status: "ok", http: 200, checked_at: 1 },
    { url: "https://trai.gov.in/old.pdf", label: "Old", sources: ["Excel #9"], status: "broken", http: 404, checked_at: 1 },
  ],
};
