import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import { api } from "../api";
import { draft, library } from "../test/fixtures";
import { filterPrecedents } from "./LibraryPage";

const health = { ok: true, ai_configured: true, guideline: "ready", missing_config: [] };
beforeEach(() => {
  window.location.hash = "";
  vi.spyOn(api, "health").mockResolvedValue(health);
  vi.spyOn(api, "library").mockResolvedValue(library);
  vi.spyOn(api, "drafts").mockResolvedValue([]);
});
afterEach(() => vi.restoreAllMocks());

describe("navigation", () => {
  it("opens on the Draft tab and switches sections", async () => {
    render(<App />);
    expect(await screen.findByText("Draft a reply in minutes")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Draft RTI reply/ })).toHaveAttribute("aria-current", "page");
    vi.spyOn(api, "guideline").mockResolvedValue({ status: "ready", message: "", error: "", pages: 1, requirement_count: 2, filename: "g.pdf", requirements: [] });
    vi.spyOn(api, "list").mockResolvedValue([]);
    await userEvent.click(screen.getByRole("button", { name: /Guideline check/ }));
    expect(window.location.hash).toBe("#/check");
    expect(await screen.findByText("Reference guideline")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Reference library/ }));
    expect(window.location.hash).toBe("#/library");
    expect(await screen.findByText(/past TRAI replies ·/)).toBeInTheDocument();
  });
});

describe("Draft page", () => {
  it("shows the library state and uploads with the chosen reply language", async () => {
    const running = { ...draft, status: "drafting" as const, stage: "Drafting replies…", progress: { done: 1, total: 2 }, items: [] };
    const create = vi.spyOn(api, "createDraft").mockResolvedValue({ ...running, status: "queued" });
    vi.spyOn(api, "draft").mockResolvedValueOnce(running).mockResolvedValue(draft);
    render(<App />);
    expect(await screen.findByText(/past TRAI replies and/)).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Reply language"), "hi");
    await userEvent.upload(screen.getByLabelText("PDF file"), new File(["%PDF"], "app.pdf", { type: "application/pdf" }));
    await userEvent.click(screen.getByRole("button", { name: "Draft the reply" }));
    expect(create).toHaveBeenCalledWith(expect.any(File), "hi");
    expect(await screen.findByText(/Drafting reply for/)).toBeInTheDocument();
    expect(window.location.hash).toBe("#/draft/d1");
    expect(await screen.findByRole("heading", { name: "Draft reply" }, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getAllByRole("row", { name: /Question/ })).toHaveLength(2);
  });

  it("reopens a draft from the URL after a refresh", async () => {
    window.location.hash = "#/draft/d1";
    vi.spyOn(api, "draft").mockResolvedValue(draft);
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Draft reply" })).toBeInTheDocument();
  });

  it("offers a re-run for interrupted or failed drafts", async () => {
    window.location.hash = "#/draft/d1";
    vi.spyOn(api, "draft").mockResolvedValue({ ...draft, status: "interrupted", items: [] });
    const retry = vi.spyOn(api, "retryDraft").mockResolvedValue({ ...draft, status: "queued", items: [] });
    render(<App />);
    expect(await screen.findByText(/server restarted/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Run again" }));
    expect(retry).toHaveBeenCalledWith("d1");
  });

  it("shows the reason when a draft failed", async () => {
    window.location.hash = "#/draft/d1";
    vi.spyOn(api, "draft").mockResolvedValue({ ...draft, status: "failed", error: "No readable text was found in this PDF.", items: [] });
    render(<App />);
    expect(await screen.findByText(/No readable text/)).toBeInTheDocument();
  });

  it("warns when the library failed to build", async () => {
    vi.spyOn(api, "library").mockResolvedValue({ ...library, status: "error", error: "RTI reference files not found" });
    render(<App />);
    expect(await screen.findByText(/RTI reference files not found/)).toBeInTheDocument();
  });

  it("offers previous drafts in a dropdown, opens one, and deletes it after confirmation", async () => {
    vi.spyOn(api, "drafts").mockResolvedValue([
      { id: "d1", filename: "app.pdf", created_at: draft.created_at, status: "completed", topic: "spam calls", questions: 2, reg_no: "TRAOI/R/E/25/00999" },
      { id: "d2", filename: "second.pdf", created_at: draft.created_at, status: "completed", topic: "tariffs", questions: 1, reg_no: "" }]);
    vi.spyOn(api, "draft").mockResolvedValue(draft);
    const del = vi.spyOn(api, "removeDraft").mockResolvedValue(undefined);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<App />);
    const pick = await screen.findByRole("combobox", { name: "Open a previous draft" });
    expect(screen.getByRole("option", { name: /TRAOI\/R\/E\/25\/00999 · .* · 2 questions/ })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /second\.pdf · .* · 1 question · tariffs/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Delete draft/ })).toBeNull();      // nothing selected yet
    await userEvent.selectOptions(pick, "d1");
    await userEvent.click(await screen.findByRole("button", { name: /Delete draft/ }));
    await waitFor(() => expect(del).toHaveBeenCalledWith("d1"));
  });
});

describe("Paste text", () => {
  it("drafts from pasted text, with the language choice", async () => {
    const create = vi.spyOn(api, "createDraftFromText").mockResolvedValue({ ...draft, status: "queued", items: [] });
    vi.spyOn(api, "draft").mockResolvedValue(draft);
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Paste text" }));
    const go = screen.getByRole("button", { name: "Draft the reply" });
    expect(go).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Paste the RTI application text"), "short");
    expect(go).toBeDisabled();
    expect(screen.getByText(/at least 20 needed/)).toBeInTheDocument();
    await userEvent.clear(screen.getByLabelText("Paste the RTI application text"));
    await userEvent.type(screen.getByLabelText("Paste the RTI application text"), "  How can I stop spam calls on my number?  ");
    await userEvent.selectOptions(screen.getByLabelText("Reply language"), "en");
    await userEvent.click(go);
    expect(create).toHaveBeenCalledWith("How can I stop spam calls on my number?", "en");
    expect(window.location.hash).toBe("#/draft/d1");
    expect(await screen.findByRole("heading", { name: "Draft reply" })).toBeInTheDocument();
  });

  it("shows server errors", async () => {
    vi.spyOn(api, "createDraftFromText").mockRejectedValue(new Error("The AI service is not configured on the server."));
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Paste text" }));
    await userEvent.type(screen.getByLabelText("Paste the RTI application text"), "A long enough RTI question text here");
    await userEvent.click(screen.getByRole("button", { name: "Draft the reply" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/not configured/);
  });
});

describe("Library page", () => {
  beforeEach(() => { window.location.hash = "#/library"; });

  it("lists and filters past replies", async () => {
    render(<App />);
    expect(await screen.findByText("Measures against spam/UCC")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Search past replies"), "tariff");
    expect(screen.queryByText("Measures against spam/UCC")).not.toBeInTheDocument();
    expect(screen.getByText("Tariff hike criteria")).toBeInTheDocument();
  });

  it("shows a reply with its original PDF link", async () => {
    vi.spyOn(api, "precedent").mockResolvedValue({ id: "RTI-7", file: "RTI-7.pdf", language: "en", reg_no: "R1", date_received: "", reply_date: "", file_no: "RT-2/7/(456)/2025-RTI", theme: "Spam", summary: "TCCCPR", excel_rows: [7], request_text: "THE APPLICATION", reply_text: "THE REPLY", urls_in_reply: [] });
    render(<App />);
    await userEvent.click(await screen.findByText("Measures against spam/UCC"));
    expect(await screen.findByText("THE REPLY")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Open original PDF/ })).toHaveAttribute("href", "api/rti/library/RTI-7/pdf");
  });

  it("shows link health and re-checks", async () => {
    const check = vi.spyOn(api, "checkLinks").mockResolvedValue(undefined);
    render(<App />);
    await userEvent.click(await screen.findByRole("tab", { name: "Links to share" }));
    expect(screen.getByText(/1 link return 404/)).toBeInTheDocument();
    expect(screen.getByText(/link verified/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Re-check links" }));
    expect(check).toHaveBeenCalled();
  });

  it("opens a source directly from a draft question (deep link)", async () => {
    window.location.hash = "#/library/RTI-7";
    vi.spyOn(api, "precedent").mockResolvedValue({ id: "RTI-7", file: "RTI-7.pdf", language: "en", reg_no: "", date_received: "", reply_date: "", file_no: "", theme: "", summary: "", excel_rows: [], request_text: "", reply_text: "DEEP", urls_in_reply: [] });
    render(<App />);
    expect(await screen.findByText("DEEP")).toBeInTheDocument();
  });

  it("filterPrecedents is case-insensitive and empty-safe", () => {
    const items = library.precedents_list;
    expect(filterPrecedents(items, "")).toHaveLength(2);
    expect(filterPrecedents(items, "SPAM").map((p) => p.id)).toEqual(["RTI-7"]);
    expect(filterPrecedents(items, "zzz")).toEqual([]);
  });
});
