import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import { api } from "../api";
import { completed, guideline } from "../test/fixtures";

const health = { ok: true, ai_configured: true, guideline: "ready", missing_config: [] };

beforeEach(() => {
  window.location.hash = "#/check";
  vi.spyOn(api, "health").mockResolvedValue(health);
  vi.spyOn(api, "guideline").mockResolvedValue(guideline);
  vi.spyOn(api, "list").mockResolvedValue([]);
});
afterEach(() => vi.restoreAllMocks());

describe("Guideline check page (inside the app shell)", () => {
  it("shows the landing state", async () => {
    render(<App />);
    expect(await screen.findByText("How it works")).toBeInTheDocument();
    expect(await screen.findByText(/mandatory requirements extracted/)).toBeInTheDocument();
  });

  it("warns when the AI service is not configured", async () => {
    vi.spyOn(api, "health").mockResolvedValue({ ...health, ai_configured: false, missing_config: ["AZURE_OPENAI_API_KEY"] });
    render(<App />);
    expect(await screen.findByText(/AZURE_OPENAI_API_KEY/)).toBeInTheDocument();
  });

  it("uploads, polls progress, then shows results", async () => {
    const running = { ...completed, status: "auditing" as const, stage: "Checking requirements…", progress: { done: 1, total: 2 }, findings: [], summary: null };
    vi.spyOn(api, "upload").mockResolvedValue({ ...running, status: "queued" });
    vi.spyOn(api, "get").mockResolvedValueOnce(running).mockResolvedValue(completed);
    render(<App />);
    await userEvent.upload(await screen.findByLabelText("PDF file"), new File(["%PDF"], "dpr.pdf", { type: "application/pdf" }));
    await userEvent.click(screen.getByRole("button", { name: "Run compliance check" }));
    expect(await screen.findByText(/Checking dpr.pdf/)).toBeInTheDocument();
    expect(window.location.hash).toBe("#/a/abc123");
    expect(await screen.findByText("Compliance findings", {}, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getByText(/station plan/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Export CSV" })).toHaveAttribute("href", "api/analyses/abc123/export.csv");
  });

  it("reopens an analysis straight from the URL (survives refresh)", async () => {
    window.location.hash = "#/a/abc123";
    vi.spyOn(api, "get").mockResolvedValue(completed);
    render(<App />);
    expect(await screen.findByText("Compliance findings")).toBeInTheDocument();
  });

  it("offers to re-run an interrupted check", async () => {
    window.location.hash = "#/a/abc123";
    vi.spyOn(api, "get").mockResolvedValue({ ...completed, status: "interrupted", findings: [], summary: null });
    const retry = vi.spyOn(api, "retry").mockResolvedValue({ ...completed, status: "queued" });
    render(<App />);
    expect(await screen.findByText(/server restarted/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Run again" }));
    expect(retry).toHaveBeenCalledWith("abc123");
  });

  it("shows failures with the server's reason", async () => {
    window.location.hash = "#/a/abc123";
    vi.spyOn(api, "get").mockResolvedValue({ ...completed, status: "failed", error: "The PDF is password-protected.", findings: [], summary: null });
    render(<App />);
    expect(await screen.findByText("The PDF is password-protected.")).toBeInTheDocument();
  });

  it("shows an error when an analysis id does not exist", async () => {
    window.location.hash = "#/a/missing";
    vi.spyOn(api, "get").mockRejectedValue(new Error("Analysis not found."));
    render(<App />);
    await waitFor(() => expect(screen.getAllByRole("alert").some((e) => /not found/.test(e.textContent ?? ""))).toBe(true));
  });
});
