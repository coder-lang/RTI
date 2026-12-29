import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { completed, finding, guideline } from "../test/fixtures";
import { FindingsTable, filterFindings } from "./FindingsTable";
import { GuidelineCard } from "./GuidelineCard";
import { HistoryList } from "./HistoryList";
import { ProgressCard } from "./ProgressCard";
import { SummaryCards } from "./SummaryCards";
import { UploadCard } from "./UploadCard";

describe("FindingsTable", () => {
  const items = [
    finding(),
    finding({ id: "R2", status: "partial", requirement: "Ridership forecast shall be provided.", reason: "Vague", section: "" }),
    finding({ id: "R3", status: "not_satisfied", requirement: "Depot layout shall be given.", evidence: "", pages: [] }),
  ];

  it("filters by status and search (pure fn)", () => {
    expect(filterFindings(items, "partial", "").map((f) => f.id)).toEqual(["R2"]);
    expect(filterFindings(items, "all", "depot").map((f) => f.id)).toEqual(["R3"]);
    expect(filterFindings(items, "satisfied", "depot")).toEqual([]);
  });

  it("filters via chips and shows counts", async () => {
    render(<FindingsTable findings={items} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
    await userEvent.click(screen.getByRole("button", { name: /^Not satisfied/ }));
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByText(/Depot layout/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Needs manual review/ })).toBeDisabled();   // none in that bucket
  });

  it("searches and shows an empty state", async () => {
    render(<FindingsTable findings={items} />);
    await userEvent.type(screen.getByLabelText("Search requirements"), "zzz");
    expect(screen.getByText(/No requirements match/)).toBeInTheDocument();
  });

  it("expands a row to show evidence with page", async () => {
    render(<FindingsTable findings={items} />);
    const row = screen.getAllByRole("button", { expanded: false }).find((b) => b.textContent?.includes("station plan"))!;
    await userEvent.click(row);
    expect(screen.getByText(/Station layouts consider pedestrians/)).toBeInTheDocument();
    expect(screen.getByText(/page 4/)).toBeInTheDocument();
    await userEvent.click(row);
    expect(screen.queryByText(/Station layouts consider/)).not.toBeInTheDocument();
  });
});

describe("SummaryCards", () => {
  it("shows score and counts accessibly", () => {
    render(<SummaryCards s={completed.summary!} />);
    expect(screen.getByRole("img", { name: /score 50 percent/ })).toBeInTheDocument();
    expect(screen.getByText("1/2")).toBeInTheDocument();           // "Requirements met X/Y" like the Streamlit metric
    expect(within(screen.getByText("Total requirements").parentElement!).getByText("2")).toBeInTheDocument();
  });
});

describe("UploadCard", () => {
  it("is disabled until a valid PDF is chosen, then submits it", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<UploadCard disabled={false} onSubmit={onSubmit} />);
    const run = screen.getByRole("button", { name: "Run compliance check" });
    expect(run).toBeDisabled();
    const pdf = new File(["%PDF"], "dpr.pdf", { type: "application/pdf" });
    await userEvent.upload(screen.getByLabelText("PDF file"), pdf);
    expect(screen.getByText("dpr.pdf")).toBeInTheDocument();
    await userEvent.click(run);
    expect(onSubmit).toHaveBeenCalledWith(pdf);
    await waitFor(() => expect(run).toBeDisabled());
  });

  it("rejects non-PDF files with a message", async () => {
    render(<UploadCard disabled={false} onSubmit={vi.fn()} />);
    const input = screen.getByLabelText("PDF file");
    // fireEvent-style upload bypassing the accept filter, as a drag-drop would
    await userEvent.upload(input, new File(["x"], "notes.txt", { type: "text/plain" }), { applyAccept: false });
    expect(screen.getByRole("alert")).toHaveTextContent(/choose a PDF/);
    expect(screen.getByRole("button", { name: "Run compliance check" })).toBeDisabled();
  });

  it("shows server errors and re-enables", async () => {
    render(<UploadCard disabled={false} onSubmit={vi.fn().mockRejectedValue(new Error("Only PDF files are supported."))} />);
    await userEvent.upload(screen.getByLabelText("PDF file"), new File(["%PDF"], "a.pdf", { type: "application/pdf" }));
    await userEvent.click(screen.getByRole("button", { name: "Run compliance check" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Only PDF files are supported.");
    expect(screen.getByRole("button", { name: "Run compliance check" })).toBeEnabled();
  });

  it("can be disabled by the parent", () => {
    render(<UploadCard disabled disabledReason="AI not configured" onSubmit={vi.fn()} />);
    expect(screen.getByText("AI not configured")).toBeInTheDocument();
  });
});

describe("GuidelineCard", () => {
  it("lists requirements on demand", async () => {
    render(<GuidelineCard info={guideline} onRetry={vi.fn()} />);
    expect(screen.getByText(/mandatory requirements extracted/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "View requirements" }));
    expect(screen.getByText(/disaster plan/)).toBeInTheDocument();
  });
  it("offers retry on error", async () => {
    const retry = vi.fn();
    render(<GuidelineCard info={{ ...guideline, status: "error", error: "boom" }} onRetry={retry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("boom");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalled();
  });
  it("shows the raw guideline excerpt when no requirements were found", () => {
    render(<GuidelineCard info={{ ...guideline, status: "error", error: "No requirements could be extracted", excerpt: "RAW OCR TEXT" }} onRetry={vi.fn()} />);
    expect(screen.getByDisplayValue("RAW OCR TEXT")).toBeInTheDocument();
  });
  it("shows progress while preparing", () => {
    render(<GuidelineCard info={{ ...guideline, status: "processing", message: "Reading guideline page 3/13…" }} onRetry={vi.fn()} />);
    expect(screen.getByRole("status")).toHaveTextContent("page 3/13");
  });
});

describe("ProgressCard", () => {
  it("shows percent", () => {
    render(<ProgressCard a={{ ...completed, status: "auditing", stage: "Checking requirements…", progress: { done: 10, total: 40 } }} />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");
    expect(screen.getByText(/10 of 40 requirements checked \(25%\)/)).toBeInTheDocument();
  });
});

describe("HistoryList", () => {
  const items = [{ id: "a1", filename: "one.pdf", created_at: "2026-12-23T10:00:00+00:00", status: "completed" as const, pages: 3, summary: completed.summary }];
  it("opens and deletes after confirmation", async () => {
    const onOpen = vi.fn(), onDelete = vi.fn();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<HistoryList items={items} activeId={null} onOpen={onOpen} onDelete={onDelete} />);
    await userEvent.click(screen.getByText("one.pdf"));
    expect(onOpen).toHaveBeenCalledWith("a1");
    await userEvent.click(screen.getByRole("button", { name: "Delete one.pdf" }));
    expect(onDelete).toHaveBeenCalledWith("a1");
  });
  it("does not delete when the user cancels", async () => {
    const onDelete = vi.fn();
    vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<HistoryList items={items} activeId={null} onOpen={vi.fn()} onDelete={onDelete} />);
    await userEvent.click(screen.getByRole("button", { name: "Delete one.pdf" }));
    expect(onDelete).not.toHaveBeenCalled();
  });
  it("has an empty state", () => {
    render(<HistoryList items={[]} activeId={null} onOpen={vi.fn()} onDelete={vi.fn()} />);
    expect(screen.getByText(/Nothing yet/)).toBeInTheDocument();
  });
});
