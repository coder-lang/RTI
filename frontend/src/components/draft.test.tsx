import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { api } from "../api";
import { draft, draftItem } from "../test/fixtures";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { DraftView } from "./DraftView";
import { QuestionCard } from "./QuestionCard";

afterEach(() => vi.restoreAllMocks());

describe("ConfidenceBadge", () => {
  it("never relies on colour alone", () => {
    render(<><ConfidenceBadge level="high" /><ConfidenceBadge level="medium" /><ConfidenceBadge level="low" /></>);
    expect(screen.getByText(/Matches a past reply/)).toBeInTheDocument();
    expect(screen.getByText(/Similar past reply/)).toBeInTheDocument();
    expect(screen.getByText(/CPIO input needed/)).toBeInTheDocument();
  });
});

describe("QuestionCard", () => {
  const base = { linkStatus: { "https://www.trai.gov.in/release-publication/regulations": "ok" as const }, onOpenSource: vi.fn() };

  it("shows the question, blanks to fill, link status and sources", () => {
    render(<QuestionCard item={draftItem()} onSave={vi.fn()} {...base} />);
    expect(screen.getByText("How can I stop spam calls?")).toBeInTheDocument();
    expect(screen.getByText(/1 blank \[●\] to fill in/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /release-publication\/regulations/ })).toHaveAttribute("href", expect.stringContaining("trai.gov.in"));
    expect(screen.getByText(/link verified/)).toBeInTheDocument();
    expect(screen.getByText(/Check the count/)).toBeInTheDocument();
  });

  it("opens a source in the library", async () => {
    const open = vi.fn();
    render(<QuestionCard item={draftItem()} onSave={vi.fn()} linkStatus={{}} onOpenSource={open} />);
    await userEvent.click(screen.getByRole("button", { name: "RTI-7" }));
    expect(open).toHaveBeenCalledWith("RTI-7");
  });

  it("autosaves an edit on blur and updates the blank counter live", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined);
    render(<QuestionCard item={draftItem()} onSave={onSave} {...base} />);
    const box = screen.getByLabelText(/Draft reply/);
    await userEvent.clear(box);
    await userEvent.type(box, "Final answer");
    expect(screen.queryByText(/blank/)).not.toBeInTheDocument();
    await userEvent.tab();
    expect(onSave).toHaveBeenCalledWith("1", "Final answer");
    expect(await screen.findByText("Saved ✓")).toBeInTheDocument();
  });

  it("does not save when nothing changed", async () => {
    const onSave = vi.fn();
    render(<QuestionCard item={draftItem()} onSave={onSave} {...base} />);
    await userEvent.click(screen.getByLabelText(/Draft reply/));
    await userEvent.tab();
    expect(onSave).not.toHaveBeenCalled();
  });

  it("reports save failures", async () => {
    render(<QuestionCard item={draftItem()} onSave={vi.fn().mockRejectedValue(new Error("x"))} {...base} />);
    await userEvent.type(screen.getByLabelText(/Draft reply/), "!");
    await userEvent.tab();
    expect(await screen.findByRole("alert")).toHaveTextContent(/Could not save/);
  });

  it("offers to reset an edited answer to the AI draft", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined);
    render(<QuestionCard item={draftItem({ edited: true, reply: "Edited", original_reply: "Original AI text" })} onSave={onSave} {...base} />);
    await userEvent.click(screen.getByRole("button", { name: "Reset to AI draft" }));
    expect(onSave).toHaveBeenCalledWith("1", "Original AI text");
  });

  it("shows warnings such as removed links", () => {
    render(<QuestionCard item={draftItem({ warnings: ["Removed 1 link(s) not on the approved list: https://evil.example"] })} onSave={vi.fn()} {...base} />);
    expect(screen.getByText(/not on the approved list/)).toBeInTheDocument();
  });
});

describe("DraftView", () => {
  it("summarises what needs the CPIO and offers exports", () => {
    render(<DraftView draft={draft} linkStatus={{}} onChange={vi.fn()} onOpenSource={vi.fn()} />);
    expect(screen.getByText(/TRAOI\/R\/E\/25\/00999/)).toBeInTheDocument();
    expect(screen.getByText("need CPIO input").parentElement).toHaveTextContent("2 need CPIO input");
    expect(screen.getByRole("link", { name: /Download Word/ })).toHaveAttribute("href", "api/drafts/d1/export.docx");
    expect(screen.getAllByRole("row", { name: /Question/ })).toHaveLength(2);
    expect(screen.getByText(/Appellate Authority paragraph/)).toBeInTheDocument();
  });

  it("saves letter details on blur", async () => {
    const edit = vi.spyOn(api, "editDraft").mockResolvedValue({ ...draft, letter: { file_no: "RT-2/7/(1)/2025" } });
    const onChange = vi.fn();
    render(<DraftView draft={draft} linkStatus={{}} onChange={onChange} onOpenSource={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("F.No."), "RT-2/7/(1)/2025");
    await userEvent.tab();
    await waitFor(() => expect(edit).toHaveBeenCalledWith("d1", { letter: { file_no: "RT-2/7/(1)/2025" } }));
    expect(onChange).toHaveBeenCalled();
  });

  it("lets the CPIO set the registration number and the offline switch", async () => {
    const edit = vi.spyOn(api, "editDraft").mockResolvedValue(draft);
    render(<DraftView draft={draft} linkStatus={{}} onChange={vi.fn()} onOpenSource={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("RTI registration no."), "TRAOI/R/E/25/00652");
    await userEvent.tab();
    await waitFor(() => expect(edit).toHaveBeenCalledWith("d1", { letter: { reg_no: "TRAOI/R/E/25/00652" } }));
    await userEvent.click(screen.getByRole("checkbox", { name: /offline/ }));
    await waitFor(() => expect(edit).toHaveBeenLastCalledWith("d1", { letter: { reg_no: "TRAOI/R/E/25/00652", offline: "1" } }));
  });

  it("copies the letter text", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue({ text: async () => "LETTER" } as Response);
    const write = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText: write } });
    render(<DraftView draft={draft} linkStatus={{}} onChange={vi.fn()} onOpenSource={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Copy as text" }));
    await waitFor(() => expect(write).toHaveBeenCalledWith("LETTER"));
    expect(await screen.findByText("Copied ✓")).toBeInTheDocument();
  });
});
