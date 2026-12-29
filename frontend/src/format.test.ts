import { formatBytes, isActive, validatePdf } from "./format";

const file = (name: string, size = 10, type = "application/pdf") => new File([new Uint8Array(size)], name, { type });

describe("validatePdf", () => {
  it("accepts a pdf", () => expect(validatePdf(file("a.pdf"))).toBeNull());
  it("rejects other types", () => expect(validatePdf(file("a.docx", 10, "application/msword"))).toMatch(/PDF/));
  it("rejects empty files", () => expect(validatePdf(file("a.pdf", 0))).toMatch(/empty/));
  it("rejects oversize files", () => expect(validatePdf(file("a.pdf", 2 * 1024 * 1024), 1)).toMatch(/larger than 1 MB/));
});

it("formatBytes", () => {
  expect(formatBytes(500)).toBe("500 B");
  expect(formatBytes(2048)).toBe("2 KB");
  expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
});

it("isActive", () => {
  expect(["queued", "extracting", "auditing"].every((s) => isActive(s as never))).toBe(true);
  expect(["completed", "failed", "interrupted"].some((s) => isActive(s as never))).toBe(false);
});
