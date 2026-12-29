import { api, ApiError } from "./api";

afterEach(() => vi.restoreAllMocks());

const mockFetch = (res: Partial<Response> & { json?: () => Promise<unknown> }) =>
  vi.spyOn(globalThis, "fetch").mockResolvedValue({ ok: true, status: 200, ...res } as Response);

describe("api client", () => {
  it("uses relative URLs", async () => {
    const f = mockFetch({ json: async () => ({ ok: true }) });
    await api.health();
    expect(f).toHaveBeenCalledWith("api/health", undefined);
  });

  it("surfaces server error detail", async () => {
    mockFetch({ ok: false, status: 415, json: async () => ({ detail: "Only PDF files are supported." }) });
    await expect(api.get("x")).rejects.toMatchObject({ status: 415, message: "Only PDF files are supported." });
  });

  it("falls back to a generic message for non-JSON errors", async () => {
    mockFetch({ ok: false, status: 502, json: async () => { throw new Error("html"); } });
    await expect(api.list()).rejects.toThrow("Request failed (502)");
  });

  it("reports network failure clearly", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("fail"));
    const err = await api.list().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toMatch(/Cannot reach the server/);
  });

  it("uploads as multipart and handles 204", async () => {
    const f = mockFetch({ json: async () => ({ id: "a" }) });
    await api.upload(new File(["x"], "a.pdf"));
    const body = (f.mock.calls[0][1] as RequestInit).body as FormData;
    expect(body.get("file")).toBeInstanceOf(File);
    mockFetch({ status: 204 });
    await expect(api.remove("a")).resolves.toBeUndefined();
  });

  it("encodes ids", () => expect(api.exportUrl("a/b")).toBe("api/analyses/a%2Fb/export.csv"));
});
