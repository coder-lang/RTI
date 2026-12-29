import { parseHash, toHash } from "./useRoute";

describe("routes", () => {
  it.each([
    ["", { view: "draft", id: null }],
    ["#/draft", { view: "draft", id: null }],
    ["#/draft/abc123", { view: "draft", id: "abc123" }],
    ["#/check", { view: "check", id: null }],
    ["#/a/abc123", { view: "check", id: "abc123" }],
    ["#/library", { view: "library", id: null }],
    ["#/library/RTI-4-Hindi", { view: "library", id: "RTI-4-Hindi" }],
    ["#/garbage/<script>", { view: "draft", id: null }],
  ])("parses %s", (hash, expected) => expect(parseHash(hash)).toEqual(expected));

  it("round-trips", () => {
    for (const [v, id] of [["draft", "x1"], ["check", "x1"], ["library", "RTI-7"], ["check", null], ["draft", null]] as const) {
      expect(parseHash(toHash(v, id))).toEqual({ view: v, id });
    }
  });
});
