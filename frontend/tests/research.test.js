import { describe, expect, it } from "vitest";
import {
  cleanKey,
  exportMarkdownReport,
  formatBibTeX,
  formatLevelShort,
  formatNumericSummary,
} from "../src/utils/research.js";

describe("research utils", () => {
  it("cleanKey normalizes identifiers for BibTeX", () => {
    expect(cleanKey("RFC 9293 (TCP).pdf")).toBe("rfc_9293__tcp__pdf");
    expect(cleanKey("")).toBe("ref");
  });

  it("formatLevelShort formats RAPTOR levels cleanly", () => {
    expect(formatLevelShort(0)).toBe("L0 · Leaf");
    expect(formatLevelShort(1)).toBe("L1 · Summary");
    expect(formatLevelShort(2)).toBe("L2 · Root");
  });

  it("formatBibTeX renders entries for evidence and strips braces from source", () => {
    const out = formatBibTeX([
      { source: '1706{"test"}.pdf', level: 0, score: 0.912, text: "Attention is all you need." },
    ]);
    expect(out).toMatch(/@misc\{1706__test___pdf_0_1,/);
    expect(out).toMatch(/title = \{Document Source: 1706test\.pdf\}/);
    expect(out).toMatch(/91\.2% similarity/);
  });

  it("formatNumericSummary extracts real numeric_reasoning result fields", () => {
    expect(
      formatNumericSummary({
        module: "numeric_reasoning",
        result: { result: 1.1, formatted: "1.1", numbers_found: [28.4, 27.3] },
        metadata: { operation: "difference" },
      })
    ).toBe("difference: 1.1");

    expect(
      formatNumericSummary({
        module: "numeric_reasoning",
        result: { result: null, numbers_found: [42, 99] },
        metadata: { operation: "extract" },
      })
    ).toBe("Extracted values: 42, 99");
  });

  it("exportMarkdownReport includes query, text, routing, and sources", () => {
    const md = exportMarkdownReport({
      query: "What is TLS?",
      text: "A transport security protocol.",
      routing: { complexity: "simple", retrieval_depth: 0, activated_modules: ["fact_lookup"] },
      evidence: [{ source: "rfc8446.pdf", level: 0, page: 3 }],
    });
    expect(md).toMatch(/## What is TLS\?/);
    expect(md).toMatch(/Complexity: simple/);
    expect(md).toMatch(/\[1\] rfc8446\.pdf \(L0 · Leaf, p\. 3\)/);
  });
});