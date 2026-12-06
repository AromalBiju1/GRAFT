import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cleanKey,
  exportMarkdownReport,
  formatBibTeX,
  formatLevelShort,
  formatNumericSummary,
} from "../src/utils/research.js";

test("cleanKey normalizes identifiers for BibTeX", () => {
  assert.equal(cleanKey("RFC 9293 (TCP).pdf"), "rfc_9293__tcp__pdf");
  assert.equal(cleanKey(""), "ref");
});

test("formatLevelShort formats RAPTOR levels cleanly", () => {
  assert.equal(formatLevelShort(0), "L0 · Leaf");
  assert.equal(formatLevelShort(1), "L1 · Summary");
  assert.equal(formatLevelShort(2), "L2 · Root");
});

test("formatBibTeX renders entries for evidence and strips braces from source", () => {
  const out = formatBibTeX([
    { source: '1706{"test"}.pdf', level: 0, score: 0.912, text: "Attention is all you need." },
  ]);
  assert.match(out, /@misc\{1706__test___pdf_0_1,/);
  assert.match(out, /title = \{Document Source: 1706test\.pdf\}/);
  assert.match(out, /91\.2% similarity/);
});

test("formatNumericSummary extracts real numeric_reasoning result fields", () => {
  assert.equal(
    formatNumericSummary({
      module: "numeric_reasoning",
      result: { result: 1.1, formatted: "1.1", numbers_found: [28.4, 27.3] },
      metadata: { operation: "difference" },
    }),
    "difference: 1.1"
  );
  assert.equal(
    formatNumericSummary({
      module: "numeric_reasoning",
      result: { result: null, numbers_found: [42, 99] },
      metadata: { operation: "extract" },
    }),
    "Extracted values: 42, 99"
  );
});

test("exportMarkdownReport includes query, text, routing, and sources", () => {
  const md = exportMarkdownReport({
    query: "What is TLS?",
    text: "A transport security protocol.",
    routing: { complexity: "simple", retrieval_depth: 0, activated_modules: ["fact_lookup"] },
    evidence: [{ source: "rfc8446.pdf", level: 0, page: 3 }],
  });
  assert.match(md, /## What is TLS\?/);
  assert.match(md, /Complexity: simple/);
  assert.match(md, /\[1\] rfc8446\.pdf \(L0 · Leaf, p\. 3\)/);
});
