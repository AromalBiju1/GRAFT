/**
 * Citation formatting, report export, and module summary helpers for GRAFT.
 */

export function cleanKey(str) {
  if (!str) return "ref";
  return (
    String(str)
      .replace(/[^a-zA-Z0-9_-]/g, "_")
      .replace(/^_+|_+$/g, "")
      .toLowerCase() || "ref"
  );
}

export function formatLevelShort(level) {
  if (level === 0) return "L0 · Leaf";
  if (level === 1) return "L1 · Summary";
  if (level === 2) return "L2 · Root";
  return `L${level ?? 0}`;
}

export function formatBibTeX(evidence = []) {
  if (!evidence || !evidence.length) {
    return "% No supporting evidence records available.";
  }

  const seen = new Set();
  const entries = [];

  evidence.forEach((ev, idx) => {
    const rawSource = ev.source || ev.document_id || `source_${idx + 1}`;
    const key = `${cleanKey(rawSource)}_${ev.level ?? 0}_${idx + 1}`;
    if (seen.has(key)) return;
    seen.add(key);

    const safeSource = ev.source ? String(ev.source).replace(/["{}]/g, "") : "";
    const title = safeSource ? `Document Source: ${safeSource}` : `Corpus Passage ${idx + 1}`;
    const levelStr = formatLevelShort(ev.level);
    const scoreStr = Number.isFinite(ev.score)
      ? `${(ev.score * 100).toFixed(1)}% similarity`
      : "N/A";
    const snippet = (ev.text || "")
      .replace(/[\r\n]+/g, " ")
      .slice(0, 160)
      .replace(/["{}]/g, "");

    entries.push(`@misc{${key},
  title = {${title}},
  author = {GRAFT Adaptive Retrieval Engine},
  year = {2026},
  note = {${levelStr}, ${scoreStr}. Excerpt: "${snippet}..."}
}`);
  });

  return entries.join("\n\n");
}

export function exportMarkdownReport({ query, text, routing, evidence }) {
  let md = "";
  if (query) {
    md += `## ${query}\n\n`;
  }
  md += `${text || ""}\n`;

  if (routing?.complexity) {
    md += `\n---\n*Complexity: ${routing.complexity} · Depth: L${routing.retrieval_depth ?? 0}`;
    if (routing.activated_modules?.length) {
      md += ` · Modules: ${routing.activated_modules.join(", ")}`;
    }
    md += "*\n";
  }

  if (evidence?.length) {
    md += "\n### Sources\n";
    evidence.forEach((item, idx) => {
      const src = item.source || item.document_id || "Corpus";
      const page = Number.isFinite(item.page) ? `, p. ${item.page}` : "";
      md += `- [${idx + 1}] ${src} (${formatLevelShort(item.level)}${page})\n`;
    });
  }

  return md.trim();
}

export function formatNumericSummary(mod) {
  const res = mod?.result;
  if (res == null) return "No numeric output.";
  if (typeof res === "string") return res;
  if (typeof res !== "object") return String(res);

  const op = mod.metadata?.operation ? `${mod.metadata.operation}: ` : "";
  if (res.formatted) return `${op}${res.formatted}`;
  if (res.result !== null && res.result !== undefined) {
    const val = Array.isArray(res.result) ? res.result.join(", ") : String(res.result);
    return `${op}${val}`;
  }
  if (Array.isArray(res.numbers_found) && res.numbers_found.length) {
    return `Extracted values: ${res.numbers_found.join(", ")}`;
  }
  return "No computable numeric values found.";
}

export async function copyToClipboard(content) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(content);
      return true;
    }
  } catch {
    // fallback below
  }
  const ta = document.createElement("textarea");
  ta.value = content;
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
    document.body.removeChild(ta);
    return true;
  } catch {
    document.body.removeChild(ta);
    return false;
  }
}
