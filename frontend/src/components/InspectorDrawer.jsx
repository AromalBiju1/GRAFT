import { useEffect, useState } from "react";
import { copyToClipboard, formatBibTeX, formatLevelShort, formatNumericSummary } from "../utils/research";

export default function InspectorDrawer({
  activeMessage,
  isOpen,
  onClose,
  activeTab = "sources",
  onTabChange,
  focusedEvidenceIndex = null,
}) {
  const [expanded, setExpanded] = useState(() => new Set());
  const [copied, setCopied] = useState(null);

  const evidence = activeMessage?.evidence || [];
  const moduleResults = activeMessage?.module_results || [];
  const routing = activeMessage?.routing || {};
  const latency = activeMessage?.latency_ms;

  useEffect(() => {
    setExpanded(new Set());
  }, [activeMessage?.id]);

  useEffect(() => {
    if (focusedEvidenceIndex !== null && activeTab === "sources") {
      const el = document.getElementById(`evidence-item-${focusedEvidenceIndex}`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [focusedEvidenceIndex, activeTab]);

  if (!isOpen) return null;

  const toggleExpand = (idx) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const handleCopy = async (kind) => {
    const content =
      kind === "bibtex"
        ? formatBibTeX(evidence)
        : JSON.stringify(
            {
              request_id: activeMessage?.id,
              latency_ms: latency,
              routing,
              module_results: moduleResults,
              evidence_count: evidence.length,
            },
            null,
            2
          );

    if (await copyToClipboard(content)) {
      setCopied(kind);
      setTimeout(() => setCopied(null), 1800);
    }
  };

  return (
    <aside className="inspector-drawer" aria-label="Sources and trace">
      <div className="inspector-top">
        <div className="inspector-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "sources"}
            className={`inspector-tab ${activeTab === "sources" ? "active" : ""}`}
            onClick={() => onTabChange("sources")}
          >
            Sources ({evidence.length})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "trace"}
            className={`inspector-tab ${activeTab === "trace" ? "active" : ""}`}
            onClick={() => onTabChange("trace")}
          >
            Trace ({moduleResults.length})
          </button>
        </div>

        <button
          type="button"
          className="ghost-icon-btn"
          onClick={onClose}
          aria-label="Close inspector"
        >
          ×
        </button>
      </div>

      <div className="inspector-body">
        {activeTab === "sources" && (
          <div className="inspector-section">
            {evidence.length === 0 ? (
              <p className="inspector-empty">No source passages recorded for this response.</p>
            ) : (
              evidence.map((item, idx) => {
                const isFocused = focusedEvidenceIndex === idx;
                const isExpanded = expanded.has(idx);
                const scorePct = Number.isFinite(item.score)
                  ? Math.max(0, Math.min(100, item.score * 100))
                  : null;

                return (
                  <div
                    key={`${item.node_id || item.chunk_id || "ev"}-${idx}`}
                    id={`evidence-item-${idx}`}
                    className={`source-card ${isFocused ? "focused" : ""}`}
                  >
                    <div className="source-card-top">
                      <span className="source-idx">[{idx + 1}]</span>
                      <span className="source-name" title={item.source || item.document_id || ""}>
                        {item.source || item.document_id || "Corpus document"}
                      </span>
                      {scorePct !== null && (
                        <span className="source-score">{scorePct.toFixed(0)}%</span>
                      )}
                    </div>

                    <div className="source-meta-line">
                      <span>{formatLevelShort(item.level)}</span>
                      {item.page != null && <span>· p. {item.page}</span>}
                      {item.chunk_id && (
                        <span className="source-chunk-id">· {item.chunk_id}</span>
                      )}
                    </div>

                    {scorePct !== null && (
                      <div className="source-score-track" aria-hidden="true">
                        <div className="source-score-fill" style={{ width: `${scorePct}%` }} />
                      </div>
                    )}

                    <p className={`source-excerpt ${isExpanded ? "expanded" : ""}`}>
                      {item.text || "No text snippet available."}
                    </p>
                    {item.text && item.text.length > 180 && (
                      <button
                        type="button"
                        className="text-link-btn"
                        onClick={() => toggleExpand(idx)}
                      >
                        {isExpanded ? "Show less" : "Show more"}
                      </button>
                    )}
                  </div>
                );
              })
            )}

            {evidence.length > 0 && (
              <div className="inspector-export-row">
                <button type="button" className="quiet-action-btn" onClick={() => handleCopy("bibtex")}>
                  {copied === "bibtex" ? "Copied BibTeX" : "Copy BibTeX"}
                </button>
              </div>
            )}
          </div>
        )}

        {activeTab === "trace" && (
          <div className="inspector-section">
            <div className="trace-kv-grid">
              <div>
                <span>Complexity</span>
                <strong>{routing.complexity || "—"}</strong>
              </div>
              <div>
                <span>Depth</span>
                <strong>Level {routing.retrieval_depth ?? 0}</strong>
              </div>
              <div>
                <span>Confidence</span>
                <strong>
                  {Number.isFinite(routing.confidence)
                    ? `${(routing.confidence * 100).toFixed(0)}%`
                    : "—"}
                </strong>
              </div>
              <div>
                <span>Latency</span>
                <strong>{latency != null ? `${latency} ms` : "—"}</strong>
              </div>
            </div>

            {moduleResults.length === 0 ? (
              <p className="inspector-empty">No specialist modules executed.</p>
            ) : (
              <div className="trace-modules">
                {moduleResults.map((mod, i) => {
                  const name = mod.module || `module_${i + 1}`;
                  return (
                    <div key={`${name}-${i}`} className="module-trace-card">
                      <div className="module-trace-head">
                        <span>{name.replace(/_/g, " ")}</span>
                        {Number.isFinite(mod.confidence) && (
                          <span className="module-conf">
                            {(mod.confidence * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>

                      <div className="module-trace-body">
                        {name === "numeric_reasoning" && <p>{formatNumericSummary(mod)}</p>}

                        {name === "contradiction_detection" && (
                          <div>
                            <p>{mod.result?.summary || "Checked retrieved passages."}</p>
                            {mod.result?.conflicts?.length > 0 && (
                              <ul className="conflict-list">
                                {mod.result.conflicts.map((c, cIdx) => (
                                  <li key={cIdx}>
                                    {typeof c === "string" ? c : c.message || JSON.stringify(c)}
                                  </li>
                                ))}
                              </ul>
                            )}
                          </div>
                        )}

                        {name !== "numeric_reasoning" && name !== "contradiction_detection" && (
                          <p>
                            {typeof mod.result === "string"
                              ? mod.result
                              : JSON.stringify(mod.result)}
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="inspector-export-row">
              <button type="button" className="quiet-action-btn" onClick={() => handleCopy("json")}>
                {copied === "json" ? "Copied JSON" : "Copy raw trace JSON"}
              </button>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
