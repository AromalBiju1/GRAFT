import { Children, cloneElement, isValidElement, useState } from "react";
import ReactMarkdown from "react-markdown";
import { copyToClipboard, exportMarkdownReport } from "../utils/research";

function linkifyCitations(node, evidence, onSelect, keyGen) {
  if (typeof node === "string") {
    const parts = [];
    const regex = /\[(\d+)\]/g;
    let lastIndex = 0;
    let match;

    while ((match = regex.exec(node)) !== null) {
      const citeNum = parseInt(match[1], 10);
      const evidenceIdx = citeNum - 1;
      if (evidenceIdx < 0 || evidenceIdx >= evidence.length) {
        continue;
      }
      if (match.index > lastIndex) {
        parts.push(node.slice(lastIndex, match.index));
      }
      parts.push(
        <button
          key={`cite-${keyGen.next++}-${citeNum}`}
          type="button"
          className="cite-pill"
          title={evidence[evidenceIdx]?.source || `Source ${citeNum}`}
          onClick={(e) => {
            e.stopPropagation();
            onSelect(evidenceIdx);
          }}
        >
          {citeNum}
        </button>
      );
      lastIndex = regex.lastIndex;
    }

    if (!parts.length) return node;
    if (lastIndex < node.length) {
      parts.push(node.slice(lastIndex));
    }
    return parts;
  }

  if (Array.isArray(node)) {
    return node.flatMap((child) =>
      typeof child === "string" || isValidElement(child)
        ? linkifyCitations(child, evidence, onSelect, keyGen)
        : child
    );
  }

  if (isValidElement(node)) {
    // Never mutate inline code, pre blocks, or anchor links with <button> pills.
    if (node.type === "code" || node.type === "pre" || node.type === "a") {
      return node;
    }
    if (node.props?.children != null) {
      const mapped = Children.toArray(node.props.children).flatMap((child) =>
        linkifyCitations(child, evidence, onSelect, keyGen)
      );
      return cloneElement(node, { ...node.props }, ...mapped);
    }
  }

  return node;
}

export default function MessageItem({
  message,
  queryText,
  busy,
  isSelected,
  onFocusMessage,
  onSelectCitation,
  onOpenInspector,
}) {
  const [copied, setCopied] = useState(false);

  if (message.role === "user") {
    return (
      <div className="msg-user-row">
        <div className="msg-user-bubble">
          {message.files?.length > 0 && (
            <div className="msg-user-files">
              {message.files.map((name, idx) => (
                <span key={`${idx}-${name}`} className="msg-file-tag">
                  {name}
                </span>
              ))}
            </div>
          )}
          <div className="msg-user-text">{message.text}</div>
        </div>
      </div>
    );
  }

  const routing = message.routing || {};
  const evidence = message.evidence || [];
  const moduleResults = message.module_results || [];
  const latency = message.latency_ms;
  const hasTelemetry =
    Boolean(routing.complexity) || evidence.length > 0 || moduleResults.length > 0;

  const handleCopy = async (e) => {
    e.stopPropagation();
    const content = exportMarkdownReport({
      query: queryText,
      text: message.text,
      routing,
      evidence,
    });
    if (await copyToClipboard(content)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  const keyGen = { next: 0 };
  const renderMarkdownWithCites = (children) =>
    linkifyCitations(
      children,
      evidence,
      (idx) => {
        onFocusMessage?.(message.id);
        onSelectCitation?.(idx);
      },
      keyGen
    );

  const complexityLabel = routing.complexity
    ? routing.complexity.charAt(0).toUpperCase() + routing.complexity.slice(1)
    : null;

  return (
    <article
      className={`msg-assistant ${isSelected ? "selected" : ""} ${message.error ? "is-error" : ""}`}
      onClick={() => onFocusMessage?.(message.id)}
    >
      <div className="msg-assistant-body">
        {message.error ? (
          <p className="msg-error-text">{message.text}</p>
        ) : message.text ? (
          <ReactMarkdown
            components={{
              p: ({ children }) => <p>{renderMarkdownWithCites(children)}</p>,
              li: ({ children }) => <li>{renderMarkdownWithCites(children)}</li>,
              blockquote: ({ children }) => (
                <blockquote>{renderMarkdownWithCites(children)}</blockquote>
              ),
              h1: ({ children }) => <h1>{renderMarkdownWithCites(children)}</h1>,
              h2: ({ children }) => <h2>{renderMarkdownWithCites(children)}</h2>,
              h3: ({ children }) => <h3>{renderMarkdownWithCites(children)}</h3>,
              h4: ({ children }) => <h4>{renderMarkdownWithCites(children)}</h4>,
              td: ({ children }) => <td>{renderMarkdownWithCites(children)}</td>,
              th: ({ children }) => <th>{renderMarkdownWithCites(children)}</th>,
            }}
          >
            {message.text}
          </ReactMarkdown>
        ) : busy ? (
          <span className="thinking-indicator">
            <span className="thinking-dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            Synthesizing…
          </span>
        ) : (
          <span className="stopped-indicator">Stopped.</span>
        )}
      </div>

      {hasTelemetry && !message.error && (
        <div className="msg-meta-row">
          <button
            type="button"
            className="meta-summary-btn"
            onClick={(e) => {
              e.stopPropagation();
              onFocusMessage?.(message.id);
              onOpenInspector?.("sources", null);
            }}
            title="View sources and retrieval trace"
          >
            {complexityLabel && (
              <span className={`complexity-dot ${routing.complexity.toLowerCase()}`} />
            )}
            <span>
              {[
                complexityLabel,
                Number.isFinite(routing.retrieval_depth) ? `L${routing.retrieval_depth}` : null,
                evidence.length > 0
                  ? `${evidence.length} ${evidence.length === 1 ? "source" : "sources"}`
                  : null,
                latency != null ? `${latency}ms` : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </span>
          </button>

          <div className="msg-actions">
            <button type="button" className="quiet-action-btn" onClick={handleCopy}>
              {copied ? "Copied" : "Copy"}
            </button>
            <button
              type="button"
              className="quiet-action-btn"
              onClick={(e) => {
                e.stopPropagation();
                onFocusMessage?.(message.id);
                onOpenInspector?.("trace", null);
              }}
            >
              Trace
            </button>
          </div>
        </div>
      )}
    </article>
  );
}
