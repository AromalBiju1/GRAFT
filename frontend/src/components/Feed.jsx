import { useEffect, useRef } from "react";
import MessageItem from "./MessageItem";

const STARTERS = [
  "Compare ConvS2S and Transformer sequence-to-sequence models",
  "Are there conflicts between TLS 1.2 and TLS 1.3 cipher suites?",
  "What BLEU score did the Transformer big model achieve?",
];

export default function Feed({
  messages,
  busy,
  health,
  selectedMessageId,
  onFocusMessage,
  onSelectCitation,
  onOpenInspector,
  onSelectStarter,
}) {
  const end = useRef(null);
  const box = useRef(null);

  useEffect(() => {
    const b = box.current;
    if (b && b.scrollHeight - b.scrollTop - b.clientHeight < 160) {
      end.current?.scrollIntoView({ block: "end", behavior: "smooth" });
    }
  }, [messages, busy]);

  const getQueryForMessage = (idx) => {
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i]?.role === "user") return messages[i].text;
    }
    return "";
  };

  if (!messages.length) {
    return (
      <div className="feed-empty">
        <div className="empty-hero">
          <div className="empty-mark" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
              <circle cx="12" cy="5" r="2.2" />
              <circle cx="6" cy="18" r="2.2" />
              <circle cx="18" cy="18" r="2.2" />
              <line x1="11" y1="7" x2="7" y2="16" />
              <line x1="13" y1="7" x2="17" y2="16" />
            </svg>
          </div>
          <h2>What would you like to explore?</h2>
          <p>Adaptive hierarchical retrieval across indexed documents or your own uploads.</p>
          {health && (
            <div className="status-pill">
              <span className="status-dot" />
              <span>
                {health.llm_in_use && health.llm_provider
                  ? `${health.llm_provider} connected`
                  : "Deterministic mode"}
              </span>
            </div>
          )}
          <div className="starter-list">
            {STARTERS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                className="starter-chip"
                onClick={() => onSelectStarter?.(prompt)}
              >
                <span className="starter-arrow" aria-hidden="true">→</span>
                <span>{prompt}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="feed" ref={box} role="log" aria-live="polite">
      <div className="feed-column">
        {messages.map((m, idx) => (
          <MessageItem
            key={m.id}
            message={m}
            queryText={getQueryForMessage(idx)}
            busy={busy && idx === messages.length - 1}
            isSelected={selectedMessageId === m.id}
            onFocusMessage={onFocusMessage}
            onSelectCitation={onSelectCitation}
            onOpenInspector={onOpenInspector}
          />
        ))}
        <div ref={end} />
      </div>
    </div>
  );
}
