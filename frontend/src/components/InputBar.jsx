import { useEffect, useRef } from "react";
import { ACCEPT, MAX_MB } from "../api";
import AttachmentTray from "./AttachmentTray";

export default function InputBar({
  value,
  onChange,
  onSend,
  onStop,
  onPick,
  onRemoveFile,
  files = [],
  busy,
  canSend,
  scope,
  onScopeChange,
  hasFiles,
  maxMb = MAX_MB,
}) {
  const ta = useRef(null);
  const picker = useRef(null);

  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [value]);

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend && !busy) onSend();
    }
  };

  return (
    <div className="composer-shell">
      <AttachmentTray files={files} onRemove={onRemoveFile} />

      <div className="composer-box">
        <textarea
          ref={ta}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            scope === "files" && hasFiles
              ? "Ask about your attached documents…"
              : "Ask anything across the knowledge base…"
          }
          aria-label="Prompt"
        />

        <div className="composer-toolbar">
          <div className="composer-left">
            <input
              ref={picker}
              type="file"
              multiple
              accept={ACCEPT}
              hidden
              onChange={(e) => {
                if (e.target.files?.length) onPick([...e.target.files]);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              className="composer-tool-btn"
              onClick={() => picker.current?.click()}
              aria-label="Attach documents"
              title={`Attach PDF, DOCX or TXT (max ${maxMb} MB)`}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
              </svg>
              <span>Attach</span>
            </button>

            {hasFiles && (
              <div className="scope-switch" role="radiogroup" aria-label="Retrieval scope">
                <button
                  type="button"
                  role="radio"
                  aria-checked={scope === "all"}
                  className={`scope-option ${scope === "all" ? "active" : ""}`}
                  onClick={() => onScopeChange("all")}
                >
                  All corpus
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={scope === "files"}
                  className={`scope-option ${scope === "files" ? "active" : ""}`}
                  onClick={() => onScopeChange("files")}
                >
                  Attached only
                </button>
              </div>
            )}
          </div>

          {busy ? (
            <button
              type="button"
              className="send-btn stop"
              onClick={onStop}
              aria-label="Stop generation"
              title="Stop"
            >
              <span className="stop-square" />
            </button>
          ) : (
            <button
              type="button"
              className="send-btn"
              onClick={onSend}
              disabled={!canSend}
              aria-label="Send message"
              title="Send"
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <line x1="12" y1="19" x2="12" y2="5" />
                <polyline points="5 12 12 5 19 12" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
