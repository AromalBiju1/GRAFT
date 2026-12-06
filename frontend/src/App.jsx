import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Sidebar from "./components/Sidebar";
import Feed from "./components/Feed";
import InputBar from "./components/InputBar";
import InspectorDrawer from "./components/InspectorDrawer";
import { MAX_MB, fetchHealth, pollFileStatus, sendChat, uploadFile, validate } from "./api";
import "./styles.css";

const newSession = () => ({
  id: crypto.randomUUID(),
  title: "New chat",
  messages: [],
  attachments: [],
  scope: "all",
  scopeLocked: false,
  busy: false,
});

function readInitialTheme() {
  try {
    return localStorage.getItem("graft-theme") || "dark";
  } catch {
    return "dark";
  }
}

export default function App() {
  const [sessions, setSessions] = useState([newSession()]);
  const [activeId, setActiveId] = useState(() => sessions[0].id);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState(readInitialTheme);
  const [text, setText] = useState("");
  const [notice, setNotice] = useState("");
  const [drag, setDrag] = useState(false);
  const [maxUploadMb, setMaxUploadMb] = useState(MAX_MB);
  const [health, setHealth] = useState(null);

  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [activeTab, setActiveTab] = useState("sources");
  const [focusedMessageId, setFocusedMessageId] = useState(null);
  const [focusedEvidenceIndex, setFocusedEvidenceIndex] = useState(null);

  const cancelMapRef = useRef({});
  const dragDepth = useRef(0);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("graft-theme", theme);
    } catch {
      // ignore storage failure
    }
  }, [theme]);

  useEffect(() => {
    let activeFetch = true;
    fetchHealth()
      .then((data) => {
        if (!activeFetch || !data) return;
        setHealth(data);
        if (Number.isFinite(data.max_upload_mb) && data.max_upload_mb > 0) {
          setMaxUploadMb(data.max_upload_mb);
        }
      })
      .catch(() => {});
    return () => {
      activeFetch = false;
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        setInspectorOpen(false);
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const active = sessions.find((s) => s.id === activeId) || sessions[0];

  const patchSession = useCallback((sessionId, fn) => {
    setSessions((all) => all.map((s) => (s.id === sessionId ? fn(s) : s)));
  }, []);

  const activeInspectorMessage = useMemo(() => {
    if (focusedMessageId) {
      const found = active.messages.find(
        (m) => m.id === focusedMessageId && m.role === "assistant"
      );
      if (found) return found;
    }
    for (let i = active.messages.length - 1; i >= 0; i--) {
      if (active.messages[i].role === "assistant") {
        return active.messages[i];
      }
    }
    return null;
  }, [active.messages, focusedMessageId]);

  const addFiles = async (list) => {
    const targetSessionId = active.id;
    const { accepted, errors } = validate(list, active.attachments, maxUploadMb);
    if (errors.length) {
      setNotice(errors.join(" "));
    }
    if (!accepted.length) return;

    const queuedItems = accepted.map((item) => ({
      ...item,
      state: "uploading",
      progress: 0,
      fid: null,
      error: null,
    }));

    patchSession(targetSessionId, (s) => ({
      ...s,
      attachments: [
        ...s.attachments.filter((f) => f.state !== "failed"),
        ...queuedItems,
      ],
    }));

    for (const item of queuedItems) {
      try {
        const uploaded = await uploadFile(item.file, (pct) => {
          patchSession(targetSessionId, (s) => ({
            ...s,
            attachments: s.attachments.map((f) =>
              f.id === item.id ? { ...f, progress: pct } : f
            ),
          }));
        });

        patchSession(targetSessionId, (s) => ({
          ...s,
          attachments: s.attachments.map((f) =>
            f.id === item.id
              ? { ...f, state: "processing", fid: uploaded.id, progress: 100 }
              : f
          ),
        }));

        await pollFileStatus(uploaded.id);

        patchSession(targetSessionId, (s) => ({
          ...s,
          scope: s.scopeLocked ? s.scope : "files",
          attachments: s.attachments.map((f) =>
            f.id === item.id ? { ...f, state: "ready" } : f
          ),
        }));
      } catch (err) {
        patchSession(targetSessionId, (s) => ({
          ...s,
          attachments: s.attachments.map((f) =>
            f.id === item.id ? { ...f, state: "failed", error: err.message } : f
          ),
        }));
        setNotice(`Failed to index ${item.file.name}: ${err.message}`);
      }
    }
  };

  const removeAttachment = (fileLocalId) => {
    patchSession(active.id, (s) => {
      const nextAttachments = s.attachments.filter((f) => f.id !== fileLocalId);
      const stillHasReady = nextAttachments.some((f) => f.state === "ready");
      return {
        ...s,
        attachments: nextAttachments,
        scope: stillHasReady ? s.scope : "all",
        scopeLocked: stillHasReady ? s.scopeLocked : false,
      };
    });
  };

  const send = (overridePrompt) => {
    const prompt = (typeof overridePrompt === "string" ? overridePrompt : text).trim();
    if (!prompt || active.busy) return;

    const sessionId = active.id;
    const aid = crypto.randomUUID();
    const readyFiles = active.attachments.filter((f) => f.state === "ready" && f.fid);
    const queryFileIds = active.scope === "files" ? readyFiles.map((f) => f.fid) : [];
    const attachedNames = active.scope === "files" ? readyFiles.map((f) => f.file.name) : [];

    patchSession(sessionId, (s) => ({
      ...s,
      busy: true,
      title: s.title === "New chat" ? prompt.slice(0, 38) : s.title,
      messages: [
        ...s.messages,
        {
          id: crypto.randomUUID(),
          role: "user",
          text: prompt,
          files: attachedNames,
        },
        {
          id: aid,
          role: "assistant",
          text: "",
          routing: null,
          evidence: [],
          module_results: [],
          latency_ms: null,
        },
      ],
    }));

    setFocusedMessageId(aid);
    setFocusedEvidenceIndex(null);
    if (typeof overridePrompt !== "string") setText("");
    setNotice("");

    const updateAssistant = (fn) =>
      patchSession(sessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) => (m.id === aid ? fn(m) : m)),
      }));

    cancelMapRef.current[sessionId] = sendChat({
      prompt,
      fileIds: queryFileIds,
      onEvent: (ev, d) => {
        if (ev === "token") {
          updateAssistant((m) => ({
            ...m,
            text: m.text + (d.text || d.t || ""),
          }));
        } else if (ev === "meta") {
          updateAssistant((m) => ({
            ...m,
            routing: d.routing || m.routing,
            evidence: d.evidence || m.evidence,
            module_results: d.module_results || m.module_results || [],
            latency_ms: d.latency_ms ?? m.latency_ms,
          }));
        } else if (ev === "status") {
          patchSession(sessionId, (s) => ({
            ...s,
            attachments: s.attachments.map((f) =>
              f.fid === d.file ? { ...f, state: d.state || d.status } : f
            ),
          }));
        } else if (ev === "error") {
          updateAssistant((m) => ({
            ...m,
            text: d.message || "An error occurred while answering.",
            error: true,
          }));
        }
      },
      onError: (msg) => {
        updateAssistant((m) => ({ ...m, text: msg, error: true }));
        setNotice(msg);
      },
      onDone: () => {
        patchSession(sessionId, (s) => ({ ...s, busy: false }));
        delete cancelMapRef.current[sessionId];
      },
    });
  };

  const handleCreateSession = () => {
    const s = newSession();
    setSessions((all) => [s, ...all]);
    setActiveId(s.id);
    setFocusedMessageId(null);
    setFocusedEvidenceIndex(null);
    setInspectorOpen(false);
    setNotice("");
  };

  const handleSelectCitation = (evidenceIndex) => {
    setFocusedEvidenceIndex(evidenceIndex);
    setActiveTab("sources");
    setInspectorOpen(true);
  };

  const handleOpenInspector = (tab, evidenceIdx = null) => {
    setFocusedEvidenceIndex(evidenceIdx);
    if (tab) setActiveTab(tab);
    setInspectorOpen(true);
  };

  const dropProps = {
    onDragEnter: (e) => {
      e.preventDefault();
      dragDepth.current++;
      setDrag(true);
    },
    onDragOver: (e) => e.preventDefault(),
    onDragLeave: () => {
      if (--dragDepth.current <= 0) {
        dragDepth.current = 0;
        setDrag(false);
      }
    },
    onDrop: (e) => {
      e.preventDefault();
      dragDepth.current = 0;
      setDrag(false);
      addFiles([...e.dataTransfer.files]);
    },
  };

  const sessionReadyFiles = active.attachments
    .filter((f) => f.state === "ready")
    .map((f) => f.file.name);

  return (
    <div className="app-shell">
      {(sidebarOpen || inspectorOpen) && (
        <div
          className="drawer-backdrop"
          onClick={() => {
            setSidebarOpen(false);
            setInspectorOpen(false);
          }}
        />
      )}

      <Sidebar
        open={sidebarOpen}
        onToggle={() => setSidebarOpen((o) => !o)}
        sessions={sessions}
        activeId={active.id}
        onSelect={(id) => {
          setActiveId(id);
          setFocusedMessageId(null);
          setFocusedEvidenceIndex(null);
          setNotice("");
        }}
        files={sessionReadyFiles}
        onNew={handleCreateSession}
      />

      <main className="workspace" {...dropProps}>
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="ghost-icon-btn mobile-menu-btn"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
                  <rect x="3" y="3" width="18" height="18" rx="2" />
                  <line x1="9" y1="3" x2="9" y2="21" />
                </svg>
              </button>
            )}
            <span className="brand-mark">GRAFT</span>
          </div>

          <div className="topbar-right">
            {!sidebarOpen && (
              <button
                type="button"
                className="topbar-btn"
                onClick={handleCreateSession}
                title="New chat"
              >
                New chat
              </button>
            )}

            {activeInspectorMessage && (
              <button
                type="button"
                className={`topbar-btn ${inspectorOpen ? "active" : ""}`}
                onClick={() => setInspectorOpen((o) => !o)}
              >
                {inspectorOpen ? "Hide sources" : "Sources"}
              </button>
            )}

            <button
              type="button"
              className="ghost-icon-btn"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
                </svg>
              ) : (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                </svg>
              )}
            </button>
          </div>
        </header>

        <Feed
          messages={active.messages}
          busy={Boolean(active.busy)}
          health={health}
          selectedMessageId={focusedMessageId || activeInspectorMessage?.id}
          onFocusMessage={(id) => {
            setFocusedMessageId(id);
            setFocusedEvidenceIndex(null);
          }}
          onSelectCitation={handleSelectCitation}
          onOpenInspector={handleOpenInspector}
          onSelectStarter={(starter) => send(starter)}
        />

        {drag && (
          <div className="drop-overlay">Drop PDF, DOCX, or TXT files to index</div>
        )}

        <footer className="composer-footer">
          {notice && (
            <div className="notice-line" role="alert">
              <span>{notice}</span>
              <button type="button" onClick={() => setNotice("")} aria-label="Dismiss notice">
                ×
              </button>
            </div>
          )}

          <InputBar
            value={text}
            onChange={setText}
            onSend={() => send()}
            onStop={() => cancelMapRef.current[active.id]?.()}
            onPick={addFiles}
            onRemoveFile={removeAttachment}
            files={active.attachments}
            busy={Boolean(active.busy)}
            canSend={Boolean(text.trim())}
            scope={active.scope}
            onScopeChange={(nextScope) =>
              patchSession(active.id, (s) => ({
                ...s,
                scope: nextScope,
                scopeLocked: true,
              }))
            }
            hasFiles={active.attachments.length > 0}
            maxMb={maxUploadMb}
          />
        </footer>
      </main>

      <InspectorDrawer
        activeMessage={activeInspectorMessage}
        isOpen={inspectorOpen}
        onClose={() => setInspectorOpen(false)}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        focusedEvidenceIndex={focusedEvidenceIndex}
      />
    </div>
  );
}
