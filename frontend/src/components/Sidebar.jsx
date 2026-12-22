export default function Sidebar({ open, onToggle, sessions, activeId, onSelect, onNew, files }) {
  return (
    <aside className={`sidebar ${open ? "open" : "closed"}`} aria-label="Chat history">
      <div className="sidebar-top">
        <button
          type="button"
          className="ghost-icon-btn"
          onClick={onToggle}
          aria-label={open ? "Close sidebar" : "Open sidebar"}
          title={open ? "Close sidebar" : "Open sidebar"}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
            <rect x="3" y="3" width="18" height="18" rx="2" />
            <line x1="9" y1="3" x2="9" y2="21" />
          </svg>
        </button>
        {open && (
          <button type="button" className="new-chat-btn" onClick={onNew}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="12" y1="5" x2="12" y2="19" />
              <line x1="5" y1="12" x2="19" y2="12" />
            </svg>
            New chat
          </button>
        )}
      </div>

      {open && (
        <div className="sidebar-scroll">
          <div className="sidebar-section">
            <span className="sidebar-label">Chats</span>
            <ul className="sidebar-list">
              {sessions.map((s) => (
                <li key={s.id}>
                  <button
                    type="button"
                    className={`sidebar-item ${s.id === activeId ? "active" : ""}`}
                    onClick={() => onSelect(s.id)}
                    title={s.title}
                  >
                    {s.title}
                  </button>
                </li>
              ))}
            </ul>
          </div>

          {files.length > 0 && (
            <div className="sidebar-section">
              <span className="sidebar-label">Session files</span>
              <ul className="sidebar-list">
                {files.map((name, idx) => (
                  <li key={`${idx}-${name}`} className="sidebar-file" title={name}>
                    {name}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
