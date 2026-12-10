import { fmtSize } from "../api";

export default function AttachmentTray({ files, onRemove }) {
  if (!files.length) return null;

  return (
    <ul className="attachment-tray" aria-label="Attached files">
      {files.map((f) => (
        <li key={f.id} className={`attachment-pill ${f.state}`}>
          <span className="attachment-name" title={f.file?.name}>
            {f.file?.name}
          </span>
          <span className="attachment-status">
            {f.state === "uploading" && `${f.progress ?? 0}%`}
            {(f.state === "queued" || f.state === "uploaded") && "Queued…"}
            {(f.state === "processing" || f.state === "parsing") && "Indexing…"}
            {f.state === "ready" && fmtSize(f.file?.size || 0)}
            {f.state === "failed" && (f.error || "Failed")}
          </span>
          {["queued", "ready", "failed"].includes(f.state) && (
            <button
              type="button"
              className="attachment-remove"
              onClick={() => onRemove(f.id)}
              aria-label={`Remove ${f.file?.name}`}
            >
              ×
            </button>
          )}
        </li>
      ))}
    </ul>
  );
}
