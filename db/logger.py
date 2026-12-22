"""SQLite persistence for query logs and uploaded document metadata.

Usage:
    from db.logger import init_db, log_query, get_logs

    init_db()  # run once at startup
    log_query(
        query_text="What are the return policy terms?",
        system="graft",
        latency_ms=842,
        modules_fired=["fact_lookup", "contradiction_detection"],
        retrieval_depth="leaf",
        accuracy_flag=None,  # filled in later during benchmarking
    )
    rows = get_logs(system="graft")
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings

_INITIAL_SETTINGS_DB_PATH = Path(settings.db_path)
DB_PATH: Path = _INITIAL_SETTINGS_DB_PATH
VALID_ACCURACY_FLAGS = {"correct", "incorrect", "unscored"}
_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()


def _resolve_db_path() -> Path:
    """Return the active SQLite path, honouring both settings and test monkeypatches."""
    if Path(DB_PATH) != _INITIAL_SETTINGS_DB_PATH:
        return Path(DB_PATH)
    return Path(settings.db_path)


def _validate_accuracy_flag(accuracy_flag: str | None) -> None:
    if accuracy_flag is not None and accuracy_flag not in VALID_ACCURACY_FLAGS:
        raise ValueError(f"accuracy_flag must be one of {sorted(VALID_ACCURACY_FLAGS)} or None")


@contextmanager
def get_connection():
    """Context manager so every caller gets a connection that's always closed."""
    db_path = _resolve_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create the query_logs and uploads tables if they don't already exist."""
    db_path = _resolve_db_path()
    resolved = str(db_path.resolve())
    with _INIT_LOCK:
        if resolved in _INITIALIZED_PATHS and db_path.exists():
            return
        with get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    system TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    latency_ms REAL,
                    modules_fired TEXT,
                    retrieval_depth TEXT,
                    accuracy_flag TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_query_logs_system_timestamp
                ON query_logs (system, timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploads (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
        _INITIALIZED_PATHS.add(resolved)


def log_query(
    query_text: str,
    system: str,
    latency_ms: float | None = None,
    modules_fired: list[str] | None = None,
    retrieval_depth: str | None = None,
    accuracy_flag: str | None = None,
) -> int:
    """Insert one query log row and return its row id."""
    _validate_accuracy_flag(accuracy_flag)
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO query_logs
                (query_text, system, timestamp, latency_ms,
                 modules_fired, retrieval_depth, accuracy_flag)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_text,
                system,
                datetime.now(timezone.utc).isoformat(),
                latency_ms,
                json.dumps(modules_fired) if modules_fired is not None else None,
                retrieval_depth,
                accuracy_flag,
            ),
        )
        row_id = cursor.lastrowid
        if row_id is None:
            raise RuntimeError("insert returned no row id")
        return int(row_id)


def update_accuracy(log_id: int, accuracy_flag: str | None) -> None:
    """Update the accuracy_flag for an existing log row."""
    _validate_accuracy_flag(accuracy_flag)
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE query_logs SET accuracy_flag = ? WHERE id = ?",
            (accuracy_flag, log_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"No query_logs row found for id={log_id}")


def build_system_where(system: str | None) -> tuple[str, tuple[Any, ...]]:
    """Return a SQL predicate (without WHERE) and params for a system filter.

    Supports exact matches (e.g. ``"graft"``) and trailing ``*`` prefix
    wildcards (e.g. ``"benchmark_*"``). Returns ``("", ())`` when unfiltered.
    """
    if not system:
        return "", ()
    if system.endswith("*"):
        prefix = system[:-1]
        if not prefix:
            return "", ()
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return "system LIKE ? ESCAPE '\\'", (f"{escaped}%",)
    return "system = ?", (system,)


def get_logs(system: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """Fetch logged rows, most recent first."""
    if limit <= 0:
        raise ValueError("limit must be a positive integer")

    predicate, params = build_system_where(system)
    where_sql = f"WHERE {predicate}" if predicate else ""

    with get_connection() as conn:
        cursor = conn.execute(
            f"""
            SELECT * FROM query_logs
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (*params, limit),
        )

        rows: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            row_dict = dict(row)
            if row_dict["modules_fired"]:
                row_dict["modules_fired"] = json.loads(row_dict["modules_fired"])
            rows.append(row_dict)
        return rows


def create_upload(
    upload_id: str,
    name: str,
    size: int,
    path: str | Path,
    status: str = "uploaded",
) -> dict[str, Any]:
    """Persist a newly uploaded file record."""
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO uploads (id, name, size, path, status, error, created_at)
            VALUES (?, ?, ?, ?, ?, NULL, ?)
            """,
            (upload_id, name, size, str(path), status, created_at),
        )
    return {
        "id": upload_id,
        "name": name,
        "size": size,
        "path": str(path),
        "status": status,
        "error": None,
        "created_at": created_at,
    }


def update_upload_status(upload_id: str, status: str, error: str | None = None) -> None:
    """Update the processing status (and optional error) for an upload."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE uploads SET status = ?, error = ? WHERE id = ?",
            (status, error, upload_id),
        )


def get_upload(upload_id: str) -> dict[str, Any] | None:
    """Return a single upload record by ID, or None if not found."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
    return dict(row) if row is not None else None


def get_uploads_by_ids(upload_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch multiple upload records keyed by ID."""
    if not upload_ids:
        return {}
    placeholders = ",".join("?" for _ in upload_ids)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM uploads WHERE id IN ({placeholders})",
            tuple(upload_ids),
        ).fetchall()
    return {row["id"]: dict(row) for row in rows}


def mark_stale_uploads_failed() -> int:
    """Mark any interrupted in-flight uploads as failed on server startup."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE uploads
            SET status = 'failed', error = 'Interrupted by server restart'
            WHERE status IN ('uploaded', 'parsing')
            """
        )
        return int(cursor.rowcount)


if __name__ == "__main__":
    init_db()

    new_id = log_query(
        query_text="What are the return policy terms?",
        system="graft",
        latency_ms=842.5,
        modules_fired=["fact_lookup", "contradiction_detection"],
        retrieval_depth="leaf",
    )
    print(f"Inserted log row with id={new_id}")

    update_accuracy(new_id, "correct")
    print("Updated accuracy flag")

    logs = get_logs(system="graft")
    print(f"Fetched {len(logs)} log(s):")
    for log in logs:
        print(f"  {log}")

    assert len(logs) >= 1, "Expected at least one log row after insert"
    assert logs[0]["query_text"] == "What are the return policy terms?"
    assert logs[0]["modules_fired"] == ["fact_lookup", "contradiction_detection"]
    assert logs[0]["accuracy_flag"] == "correct"
    print("\nSmoke test passed.")
