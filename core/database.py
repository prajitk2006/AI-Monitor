"""
database.py
-----------
SQLite-backed event log for Vision Monitor.
Stores every abnormal detection with timestamp, camera, subject ID,
heart rate, and path to a saved snapshot image.
"""

import sqlite3
import os
import threading
from datetime import datetime

DB_PATH       = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "monitor.db"))
SNAPSHOT_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "snapshots"))

_lock = threading.Lock()  # SQLite is not thread-safe by default


# ── Schema ────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    camera_id   TEXT    NOT NULL,
    subject_id  INTEGER NOT NULL,
    status      TEXT    NOT NULL,
    heart_rate  INTEGER,
    snapshot    TEXT,
    notified    INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS cameras (
    id          TEXT PRIMARY KEY,
    label       TEXT,
    location    TEXT,
    source      TEXT,
    enabled     INTEGER DEFAULT 0
);
"""


def init_db():
    """Create tables and snapshot directory if they don't exist."""
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with _get_conn() as conn:
        conn.executescript(_SCHEMA)
    print(f"[DB] Initialised at {DB_PATH}")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ── Write ─────────────────────────────────────────────────────────────────

def log_event(camera_id: str, subject_id: int, status: str,
              heart_rate: int = None, snapshot_path: str = None) -> int:
    """Insert one detection event. Returns the new row id."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _lock:
        with _get_conn() as conn:
            cur = conn.execute(
                """INSERT INTO events (timestamp, camera_id, subject_id, status, heart_rate, snapshot)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (ts, camera_id, subject_id, status, heart_rate, snapshot_path)
            )
            return cur.lastrowid


def mark_notified(event_id: int):
    with _lock:
        with _get_conn() as conn:
            conn.execute("UPDATE events SET notified=1 WHERE id=?", (event_id,))


def upsert_camera(cam_id: str, label: str, location: str, source: str, enabled: bool):
    with _lock:
        with _get_conn() as conn:
            conn.execute(
                """INSERT INTO cameras (id, label, location, source, enabled)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                       label=excluded.label, location=excluded.location,
                       source=excluded.source, enabled=excluded.enabled""",
                (cam_id, label, location, str(source), int(enabled))
            )


# ── Read ──────────────────────────────────────────────────────────────────

def get_recent_events(limit: int = 100, camera_id: str = None,
                      status: str = None) -> list[dict]:
    """Return recent events as a list of dicts, newest first."""
    query  = "SELECT * FROM events WHERE 1=1"
    params = []
    if camera_id:
        query += " AND camera_id = ?"
        params.append(camera_id)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with _get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_stats() -> dict:
    """Return summary counts for the dashboard."""
    with _get_conn() as conn:
        total    = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        abnormal = conn.execute("SELECT COUNT(*) FROM events WHERE status='Abnormal'").fetchone()[0]
        today    = conn.execute(
            "SELECT COUNT(*) FROM events WHERE DATE(timestamp)=DATE('now')"
        ).fetchone()[0]
    return {"total": total, "abnormal": abnormal, "today": today}


def get_snapshot_path(date_str: str, cam_id: str, subject_id: int) -> str:
    """
    Build a snapshot file path.
    e.g. snapshots/2026-06-24/CAM-01_subj3_143022.jpg
    """
    date_dir = os.path.join(SNAPSHOT_DIR, date_str)
    os.makedirs(date_dir, exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    fname = f"{cam_id}_subj{subject_id}_{ts}.jpg"
    return os.path.join(date_dir, fname)
