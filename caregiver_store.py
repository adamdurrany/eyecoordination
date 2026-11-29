"""Local SQLite event store shared by EyeComm patient and caregiver apps."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "eyecomm_caregiver.db"


@contextmanager
def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def initialise_store():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patient_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                label TEXT NOT NULL,
                spoken_phrase TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'new',
                acknowledged_at TEXT,
                resolved_at TEXT,
                caregiver_note TEXT,
                patient_ack_notified_at TEXT,
                patient_resolved_notified_at TEXT
            )
        """)
        existing_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(patient_events)").fetchall()
        }
        if "resolved_at" not in existing_columns:
            conn.execute("ALTER TABLE patient_events ADD COLUMN resolved_at TEXT")
        if "caregiver_note" not in existing_columns:
            conn.execute("ALTER TABLE patient_events ADD COLUMN caregiver_note TEXT")
        if "patient_ack_notified_at" not in existing_columns:
            conn.execute(
                "ALTER TABLE patient_events ADD COLUMN patient_ack_notified_at TEXT"
            )
        if "patient_resolved_notified_at" not in existing_columns:
            conn.execute(
                "ALTER TABLE patient_events ADD COLUMN patient_resolved_notified_at TEXT"
            )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_patient_events_created
            ON patient_events(created_at DESC)
        """)


def log_patient_event(label: str, spoken_phrase: str, emergency: bool = False,
                      patient_id: str = "patient-001") -> int:
    initialise_store()
    event_type = "emergency" if emergency else "message"
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect() as conn:
        cursor = conn.execute(
            """INSERT INTO patient_events
               (patient_id, event_type, label, spoken_phrase, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (patient_id, event_type, label, spoken_phrase, created_at),
        )
        return int(cursor.lastrowid)


def get_recent_events(limit: int = 100):
    initialise_store()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM patient_events
               ORDER BY id DESC LIMIT ?""",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_pending_emergencies():
    initialise_store()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM patient_events
               WHERE event_type='emergency' AND status='new'
               ORDER BY id ASC"""
        ).fetchall()
    return [dict(row) for row in rows]


def acknowledge_event(event_id: int):
    initialise_store()
    acknowledged_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            """UPDATE patient_events
               SET status='acknowledged', acknowledged_at=?
               WHERE id=? AND event_type='emergency'""",
            (acknowledged_at, int(event_id)),
        )


def clear_message_history():
    """Optional development helper; does not clear pending emergency records."""
    initialise_store()
    with _connect() as conn:
        conn.execute("DELETE FROM patient_events WHERE event_type='message'")


def resolve_event(event_id: int, caregiver_note: str = ""):
    """Mark an emergency request resolved after caregiver action."""
    initialise_store()
    resolved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            """UPDATE patient_events
               SET status='resolved', resolved_at=?, caregiver_note=?
               WHERE id=? AND event_type='emergency'""",
            (resolved_at, str(caregiver_note).strip(), int(event_id)),
        )


def get_emergency_history(limit: int = 100):
    """Return recent emergency records, including acknowledged/resolved requests."""
    initialise_store()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM patient_events
               WHERE event_type='emergency'
               ORDER BY id DESC LIMIT ?""",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_unnotified_patient_updates(patient_id: str = "patient-001", limit: int = 20):
    """Return caregiver status changes not yet delivered to the patient interface."""
    initialise_store()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT id, patient_id, label, acknowledged_at, resolved_at,
                      patient_ack_notified_at, patient_resolved_notified_at
               FROM patient_events
               WHERE patient_id=? AND event_type='emergency'
                 AND (
                    (acknowledged_at IS NOT NULL AND patient_ack_notified_at IS NULL)
                    OR
                    (resolved_at IS NOT NULL AND patient_resolved_notified_at IS NULL)
                 )
               ORDER BY id ASC
               LIMIT ?""",
            (patient_id, max(1, min(int(limit), 100))),
        ).fetchall()

    updates = []
    for row in rows:
        item = dict(row)
        if item["acknowledged_at"] and not item["patient_ack_notified_at"]:
            updates.append({
                "event_id": item["id"],
                "label": item["label"],
                "notification_type": "acknowledged",
            })
        if item["resolved_at"] and not item["patient_resolved_notified_at"]:
            updates.append({
                "event_id": item["id"],
                "label": item["label"],
                "notification_type": "resolved",
            })
    return updates[:max(1, min(int(limit), 100))]


def mark_patient_update_notified(event_id: int, notification_type: str):
    """Mark one caregiver status update as delivered to the patient interface."""
    initialise_store()
    notified_at = datetime.now().astimezone().isoformat(timespec="seconds")
    if notification_type == "acknowledged":
        column = "patient_ack_notified_at"
    elif notification_type == "resolved":
        column = "patient_resolved_notified_at"
    else:
        raise ValueError("notification_type must be 'acknowledged' or 'resolved'")

    with _connect() as conn:
        conn.execute(
            f"UPDATE patient_events SET {column}=? WHERE id=? AND event_type='emergency'",
            (notified_at, int(event_id)),
        )
