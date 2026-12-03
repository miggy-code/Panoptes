"""Exercise historical layouts through the current storage API."""

import json
import sqlite3
from contextlib import closing

import pytest

from panoptes import AuditDB
from panoptes.db import UnsupportedSchemaVersionError
from panoptes.schema import SCHEMA_VERSION

LEGACY_EVENTS = """
CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    agent_type TEXT NOT NULL DEFAULT 'unknown',
    session_id TEXT NOT NULL,
    run_id TEXT,
    event_type TEXT NOT NULL,
    tool_name TEXT,
    data_accessed TEXT DEFAULT '',
    agent TEXT NOT NULL,
    user_info TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    context TEXT NOT NULL,
    cost TEXT NOT NULL,
    raw_request TEXT,
    raw_response TEXT
)
"""
AGENT = {"type": "hermes", "session_id": "legacy", "run_id": "r1"}


def set_version(conn, version):
    conn.execute(
        """CREATE TABLE schema_version (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )"""
    )
    conn.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))


def create_legacy(conn, version):
    set_version(conn, version)
    conn.execute(LEGACY_EVENTS)
    if version >= 2:
        conn.execute("ALTER TABLE events ADD COLUMN call_id TEXT DEFAULT ''")
    if version == 3:
        conn.execute("ALTER TABLE events ADD COLUMN prev_hash TEXT")
        conn.execute("ALTER TABLE events ADD COLUMN event_hash TEXT")
        conn.execute("""
            CREATE UNIQUE INDEX idx_events_dedup
            ON events(session_id, event_type, call_id)
            WHERE call_id != '' AND event_type IN ('tool_call', 'tool_result')
        """)


def insert_legacy(conn, number, action, *, indexed_call=None, kind="tool_call"):
    columns = "" if indexed_call is None else ", call_id"
    value = "" if indexed_call is None else ", ?"
    row = (
        f"legacy-{number}",
        f"2026-07-10T10:0{number}:00.000Z",
        kind,
        json.dumps(AGENT),
        json.dumps(action),
    )
    conn.execute(
        f"""INSERT INTO events (
            event_id, timestamp, agent_type, session_id, run_id, event_type,
            agent, action, user_info, outcome, context, cost{columns}
        ) VALUES (?, ?, 'hermes', 'legacy', 'r1', ?, ?, ?, '{{}}',
            '{{"status":"success"}}', '{{}}', '{{}}'{value})""",
        row if indexed_call is None else (*row, indexed_call),
    )


def test_v1_migration_keeps_targets_and_all_call_deliveries(tmp_path):
    path = str(tmp_path / "v1.db")
    target = {"tool_name": "bash", "target": "looks-like-a-call"}
    call = {"tool_name": "bash", "call_id": "provider-call", "parameters": {"n": 1}}
    with closing(sqlite3.connect(path)) as conn, conn:
        create_legacy(conn, 1)
        insert_legacy(conn, 1, target, kind="tool_result")
        insert_legacy(conn, 2, target, kind="tool_result")
        insert_legacy(conn, 3, call)
        insert_legacy(conn, 4, call)
        insert_legacy(conn, 5, dict(call, parameters={"n": 2}))
        insert_legacy(conn, 6, {}, kind="model_request")

    with closing(AuditDB(path)) as db:
        assert db.get_stats()["schema_version"] == SCHEMA_VERSION
        assert {e["event_id"] for e in db.query(event_type="tool_result")} == {
            "legacy-1",
            "legacy-2",
        }
        calls = list(db.iter_events(event_type="tool_call"))
        assert [e["event_id"] for e in calls] == ["legacy-3", "legacy-4", "legacy-5"]
        assert [e["action"]["parameters"]["n"] for e in calls] == [1, 1, 2]
        assert db.query(event_type="model_request")[0]["event_id"] == "legacy-6"
        checkpoint = db.get_chain_checkpoint()
        assert (checkpoint["legacy_event_count"], checkpoint["event_count"]) == (6, 0)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(
            "SELECT DISTINCT call_id FROM events WHERE event_type = 'tool_result'"
        ).fetchall() == [("",)]


def test_v2_migration_starts_chain_after_existing_events(tmp_path):
    path = str(tmp_path / "v2.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        create_legacy(conn, 2)
        insert_legacy(conn, 1, {"tool_name": "bash"}, indexed_call="legacy-key")

    with closing(AuditDB(path)) as db:
        assert db.get_stats()["schema_version"] == SCHEMA_VERSION
        assert db.query(session_id="legacy")[0]["event_id"] == "legacy-1"
        new_id = db.insert_event(
            {
                "agent": AGENT,
                "event_type": "model_request",
                "action": {},
                "outcome": {"status": "success"},
                "context": {},
            }
        )
        checkpoint = db.get_chain_checkpoint()
        assert (checkpoint["legacy_event_count"], checkpoint["event_count"]) == (1, 1)
        assert checkpoint["coverage"] == "partial"
        assert checkpoint["first_event_id"] == new_id
        assert db.verify_chain()["valid"]


def test_v3_migration_can_correct_keys_that_converge(tmp_path):
    path = str(tmp_path / "v3.db")
    call = {"tool_name": "bash", "call_id": "shared-provider-call"}
    with closing(sqlite3.connect(path)) as conn, conn:
        create_legacy(conn, 3)
        insert_legacy(conn, 1, dict(call, target="target-a"), indexed_call="target-a")
        insert_legacy(conn, 2, dict(call, target="target-b"), indexed_call="target-b")

    with closing(AuditDB(path)) as db:
        new_id = db.insert_event(
            {
                "agent": AGENT,
                "event_type": "tool_call",
                "action": call,
                "outcome": {"status": "success"},
                "context": {},
            }
        )
        assert {e["event_id"] for e in db.query(event_type="tool_call")} == {
            "legacy-1",
            "legacy-2",
            new_id,
        }
        assert db.get_chain_checkpoint()["legacy_event_count"] == 2
        assert db.verify_chain()["valid"]

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT DISTINCT call_id FROM events").fetchall() == [
            (call["call_id"],)
        ]


@pytest.mark.parametrize(
    "open_db", [AuditDB, AuditDB.open_readonly], ids=["write", "read"]
)
def test_future_layout_is_rejected_before_current_schema_is_used(tmp_path, open_db):
    path = str(tmp_path / "future.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        set_version(conn, SCHEMA_VERSION + 1)
        conn.execute("CREATE TABLE events (future_only TEXT)")

    with pytest.raises(UnsupportedSchemaVersionError, match=str(SCHEMA_VERSION + 1)):
        open_db(path)
    with closing(sqlite3.connect(path)) as conn:
        assert [row[1] for row in conn.execute("PRAGMA table_info(events)")] == [
            "future_only"
        ]
