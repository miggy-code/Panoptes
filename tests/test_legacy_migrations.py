"""Opening and migrating legacy SQLite layouts."""

import json
import os
import sqlite3
import tempfile

import pytest

from panoptes import AuditDB
from panoptes.db import (
    UnsupportedSchemaVersionError,
)
from panoptes.schema import SCHEMA_VERSION


def test_migration_v1_to_v2():
    """Opening a v1 DB adds call_id without treating targets as replay keys."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "v1_legacy.db")

        # ── Build a v1 database manually ─────────────────────────────────
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("INSERT INTO schema_version (version) VALUES (1)")
        conn.execute("""
            CREATE TABLE events (
                event_id        TEXT PRIMARY KEY,
                timestamp       TEXT    NOT NULL,
                agent_type      TEXT    NOT NULL DEFAULT 'unknown',
                session_id      TEXT    NOT NULL,
                run_id          TEXT,
                event_type      TEXT    NOT NULL,
                tool_name       TEXT,
                data_accessed   TEXT    DEFAULT '',
                agent           TEXT    NOT NULL,
                user_info       TEXT    NOT NULL,
                action          TEXT    NOT NULL,
                outcome         TEXT    NOT NULL,
                context         TEXT    NOT NULL,
                cost            TEXT    NOT NULL,
                raw_request     TEXT,
                raw_response    TEXT
            )
        """)

        # Two legitimate tool_result rows happen to share a resource target.
        action_json = json.dumps(
            {
                "tool_name": "bash",
                "parameters": {},
                "target": "call-legacy-001",
                "data_accessed": [],
            }
        )
        agent_json = json.dumps(
            {"type": "hermes", "session_id": "sess-v1", "run_id": "r1"}
        )
        for evt_id, ts in [
            ("dup-1", "2026-07-05T09:00:00.000Z"),
            ("dup-2", "2026-07-05T09:01:00.000Z"),
        ]:
            conn.execute(
                "INSERT INTO events VALUES (?, ?, 'hermes', 'sess-v1', 'r1', "
                "'tool_result', 'bash', '', ?, '{}', ?, '{}', '{}', '{}', NULL, NULL)",
                (evt_id, ts, agent_json, action_json),
            )

        # A non-duplicate model_request row (should be unaffected)
        conn.execute(
            "INSERT INTO events VALUES ('unique-1', '2026-07-05T09:00:30.000Z', "
            "'hermes', 'sess-v1', 'r1', 'model_request', NULL, '', ?, '{}', '{}', '{}', '{}', '{}', NULL, NULL)",
            (agent_json,),
        )
        conn.commit()
        conn.close()

        # ── Open with AuditDB — migration should run ──────────────────────
        db = AuditDB(db_path)

        # Verify migration reached the current schema in one transaction.
        stats = db.get_stats()
        assert stats["schema_version"] == SCHEMA_VERSION, (
            f"Expected schema_version={SCHEMA_VERSION} after migration, "
            f"got {stats['schema_version']}"
        )

        db.close()

        # ── Verify via raw sqlite3 ────────────────────────────────────────
        raw = sqlite3.connect(db_path)

        # call_id column must exist
        col_names = {r[1] for r in raw.execute("PRAGMA table_info(events)")}
        assert "call_id" in col_names, "call_id column missing after migration"

        # call_id is indexed for correlation but never constrained unique.
        index_names = {r[1] for r in raw.execute("PRAGMA index_list(events)")}
        assert "idx_events_call_id" in index_names
        assert "idx_events_dedup" not in index_names

        # A target is not a true idempotency key, so both rows survive.
        rows = list(
            raw.execute("SELECT event_id FROM events WHERE event_type = 'tool_result'")
        )
        assert {row[0] for row in rows} == {"dup-1", "dup-2"}

        # No explicit action.call_id existed, so no replay key is fabricated.
        call_ids = {
            row[0]
            for row in raw.execute(
                "SELECT call_id FROM events WHERE event_type = 'tool_result'"
            )
        }
        assert call_ids == {""}

        # Non-duplicate model_request row still present
        rows2 = list(
            raw.execute(
                "SELECT event_id FROM events WHERE event_type = 'model_request'"
            )
        )
        assert len(rows2) == 1 and rows2[0][0] == "unique-1"

        raw.close()


def test_migration_preserves_all_duplicate_call_ids():
    """Migration never erases matching or conflicting legacy call deliveries."""

    def create_v1(path, second_content):
        conn = sqlite3.connect(path)
        conn.execute("""
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("INSERT INTO schema_version (version) VALUES (1)")
        conn.execute("""
            CREATE TABLE events (
                event_id        TEXT PRIMARY KEY,
                timestamp       TEXT NOT NULL,
                agent_type      TEXT NOT NULL DEFAULT 'unknown',
                session_id      TEXT NOT NULL,
                run_id          TEXT,
                event_type      TEXT NOT NULL,
                tool_name       TEXT,
                data_accessed   TEXT DEFAULT '',
                agent           TEXT NOT NULL,
                user_info       TEXT NOT NULL,
                action          TEXT NOT NULL,
                outcome         TEXT NOT NULL,
                context         TEXT NOT NULL,
                cost            TEXT NOT NULL,
                raw_request     TEXT,
                raw_response    TEXT
            )
        """)
        for index, content in enumerate(("same", second_content), start=1):
            action = json.dumps(
                {
                    "tool_name": "Write",
                    "parameters": {"path": "/tmp/a", "content": content},
                    "call_id": "legacy-provider-call",
                }
            )
            agent = json.dumps(
                {
                    "type": "hermes",
                    "session_id": "legacy-session",
                    "run_id": f"run-{index}",
                }
            )
            context = json.dumps({"turn_number": index})
            conn.execute(
                """
                INSERT INTO events (
                    event_id, timestamp, agent_type, session_id, run_id,
                    event_type, tool_name, data_accessed, agent, user_info,
                    action, outcome, context, cost, raw_request, raw_response
                ) VALUES (?, ?, 'hermes', 'legacy-session', ?, 'tool_call',
                          'Write', '', ?, '{}', ?, '{"status":"success"}',
                          ?, '{}', NULL, NULL)
                """,
                (
                    f"legacy-{index}",
                    f"2026-07-10T10:0{index}:00.000Z",
                    f"run-{index}",
                    agent,
                    action,
                    context,
                ),
            )
        conn.commit()
        conn.close()

    with tempfile.TemporaryDirectory() as tmpdir:
        replay_path = os.path.join(tmpdir, "replay.db")
        create_v1(replay_path, "same")
        replay_db = AuditDB(replay_path)
        replay_rows = replay_db.query(event_type="tool_call", limit=10)
        assert {row["event_id"] for row in replay_rows} == {
            "legacy-1",
            "legacy-2",
        }
        checkpoint = replay_db.get_chain_checkpoint()
        assert checkpoint["legacy_event_count"] == 2
        assert checkpoint["event_count"] == 0
        replay_db.close()

        conflict_path = os.path.join(tmpdir, "conflict.db")
        create_v1(conflict_path, "changed")
        conflict_db = AuditDB(conflict_path)
        conflict_rows = conflict_db.query(event_type="tool_call", limit=10)
        assert {row["event_id"] for row in conflict_rows} == {
            "legacy-1",
            "legacy-2",
        }
        assert {row["action"]["parameters"]["content"] for row in conflict_rows} == {
            "same",
            "changed",
        }
        assert conflict_db.get_chain_checkpoint()["legacy_event_count"] == 2
        conflict_db.close()

        raw = sqlite3.connect(conflict_path)
        indexes = {row[1] for row in raw.execute("PRAGMA index_list(events)")}
        raw.close()
        assert "idx_events_call_id" in indexes
        assert "idx_events_dedup" not in indexes


def test_schema_version_table():
    """Schema version table tracks migrations."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_version.db")
        db = AuditDB(db_path)

        # Check via direct SQL
        conn = sqlite3.connect(db_path)
        cur = conn.execute(
            "SELECT version, applied_at FROM schema_version ORDER BY version DESC LIMIT 1"
        )
        row = cur.fetchone()
        assert row[0] == SCHEMA_VERSION, (
            f"Expected version {SCHEMA_VERSION}, got {row[0]}"
        )
        assert row[1] is not None
        conn.close()

        db.close()


def test_future_schema_version_is_rejected():
    """A newer database must not be interpreted with older code."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "future.db")
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute(
            "INSERT INTO schema_version (version) VALUES (?)",
            (SCHEMA_VERSION + 1,),
        )
        # A future release is free to change the events layout. Version
        # rejection must happen before today's indexes inspect these columns.
        conn.execute("CREATE TABLE events (future_only TEXT)")
        conn.commit()
        conn.close()

        with pytest.raises(UnsupportedSchemaVersionError) as excinfo:
            AuditDB(db_path)
        message = str(excinfo.value)
        assert str(SCHEMA_VERSION + 1) in message
        assert str(SCHEMA_VERSION) in message
        assert "refusing to open" in message

        check = sqlite3.connect(db_path)
        columns = [row[1] for row in check.execute("PRAGMA table_info(events)")]
        check.close()
        assert columns == ["future_only"]


def test_v3_to_v4_drops_call_id_uniqueness_before_legacy_correction():
    """Migration preserves rows whose corrected explicit call_ids converge."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "v3-call-id.db")
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("INSERT INTO schema_version (version) VALUES (3)")
        conn.execute("""
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                agent_type TEXT NOT NULL DEFAULT 'unknown',
                session_id TEXT NOT NULL,
                run_id TEXT,
                event_type TEXT NOT NULL,
                tool_name TEXT,
                data_accessed TEXT DEFAULT '',
                call_id TEXT DEFAULT '',
                agent TEXT NOT NULL,
                user_info TEXT NOT NULL,
                action TEXT NOT NULL,
                outcome TEXT NOT NULL,
                context TEXT NOT NULL,
                cost TEXT NOT NULL,
                raw_request TEXT,
                raw_response TEXT,
                prev_hash TEXT,
                event_hash TEXT
            )
        """)
        conn.execute("""
            CREATE UNIQUE INDEX idx_events_dedup
            ON events(session_id, event_type, call_id)
            WHERE call_id != ''
              AND event_type IN ('tool_call', 'tool_result')
        """)
        for index, legacy_key in enumerate(
            ("legacy-target-a", "legacy-target-b"),
            start=1,
        ):
            action = json.dumps(
                {
                    "tool_name": "bash",
                    "parameters": {"attempt": index},
                    "target": legacy_key,
                    "call_id": "shared-provider-call",
                }
            )
            agent = json.dumps(
                {
                    "type": "hermes",
                    "session_id": "migration-session",
                    "run_id": f"run-{index}",
                }
            )
            conn.execute(
                """
                INSERT INTO events (
                    event_id, timestamp, agent_type, session_id, run_id,
                    event_type, tool_name, data_accessed, call_id, agent,
                    user_info, action, outcome, context, cost
                ) VALUES (?, ?, 'hermes', 'migration-session', ?, 'tool_call',
                          'bash', '', ?, ?, '{}', ?, '{"status":"success"}',
                          '{}', '{}')
                """,
                (
                    f"legacy-event-{index}",
                    f"2026-07-10T10:0{index}:00.000Z",
                    f"run-{index}",
                    legacy_key,
                    agent,
                    action,
                ),
            )
        conn.commit()
        conn.close()

        db = AuditDB(db_path)
        assert db.get_stats()["total_events"] == 2
        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["legacy_event_count"] == 2
        assert checkpoint["event_count"] == 0

        third_id = db.insert_event(
            {
                "event_id": "new-delivery",
                "timestamp": "2026-07-10T10:03:00.000Z",
                "agent": {
                    "type": "hermes",
                    "session_id": "migration-session",
                    "run_id": "run-3",
                },
                "event_type": "tool_call",
                "action": {
                    "tool_name": "bash",
                    "parameters": {"attempt": 3},
                    "call_id": "shared-provider-call",
                },
                "outcome": {"status": "success"},
                "context": {},
            }
        )
        assert third_id == "new-delivery"
        assert db.get_stats()["total_events"] == 3
        assert db.verify_chain()["valid"]
        db.close()

        raw = sqlite3.connect(db_path)
        call_ids = [
            row[0]
            for row in raw.execute("SELECT call_id FROM events ORDER BY timestamp")
        ]
        indexes = {row[1] for row in raw.execute("PRAGMA index_list(events)")}
        version = raw.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
        raw.close()

        assert call_ids == ["shared-provider-call"] * 3
        assert "idx_events_dedup" not in indexes
        assert "idx_events_call_id" in indexes
        assert version == SCHEMA_VERSION


def test_migration_v2_to_v3():
    """Opening a v2 database adds hash-chain columns and v3 tables, keeps data."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "v2_legacy.db")

        # ── Build a v2 database manually (has call_id, no hash columns) ───
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.execute("INSERT INTO schema_version (version) VALUES (2)")
        conn.execute("""
            CREATE TABLE events (
                event_id        TEXT PRIMARY KEY,
                timestamp       TEXT NOT NULL,
                agent_type      TEXT NOT NULL DEFAULT 'unknown',
                session_id      TEXT NOT NULL,
                run_id          TEXT,
                event_type      TEXT NOT NULL,
                tool_name       TEXT,
                data_accessed   TEXT DEFAULT '',
                call_id         TEXT DEFAULT '',
                agent           TEXT NOT NULL,
                user_info       TEXT NOT NULL,
                action          TEXT NOT NULL,
                outcome         TEXT NOT NULL,
                context         TEXT NOT NULL,
                cost            TEXT NOT NULL,
                raw_request     TEXT,
                raw_response    TEXT
            )
        """)
        agent_json = json.dumps(
            {"type": "hermes", "session_id": "sess-v2", "run_id": "r1"}
        )
        conn.execute(
            "INSERT INTO events VALUES ('v2-evt-1', '2026-07-01T10:00:00.000Z', "
            "'hermes', 'sess-v2', 'r1', 'tool_call', 'terminal', '', 'c1', "
            "?, '{}', '{}', '{\"status\": \"success\"}', '{}', '{}', NULL, NULL)",
            (agent_json,),
        )
        conn.commit()
        conn.close()

        # ── Open with AuditDB — v2 → v3 migration should run ──────────────
        db = AuditDB(db_path)
        stats = db.get_stats()
        assert stats["schema_version"] == SCHEMA_VERSION, (
            f"Expected schema_version={SCHEMA_VERSION} after migration, "
            f"got {stats['schema_version']}"
        )

        # Existing data survives and stays queryable
        events = db.query(session_id="sess-v2")
        assert len(events) == 1 and events[0]["event_id"] == "v2-evt-1"

        # New inserts work against the migrated table
        new_event_id = db.insert_event(
            {
                "agent": {"type": "hermes", "session_id": "sess-v2", "run_id": "r2"},
                "event_type": "tool_call",
                "action": {"tool_name": "read_file", "parameters": {}},
                "outcome": {"status": "success"},
                "context": {},
            }
        )
        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["event_count"] == 1
        assert checkpoint["legacy_event_count"] == 1
        assert checkpoint["coverage"] == "partial"
        assert checkpoint["first_event_id"] == new_event_id
        assert db.verify_chain()["valid"]
        db.close()

        # ── Verify via raw sqlite3 ────────────────────────────────────────
        raw = sqlite3.connect(db_path)
        col_names = {r[1] for r in raw.execute("PRAGMA table_info(events)")}
        assert "prev_hash" in col_names and "event_hash" in col_names, (
            "hash-chain columns missing after v2 → v3 migration"
        )
        legacy_hashes = raw.execute(
            "SELECT prev_hash, event_hash FROM events WHERE event_id = 'v2-evt-1'"
        ).fetchone()
        new_hashes = raw.execute(
            "SELECT prev_hash, event_hash FROM events WHERE event_id = ?",
            (new_event_id,),
        ).fetchone()
        assert legacy_hashes == (None, None)
        assert all(new_hashes)
        table_names = {
            r[0]
            for r in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert "chain_meta" in table_names
        raw.close()
