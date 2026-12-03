"""Event insertion, replay, transaction, and database access contracts."""

import json
import os
import sqlite3
import stat
import tempfile
import threading
import uuid

import pytest

from panoptes import AuditDB, ValidationError, normalize_event
from panoptes.capture import HERMES_CAPABILITIES
from panoptes.db import (
    EventConflictError,
)


def test_insert_normalizes_and_redacts_stored_events(tmp_path):
    db = AuditDB(str(tmp_path / "audit.db"))
    try:
        event_id = db.insert_event(
            {
                "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                "event_type": "tool_call",
                "action": {
                    "tool_name": "read_file",
                    "parameters": {"path": "/srv/prod/config", "password": "secret123"},
                },
                "outcome": {"status": "pending"},
                "context": {},
            }
        )
        stored = db.query()[0]
        assert stored["event_id"] == event_id
        assert stored["timestamp"]
        assert "prod" in stored["action"]["data_accessed"]
        assert stored["action"]["parameters"]["password"] == "[REDACTED]"
        assert "secret123" not in json.dumps(stored)
        assert db.verify_chain()["valid"]
    finally:
        db.close()


def test_in_memory_database_persists_across_operation_connections():
    """The documented :memory: path shares state across DB operations."""

    db = AuditDB(":memory:")
    event_id = db.insert_event(
        {
            "agent": {"type": "hermes", "session_id": "memory", "run_id": "run-1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
    )
    assert event_id
    assert db.get_stats()["total_events"] == 1
    assert [event["event_id"] for event in db.query()] == [event_id]
    assert db.get_chain_checkpoint()["event_count"] == 1
    assert db.verify_chain()["valid"]
    db.close()


def test_call_id_is_correlation_not_idempotency():
    """A call_id never suppresses a distinct event, matching or changed."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "semantic-dedup.db"))
        base = {
            "event_id": "call-observation-1",
            "timestamp": "2026-07-10T10:00:00.000Z",
            "agent": {
                "type": "claude_code",
                "session_id": "semantic-session",
                "run_id": "run-1",
            },
            "event_type": "tool_call",
            "action": {
                "tool_name": "Write",
                "parameters": {
                    "file_path": "/tmp/test.txt",
                    "content": "hello",
                },
                "call_id": "provider-call-stable",
                "data_accessed": [],
            },
            "outcome": {"status": "success"},
            "context": {"turn_number": 1, "user_message": "first observation"},
        }

        first_id = db.insert_event(base)
        before = db.get_chain_checkpoint()

        # Replayed history can be observed in a later run/turn and receive a
        # new event envelope while still representing the exact same call.
        replay = {
            **base,
            "event_id": "call-observation-2",
            "timestamp": "2026-07-10T10:05:00.000Z",
            "agent": {
                **base["agent"],
                "run_id": "run-2",
            },
            "context": {
                "turn_number": 9,
                "user_message": "history replay",
            },
        }
        replay_id = db.insert_event(replay)
        assert replay_id != first_id
        after_replay = db.get_chain_checkpoint()
        assert after_replay["event_count"] == before["event_count"] + 1
        assert after_replay["head"] != before["head"]
        assert db.get_stats()["total_events"] == 2

        changed_work = {
            **replay,
            "event_id": "call-observation-3",
            "action": {
                **base["action"],
                "parameters": {
                    "file_path": "/tmp/test.txt",
                    "content": "different content",
                },
            },
        }
        changed_id = db.insert_event(changed_work)
        assert len({first_id, replay_id, changed_id}) == 3
        assert db.get_chain_checkpoint()["event_count"] == 3
        assert db.get_stats()["total_events"] == 3
        assert db.verify_chain()["valid"]
        db.close()


def test_validation_error_on_insert():
    """insert_event raises ValidationError for invalid events."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_validation.db")
        db = AuditDB(db_path)

        # Missing agent
        with pytest.raises(ValidationError):
            db.insert_event(
                {
                    "event_type": "tool_call",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {},
                }
            )

        db.close()


def test_concurrent_access():
    """Basic thread-safety test: multiple threads inserting events."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_threads.db")
        db = AuditDB(db_path)

        errors = []
        count_per_thread = 50

        def insert_events(thread_id):
            try:
                sid = uuid.uuid4().hex
                for i in range(count_per_thread):
                    db.insert_event(
                        {
                            "agent": {
                                "type": "hermes",
                                "session_id": sid,
                                "run_id": "r1",
                            },
                            "event_type": "tool_call",
                            "action": {
                                "tool_name": "read_file",
                                "parameters": {},
                                "data_accessed": [],
                            },
                            "outcome": {"status": "success"},
                            "context": {
                                "turn_number": i,
                                "user_message": f"thread {thread_id} msg {i}",
                            },
                        }
                    )
            except Exception as e:
                errors.append(str(e))

        threads = []
        for tid in range(4):
            t = threading.Thread(target=insert_events, args=(tid,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"

        stats = db.get_stats()
        expected = 4 * count_per_thread
        assert stats["total_events"] == expected, (
            f"Expected {expected} events, got {stats['total_events']}"
        )
        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["event_count"] == expected
        verification = db.verify_chain()
        assert verification["valid"], verification
        assert verification["checked_events"] == expected

        db.close()


def test_short_lived_threads_release_connections():
    """A request thread must not leave its SQLite connection open forever."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "connections.db"))

        def read_stats():
            db.get_stats()

        for _ in range(25):
            thread = threading.Thread(target=read_stats)
            thread.start()
            thread.join()

        assert len(db._all_conns) == 0
        db.close()


def test_insert_events_batch():
    """insert_events inserts a batch atomically and returns ids in order."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_batch.db")
        db = AuditDB(db_path)

        sid = uuid.uuid4().hex

        def _evt(n):
            return {
                "agent": {"type": "hermes", "session_id": sid, "run_id": "r1"},
                "event_type": "tool_call",
                "action": {
                    "tool_name": f"tool_{n}",
                    "parameters": {},
                    "data_accessed": [],
                },
                "outcome": {"status": "success"},
                "context": {"turn_number": n},
            }

        events = [_evt(i) for i in range(3)]
        ids = db.insert_events(events)

        # Must return the right number of ids
        assert len(ids) == 3, f"Expected 3 ids, got {len(ids)}"
        # All ids must be non-empty strings
        assert all(isinstance(eid, str) and eid for eid in ids), f"Bad ids: {ids}"
        # All ids must be distinct (no accidental dedup across unrelated events)
        assert len(set(ids)) == 3, f"Expected 3 distinct ids, got {ids}"

        # All events must be in the DB
        stats = db.get_stats()
        assert stats["total_events"] == 3
        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["event_count"] == 3
        assert checkpoint["coverage"] == "complete"
        assert checkpoint["checkpoint_scope"] == "database_internal"
        assert checkpoint["external_anchor_required"] is True
        assert db.verify_chain()["valid"]

        # insert_event (single) still works and shares the code path
        eid_single = db.insert_event(_evt(99))
        assert isinstance(eid_single, str) and eid_single

        db.close()


def test_event_id_conflicts_and_invalid_events_are_never_silent():
    """Only an identical canonical payload may reuse an event_id."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "conflicts.db"))
        event = {
            "event_id": "fixed-event-id",
            "timestamp": "2026-07-10T10:00:00.000Z",
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success", "summary": "original"},
            "context": {"turn_number": 1},
        }

        first = db.insert_event(event)
        before = db.get_chain_checkpoint()
        assert db.insert_event(event) == first
        assert db.get_chain_checkpoint() == before

        conflicting = {
            **event,
            "outcome": {"status": "error", "summary": "rewritten"},
        }
        with pytest.raises(EventConflictError, match="different canonical payload"):
            db.insert_event(conflicting)

        invalid = {
            "event_id": "invalid-null-session",
            "agent": {"type": "hermes", "session_id": None, "run_id": "r1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
        with pytest.raises((ValidationError, sqlite3.IntegrityError)):
            db.insert_event(invalid)

        rows = db.query(limit=20)
        assert len(rows) == 1
        assert rows[0]["outcome"]["summary"] == "original"
        assert db.get_chain_checkpoint() == before
        assert db.verify_chain()["valid"]
        db.close()


def test_redaction_cannot_collapse_distinct_secret_bearing_event_replays():
    """Duplicate IDs with erased secret differences must fail, never disappear."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "redacted-conflicts.db"))
        base = {
            "event_id": "secret-bearing-event",
            "timestamp": "2026-07-10T10:00:00.000Z",
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "tool_call",
            "action": {
                "tool_name": "database_login",
                "parameters": {"username": "alice", "password": "first-secret"},
            },
            "outcome": {"status": "pending"},
            "context": {},
        }

        db.insert_event(base)
        before = db.get_chain_checkpoint()

        for retry in (
            base,
            {
                **base,
                "action": {
                    **base["action"],
                    "parameters": {
                        "username": "alice",
                        "password": "different-secret",
                    },
                },
            },
        ):
            with pytest.raises(EventConflictError, match="cannot be proven identical"):
                db.insert_event(retry)

        # A canonical read-back contains only the placeholder and is safe to
        # replay idempotently for transport recovery.
        stored = db.query(limit=1)[0]
        assert stored["action"]["parameters"]["password"] == "[REDACTED]"
        assert db.insert_event(stored) == base["event_id"]
        assert db.get_chain_checkpoint() == before
        assert db.get_stats()["total_events"] == 1
        assert db.verify_chain()["valid"]
        db.close()


def test_explicit_event_id_requires_stable_timestamp():
    """Generated timestamps cannot underpin stable event_id idempotency."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "stable-envelope.db"))
        event = {
            "event_id": "stable-id",
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
        for _ in range(2):
            with pytest.raises(
                ValidationError, match="timestamp is required when event_id is provided"
            ):
                db.insert_event(event)

        assert db.get_stats()["total_events"] == 0
        assert db.get_chain_checkpoint()["event_count"] == 0
        db.close()


def test_query_round_trip_is_idempotent_with_derived_metadata():
    """A stored canonical event can be replayed without advancing the chain."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "round-trip.db"))
        event = {
            "event_id": "round-trip-prod",
            "timestamp": "2026-07-10T10:00:00.000Z",
            "agent": {
                "type": "hermes",
                "session_id": "round-trip-session",
                "run_id": "round-trip-run",
            },
            "event_type": "tool_call",
            "action": {
                "tool_name": "read_file",
                "parameters": {"path": "/srv/prod/config.json"},
                "target": "/srv/prod/config.json",
            },
            "outcome": {"status": "success"},
            "context": {"turn_number": 1},
        }

        assert db.insert_event(event) == "round-trip-prod"
        stored = db.query(limit=1)[0]
        assert "prod" in stored["action"]["derived_data_accessed"]
        assert "prod" in stored["action"]["data_accessed"]
        before = db.get_chain_checkpoint()

        assert db.insert_event(stored) == "round-trip-prod"
        assert db.get_chain_checkpoint() == before
        assert db.get_stats()["total_events"] == 1
        assert db.verify_chain()["valid"]
        db.close()


def test_query_round_trip_is_idempotent_with_safe_capture_metadata():
    """A safe authorization phase label is not mistaken for lost credentials."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "capture-replay.db"))
        event = normalize_event(
            {
                "event_id": "capture-replay-event",
                "timestamp": "2026-07-17T12:00:00Z",
                "agent": {
                    "type": "hermes",
                    "session_id": "capture-session",
                    "run_id": "capture-run",
                },
                "event_type": "decision_point",
                "action": {
                    "tool_name": "read_file",
                    "parameters": {"path": "README.md"},
                },
                "outcome": {"status": "success"},
                "context": {
                    "capture": HERMES_CAPABILITIES.as_context(
                        authorization_check="pre_execution",
                    ),
                },
            }
        )

        event_id = db.insert_event(event)
        before = db.get_chain_checkpoint()
        stored = db.query(event_type="decision_point", limit=1)[0]

        assert db.insert_event(stored) == event_id
        assert db.get_chain_checkpoint() == before
        db.close()


def test_shared_target_without_call_id_is_not_deduplicated():
    """Repeated calls to one resource remain distinct without a true call_id."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "targets.db"))
        ids = []
        for i, content in enumerate(("first", "second")):
            ids.append(
                db.insert_event(
                    {
                        "event_id": f"target-event-{i}",
                        "timestamp": f"2026-07-10T10:00:0{i}.000Z",
                        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                        "event_type": "tool_call",
                        "action": {
                            "tool_name": "write_file",
                            "target": "/tmp/shared.txt",
                            "parameters": {"content": content},
                        },
                        "outcome": {"status": "success"},
                        "context": {"turn_number": i},
                    }
                )
            )

        assert ids == ["target-event-0", "target-event-1"]
        assert len(db.query(event_type="tool_call", limit=20)) == 2
        assert db.get_chain_checkpoint()["event_count"] == 2
        assert db.verify_chain()["valid"]
        db.close()


def test_database_permissions_and_symlink_rejection():
    """POSIX storage defaults to owner-only files and rejects DB symlinks."""
    if os.name != "posix":
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        private_dir = os.path.join(tmpdir, "private")
        db_path = os.path.join(private_dir, "audit.db")
        db = AuditDB(db_path)
        assert stat.S_IMODE(os.stat(private_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db_path).st_mode) & 0o177 == 0

        conn = db._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE chain_meta SET value = value WHERE key = 'not-present'"
            )
            for path in (f"{db_path}-wal", f"{db_path}-shm"):
                if os.path.exists(path):
                    assert stat.S_IMODE(os.stat(path).st_mode) & 0o177 == 0
            conn.rollback()
        finally:
            db._put_conn(conn)
        db.close()

        target = os.path.join(tmpdir, "target.db")
        with open(target, "wb"):
            pass
        link = os.path.join(tmpdir, "linked.db")
        os.symlink(target, link)
        with pytest.raises(ValueError, match="(?i)symlink"):
            AuditDB(link)


def test_insert_events_preserves_replays_within_batch():
    """Two generated events sharing call_id are both stored in one batch."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_batch_dedup.db")
        db = AuditDB(db_path)

        sid = uuid.uuid4().hex
        call_id = "call-batch-dedup-001"

        def _tool_result():
            return {
                "agent": {"type": "hermes", "session_id": sid, "run_id": "r1"},
                "event_type": "tool_result",
                "action": {
                    "tool_name": "bash",
                    "parameters": {},
                    "call_id": call_id,
                    "data_accessed": [],
                },
                "outcome": {"status": "success"},
                "context": {},
            }

        # Two observations in one batch get distinct event IDs and chain links.
        ids = db.insert_events([_tool_result(), _tool_result()])
        assert len(ids) == 2
        assert ids[0] != ids[1]

        stats = db.get_stats()
        assert stats["total_events"] == 2
        assert db.get_chain_checkpoint()["event_count"] == 2
        assert db.verify_chain()["valid"]

        db.close()


def test_insert_events_preserves_replay_against_existing():
    """A later event with the same call_id remains a separate observation."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_batch_preexist.db")
        db = AuditDB(db_path)

        sid = uuid.uuid4().hex
        call_id = "call-preexist-001"

        base = {
            "agent": {"type": "hermes", "session_id": sid, "run_id": "r1"},
            "event_type": "tool_result",
            "action": {
                "tool_name": "bash",
                "parameters": {},
                "call_id": call_id,
                "data_accessed": [],
            },
            "outcome": {"status": "success"},
            "context": {},
        }

        # Pre-insert the event
        existing_id = db.insert_event(dict(base))
        assert existing_id

        # Batch: one repeated call_id plus another event.
        new_event = {
            "agent": {"type": "hermes", "session_id": sid, "run_id": "r1"},
            "event_type": "tool_call",
            "action": {
                "tool_name": "bash",
                "parameters": {},
                "data_accessed": [],
            },
            "outcome": {"status": "success"},
            "context": {},
        }
        ids = db.insert_events([dict(base), new_event])

        assert ids[0] != existing_id
        assert ids[1] and ids[1] != existing_id
        assert ids[0] != ids[1]

        stats = db.get_stats()
        assert stats["total_events"] == 3
        assert db.get_chain_checkpoint()["event_count"] == 3
        assert db.verify_chain()["valid"]

        db.close()


def test_insert_events_rollback_on_bad_event():
    """A bad event in the batch causes a full rollback — no partial inserts."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_batch_rollback.db")
        db = AuditDB(db_path)

        sid = uuid.uuid4().hex

        valid_event = {
            "agent": {"type": "hermes", "session_id": sid, "run_id": "r1"},
            "event_type": "tool_call",
            "action": {"tool_name": "read_file", "parameters": {}, "data_accessed": []},
            "outcome": {"status": "success"},
            "context": {},
        }
        # Invalid: missing agent (will raise ValidationError)
        invalid_event = {
            "event_type": "tool_call",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }

        # Batch with the invalid event — should raise and leave DB empty
        with pytest.raises(ValidationError):
            db.insert_events([valid_event, invalid_event])

        # DB must be completely unchanged (the valid_event was NOT inserted)
        stats = db.get_stats()
        assert stats["total_events"] == 0, (
            f"Rollback failed: DB has {stats['total_events']} events"
        )

        db.close()


def test_read_only_audit_db_never_writes():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "audit.db")
        writer = AuditDB(db_path)
        writer.close()
        os.chmod(db_path, 0o644)

        reader = AuditDB(db_path, read_only=True)
        try:
            assert reader.verify_chain()["valid"] is True
            with pytest.raises(sqlite3.OperationalError):
                reader.insert_event(
                    {
                        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                        "event_type": "model_request",
                        "action": {},
                        "outcome": {"status": "success"},
                        "context": {},
                    }
                )
        finally:
            reader.close()
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o644

        # A read-only open never creates the file it was pointed at.
        missing = os.path.join(tmpdir, "missing.db")
        with pytest.raises(sqlite3.Error):
            AuditDB(missing, read_only=True)
        assert not os.path.exists(missing)
