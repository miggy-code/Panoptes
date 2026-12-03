"""Write, replay, transaction, and filesystem contracts."""

import json
import os
import sqlite3
import stat
import threading
from contextlib import closing

import pytest

from panoptes import AuditDB, ValidationError, normalize_event
from panoptes.capture import HERMES_CAPABILITIES
from panoptes.db import EventConflictError


def observation(kind="model_request", **fields):
    return {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": kind,
        "action": {},
        "outcome": {"status": "success"},
        "context": {},
        **fields,
    }


@pytest.fixture
def db(tmp_path):
    with closing(AuditDB(str(tmp_path / "audit.db"))) as store:
        yield store


def test_insert_normalizes_and_redacts_stored_events(db):
    secret = "fake-password"
    event = observation(
        "tool_call",
        action={
            "tool_name": "read_file",
            "parameters": {"path": "/prod/config", "password": secret},
        },
    )
    event_id = db.insert_event(event)
    [stored] = db.query()
    assert stored["event_id"] == event_id and stored["timestamp"]
    assert "prod" in stored["action"]["data_accessed"]
    assert stored["action"]["parameters"]["password"] == "[REDACTED]"
    assert secret not in json.dumps(stored)


def test_in_memory_database_persists_across_operation_connections():
    with closing(AuditDB(":memory:")) as db:
        event_id = db.insert_event(observation())
        assert [event["event_id"] for event in db.query()] == [event_id]
        assert db.get_chain_checkpoint()["event_count"] == 1
        assert db.verify_chain()["valid"]


@pytest.mark.parametrize("kind", ["tool_call", "tool_result"])
def test_call_id_never_deduplicates_deliveries(db, kind):
    event = observation(kind, action={"tool_name": "bash", "call_id": "provider-call"})
    changed = dict(event, outcome={"status": "success", "summary": "new observation"})
    first = db.insert_event(event)
    repeated, modified = db.insert_events([event, changed])
    assert len({first, repeated, modified}) == 3
    assert [e["event_id"] for e in db.iter_events()] == [first, repeated, modified]
    verification = db.verify_chain()
    assert verification["valid"] and verification["checked_events"] == 3


def test_short_lived_threads_release_connections(db):
    for _ in range(3):
        thread = threading.Thread(target=db.get_stats)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(db._all_conns) == 0


def test_event_id_conflict_preserves_original_payload_and_chain(db):
    event = observation(event_id="original", timestamp="2026-07-10T10:00:00Z")
    db.insert_event(event)
    before = db.get_chain_checkpoint()
    assert db.insert_event(event) == event["event_id"]
    conflicting = dict(event, outcome={"status": "error"})
    with pytest.raises(EventConflictError, match="different canonical payload"):
        db.insert_event(conflicting)
    [stored] = db.query()
    assert stored["outcome"]["status"] == "success"
    assert db.get_chain_checkpoint() == before


def test_redaction_cannot_collapse_distinct_secret_bearing_event_replays(db):
    action = {"tool_name": "login", "parameters": {"password": "first"}}
    base = observation(
        "tool_call", event_id="secret", timestamp="2026-07-10T10:00:00Z", action=action
    )
    db.insert_event(base)
    before = db.get_chain_checkpoint()
    with pytest.raises(EventConflictError, match="cannot be proven identical"):
        db.insert_event(base)
    changed = dict(base, action=dict(action, parameters={"password": "different"}))
    with pytest.raises(EventConflictError, match="cannot be proven identical"):
        db.insert_event(changed)

    [stored] = db.query()
    assert stored["action"]["parameters"]["password"] == "[REDACTED]"
    assert db.insert_event(stored) == base["event_id"]
    assert db.get_chain_checkpoint() == before


def test_explicit_event_id_requires_stable_timestamp(db):
    with pytest.raises(
        ValidationError, match="timestamp is required when event_id is provided"
    ):
        db.insert_event(observation(event_id="stable-id"))
    assert db.query() == []


def test_query_round_trip_is_idempotent_with_derived_metadata(db):
    event_id = db.insert_event(
        observation(
            "tool_call",
            action={"tool_name": "read_file", "target": "/prod/config"},
        )
    )
    before = db.get_chain_checkpoint()
    [stored] = db.query()
    assert stored["action"]["derived_data_accessed"] == ["prod"]
    assert db.insert_event(stored) == event_id
    assert db.get_chain_checkpoint() == before


def test_query_round_trip_is_idempotent_with_safe_capture_metadata(db):
    capture = HERMES_CAPABILITIES.as_context(authorization_check="pre_execution")
    event = normalize_event(
        observation(
            "decision_point",
            action={"tool_name": "read_file"},
            context={"capture": capture},
        )
    )
    event_id = db.insert_event(event)
    before = db.get_chain_checkpoint()
    [stored] = db.query()
    assert db.insert_event(stored) == event_id
    assert db.get_chain_checkpoint() == before


def test_shared_target_without_call_id_is_not_deduplicated(db):
    action = {"tool_name": "write_file", "target": "/tmp/shared.txt"}
    first = observation(
        "tool_call", action=dict(action, parameters={"content": "first"})
    )
    second = observation(
        "tool_call", action=dict(action, parameters={"content": "second"})
    )
    ids = db.insert_events([first, second])
    assert len(set(ids)) == 2
    assert [e["event_id"] for e in db.iter_events()] == ids


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and symlinks")
def test_database_permissions_and_symlink_rejection(tmp_path):
    path = tmp_path / "private" / "audit.db"
    with closing(AuditDB(str(path))) as store:
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) & 0o177 == 0
        conn = store._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE chain_meta SET value = value WHERE key = 'not-present'"
            )
            for sidecar in (path.with_suffix(".db-wal"), path.with_suffix(".db-shm")):
                if sidecar.exists():
                    assert stat.S_IMODE(sidecar.stat().st_mode) & 0o177 == 0
            conn.rollback()
        finally:
            store._put_conn(conn)
    link = tmp_path / "linked.db"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="(?i)symlink"):
        AuditDB(str(link))


@pytest.mark.parametrize("agent", [None, {"type": "hermes", "session_id": None}])
def test_invalid_event_aborts_entire_batch(db, agent):
    invalid = observation(agent=agent)
    with pytest.raises((ValidationError, sqlite3.IntegrityError)):
        db.insert_events([observation(), invalid])
    assert db.query() == []
    assert db.get_chain_checkpoint()["event_count"] == 0
