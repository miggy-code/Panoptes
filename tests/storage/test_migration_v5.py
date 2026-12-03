"""v4 -> v5 migration, over databases real v4 writers produced.

``agentgate_v4.db`` is the audit log ``agentgate demo`` wrote with the released
Panoptes 0.1.1 (schema 4); ``panoptes_v4.db`` was written by this repository at
commit 7fc2704 (see tests/fixtures/make_panoptes_v4.py). Neither is touched by
the tests: each is copied first.
"""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from panoptes import AuditDB
from panoptes.schema import SCHEMA_VERSION

FIXTURES = Path(__file__).parents[1] / "fixtures"
V4_FIXTURES = {
    "agentgate_v4.db": 91,
    "panoptes_v4.db": 9,
}


def copy_fixture(name, tmp_path):
    target = tmp_path / name
    shutil.copy(FIXTURES / name, target)
    return target


def legacy_rows(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(
            "SELECT event_id, agent, user_info, action, context, event_hash "
            "FROM events ORDER BY rowid"
        ).fetchall()


@pytest.mark.parametrize("name, total", V4_FIXTURES.items())
def test_v4_migration_preserves_history_and_appendability(tmp_path, name, total):
    path = copy_fixture(name, tmp_path)
    expected = legacy_rows(path)
    with closing(AuditDB.open_readonly(str(path))) as reader:
        checkpoint = reader.get_chain_checkpoint()

    with closing(AuditDB(str(path))) as db:
        assert db.get_stats()["schema_version"] == SCHEMA_VERSION == 5
        assert legacy_rows(path) == expected
        existing = db.query(limit=1000)
        assert len(existing) == total
        assert all(
            (e["correlation_id"], e["attributes"], e["agent"].get("parent_run_id"))
            == (None, {}, None)
            for e in existing
        )
        assert db.verify_checkpoint(checkpoint)["exact"]
        db.insert_events(existing)
        assert db.get_chain_checkpoint() == checkpoint

        event = {
            "event_id": "after-migration",
            "timestamp": "2026-11-02T12:00:00.000Z",
            "event_type": "agentgate.allow",
            "agent": {"type": "agentgate", "session_id": "s", "parent_run_id": "p"},
            "correlation_id": "corr-new",
            "attributes": {"reason": "ok"},
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
        db.insert_event(event)
        verification = db.verify_chain()
        assert verification["valid"] and verification["checked_events"] == total + 1
        prefix = db.verify_checkpoint(checkpoint)
        assert prefix["valid"] and prefix["appended_events"] == 1
        assert [e["event_id"] for e in db.query(correlation_id="corr-new")] == [
            event["event_id"]
        ]


@pytest.mark.parametrize("name", V4_FIXTURES)
def test_tampering_with_a_migrated_v4_row_is_still_detected(tmp_path, name):
    path = copy_fixture(name, tmp_path)
    AuditDB(str(path)).close()
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE events SET outcome = json_set(outcome, '$.summary', 'rewritten') "
        "WHERE rowid = 3"
    )
    conn.commit()
    conn.close()
    db = AuditDB(str(path))
    try:
        result = db.verify_chain()
        assert not result["valid"] and result["broken_event_id"]
    finally:
        db.close()


def test_stripping_a_v5_field_from_a_row_breaks_the_chain(tmp_path):
    db = AuditDB(str(tmp_path / "v5.db"))
    db.insert_event(
        {
            "event_id": "e1",
            "timestamp": "2026-11-02T10:00:00.000Z",
            "event_type": "agent_step",
            "agent": {"type": "t", "session_id": "s"},
            "action": {"tool_names": []},
            "outcome": {"status": "success"},
            "context": {},
            "correlation_id": "corr",
            "attributes": {"a": 1},
        }
    )
    assert db.verify_chain()["valid"]
    db.close()
    for statement in (
        "UPDATE events SET correlation_id = NULL",
        "UPDATE events SET correlation_id = 'forged'",
        "UPDATE events SET attributes = NULL",
        "UPDATE events SET attributes = '{\"a\": 2}'",
        "UPDATE events SET parent_run_id = 'forged'",
    ):
        copy = tmp_path / "copy.db"
        shutil.copy(tmp_path / "v5.db", copy)
        conn = sqlite3.connect(copy)
        conn.execute(statement)
        conn.commit()
        conn.close()
        check = AuditDB(str(copy))
        try:
            assert not check.verify_chain()["valid"], statement
        finally:
            check.close()


def test_adding_a_v5_field_to_a_v4_row_breaks_the_chain(tmp_path):
    path = copy_fixture("panoptes_v4.db", tmp_path)
    AuditDB(str(path)).close()
    conn = sqlite3.connect(path)
    conn.execute("UPDATE events SET correlation_id = 'injected' WHERE rowid = 2")
    conn.commit()
    conn.close()
    db = AuditDB(str(path))
    try:
        assert not db.verify_chain()["valid"]
    finally:
        db.close()
