"""A stripped or forged chain never reads as an intact one."""

import json
import os
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path

import pytest

from panoptes import AuditDB
from panoptes.db import (
    ChainIntegrityError,
    EventConflictError,
    _load_chain_for_append,
)

FIXTURES = Path(__file__).parent / "fixtures"


def event(n):
    return {
        "event_id": f"e{n}",
        "timestamp": f"2026-11-02T10:00:{n:02d}.000Z",
        "event_type": "agent_step",
        "agent": {"type": "t", "session_id": "s"},
        "action": {"tool_names": []},
        "outcome": {"status": "success"},
        "context": {},
    }


def chained_db(path, count=5):
    db = AuditDB(str(path))
    db.insert_events([event(n) for n in range(count)])
    db.close()
    return path


def edit(path, *statements):
    conn = sqlite3.connect(path)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()


STRIP = (
    "DELETE FROM chain_meta",
    "UPDATE events SET prev_hash = NULL, event_hash = NULL",
)
FORGE_MARKER = "INSERT INTO chain_meta (key, value) VALUES ('chain_disabled', '1')"


def read_only_verify(path):
    reader = AuditDB.open_readonly(str(path))
    try:
        return reader.verify_chain()
    finally:
        reader.close()


# ── the stripped-and-restarted chain ─────────────────────────────────────────


def test_a_stripped_chain_reopened_with_chain_true_is_not_valid(tmp_path):
    path = chained_db(tmp_path / "audit.db", 5)
    edit(path, *STRIP, FORGE_MARKER)

    db = AuditDB(str(path), chain=True)
    try:
        result = db.verify_chain()
    finally:
        db.close()
    assert result["valid"] is False
    assert result["chain"] == "partial"
    assert result["event_count"] == 0
    assert result["legacy_event_count"] == 5
    assert "5 events" in result["error"]

    # Read-only agrees with read-write on the same file.
    assert read_only_verify(path)["chain"] == "partial"
    assert read_only_verify(path)["valid"] is False


def test_the_same_file_reopened_by_default_reads_as_unchained(tmp_path):
    path = chained_db(tmp_path / "audit.db", 3)
    edit(path, *STRIP, FORGE_MARKER)
    db = AuditDB(str(path))
    try:
        result = db.verify_chain()
    finally:
        db.close()
    assert result["chain"] == "absent" and result["valid"] is False


# ── read-only and read-write agree ───────────────────────────────────────────

TAMPERED = {
    "metadata deleted, hashes nulled": STRIP,
    "metadata deleted only": ("DELETE FROM chain_meta",),
    "chain_meta table dropped": ("DROP TABLE chain_meta",),
}


@pytest.mark.parametrize("name", TAMPERED)
def test_a_chain_stripped_from_a_schema_4_plus_database_is_broken_everywhere(
    tmp_path, name
):
    path = chained_db(tmp_path / "audit.db", 4)
    edit(path, *TAMPERED[name])

    result = read_only_verify(path)
    assert result["valid"] is False
    assert result["chain"] == "broken", result

    with pytest.raises(ChainIntegrityError):
        AuditDB(str(path))  # the writer refuses it too
    reader = AuditDB.open_readonly(str(path))
    try:
        with pytest.raises(ChainIntegrityError):
            reader.get_chain_checkpoint()
    finally:
        reader.close()


def test_an_empty_database_missing_its_chain_metadata_is_broken(tmp_path):
    path = chained_db(tmp_path / "audit.db", 0)
    edit(path, "DELETE FROM chain_meta")
    assert read_only_verify(path)["chain"] == "broken"
    with pytest.raises(ChainIntegrityError):
        AuditDB(str(path))


def test_a_pre_chain_schema_without_metadata_is_absent_not_broken(tmp_path):
    path = tmp_path / "v3.db"
    shutil.copy(FIXTURES / "panoptes_v4.db", path)
    edit(path, "DELETE FROM chain_meta", "UPDATE schema_version SET version = 3")
    result = read_only_verify(path)
    assert result["chain"] == "broken"  # hashed events without metadata
    edit(path, "UPDATE events SET prev_hash = NULL, event_hash = NULL")
    result = read_only_verify(path)
    assert result["chain"] == "absent" and result["valid"] is False


# ── a forged marker ──────────────────────────────────────────────────────────


def test_a_disabled_marker_beside_a_live_chain_is_broken_everywhere(tmp_path):
    path = chained_db(tmp_path / "audit.db", 3)
    edit(path, FORGE_MARKER)

    result = read_only_verify(path)
    assert result["valid"] is False and result["chain"] == "broken"
    assert "both" in result["error"]
    with pytest.raises(ChainIntegrityError):
        AuditDB(str(path))
    reader = AuditDB.open_readonly(str(path))
    try:
        with pytest.raises(ChainIntegrityError, match="both"):
            reader.get_chain_checkpoint()
        assert (
            reader.verify_checkpoint(
                {
                    "format_version": "1",
                    "algorithm": "sha256",
                    "anchor": "a",
                    "head": "a",
                    "event_count": 0,
                    "legacy_event_count": 0,
                }
            )["valid"]
            is False
        )
    finally:
        reader.close()


# ── checkpoints carry a consistent chain key ─────────────────────────────────


def test_checkpoints_always_say_whether_a_chain_is_present(tmp_path):
    chained = AuditDB(str(tmp_path / "a.db"))
    chained.insert_event(event(0))
    checkpoint = chained.get_chain_checkpoint()
    assert checkpoint["chain"] == "present" and checkpoint["initialized"] is True
    # A stored checkpoint (with the extra key) still verifies.
    assert chained.verify_checkpoint(checkpoint)["valid"]
    chained.close()

    plain = AuditDB(str(tmp_path / "b.db"), chain=False)
    checkpoint = plain.get_chain_checkpoint()
    assert checkpoint["chain"] == "absent" and checkpoint["initialized"] is False
    plain.close()


def test_the_v4_fixtures_still_verify_intact_read_only():
    for name in ("agentgate_v4.db", "panoptes_v4.db"):
        reader = AuditDB.open_readonly(str(FIXTURES / name))
        try:
            result = reader.verify_chain()
        finally:
            reader.close()
        assert result["valid"] and result["chain"] == "intact", name


def test_concurrent_batches_across_db_instances_do_not_fork_chain():
    """Independent writers serialize the shared chain head transactionally."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "multi-writer.db")
        first = AuditDB(db_path)
        second = AuditDB(db_path)
        errors = []

        def write_batch(db, start):
            try:
                db.insert_events(
                    [
                        {
                            "event_id": f"concurrent-{i}",
                            "timestamp": f"2026-07-10T10:00:{i:02d}.000Z",
                            "agent": {
                                "type": "hermes",
                                "session_id": "shared-session",
                                "run_id": f"run-{i}",
                            },
                            "event_type": "model_request",
                            "action": {},
                            "outcome": {"status": "success"},
                            "context": {"turn_number": i},
                        }
                        for i in range(start, start + 20)
                    ]
                )
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=write_batch, args=(first, 0)),
            threading.Thread(target=write_batch, args=(second, 20)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors, errors
        checkpoint = first.get_chain_checkpoint()
        assert checkpoint["event_count"] == 40
        verification = second.verify_chain()
        assert verification["valid"], verification
        assert verification["checked_events"] == 40

        first.close()
        second.close()
        reopened = AuditDB(db_path)
        assert reopened.verify_chain()["valid"]
        reopened.close()


def test_hash_chain_detects_canonical_payload_tampering():
    """Changing a persisted event breaks verification at that event."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "tamper.db")
        db = AuditDB(db_path)
        for i in range(3):
            db.insert_event(
                {
                    "event_id": f"chain-{i}",
                    "timestamp": f"2026-07-10T10:00:0{i}.000Z",
                    "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                    "event_type": "model_request",
                    "action": {"sequence": i},
                    "outcome": {"status": "success"},
                    "context": {"turn_number": i},
                }
            )

        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["initialized"]
        assert checkpoint["event_count"] == 3
        assert checkpoint["first_event_id"] == "chain-0"
        assert checkpoint["last_event_id"] == "chain-2"
        assert db.verify_chain()["valid"]

        raw = sqlite3.connect(db_path)
        raw.execute(
            "UPDATE events SET outcome = ? WHERE event_id = 'chain-1'",
            (json.dumps({"status": "blocked", "summary": "forged"}),),
        )
        raw.commit()
        raw.close()

        verification = db.verify_chain()
        assert not verification["valid"]
        assert verification["broken_event_id"] == "chain-1"
        assert "hash mismatch" in verification["error"].lower()
        db.close()


def test_chain_append_validation_is_indexed_not_history_scanning():
    """The ingest hot path validates only the metadata-addressed chain head."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "append-cost.db")
        db = AuditDB(db_path)
        db.insert_event(
            {
                "event_id": "append-cost-1",
                "timestamp": "2026-07-10T10:00:00.000Z",
                "agent": {
                    "type": "hermes",
                    "session_id": "append-cost-session",
                    "run_id": "append-cost-run",
                },
                "event_type": "model_request",
                "action": {},
                "outcome": {"status": "success"},
                "context": {},
            }
        )

        raw = sqlite3.connect(db_path)
        raw.row_factory = sqlite3.Row
        statements = []

        class _RecordingConnection:
            def execute(self, sql, parameters=()):
                statements.append(" ".join(sql.split()).upper())
                return raw.execute(sql, parameters)

        checkpoint = _load_chain_for_append(_RecordingConnection())
        assert checkpoint["event_count"] == 1
        assert not any("COUNT(" in statement for statement in statements)
        assert any("WHERE EVENT_ID = ?" in statement for statement in statements)
        raw.close()

        # Minimal hot-path validation still refuses a changed recorded head.
        tamper = sqlite3.connect(db_path)
        tamper.execute(
            "UPDATE events SET event_hash = ? WHERE event_id = ?",
            ("0" * 64, "append-cost-1"),
        )
        tamper.commit()
        tamper.close()
        with pytest.raises(ChainIntegrityError, match="recorded head"):
            db.insert_event(
                {
                    "agent": {
                        "type": "hermes",
                        "session_id": "append-cost-session",
                        "run_id": "append-cost-run-2",
                    },
                    "event_type": "model_request",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {},
                }
            )
        db.close()


def test_verify_checkpoint_exact_prefix_and_tampering():
    """External checkpoints must identify an exact verified chain prefix."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "external-checkpoint.db")
        db = AuditDB(db_path)

        def insert(index):
            db.insert_event(
                {
                    "event_id": f"checkpoint-{index}",
                    "timestamp": f"2026-07-10T10:00:{index:02d}.000Z",
                    "agent": {
                        "type": "hermes",
                        "session_id": "checkpoint-session",
                        "run_id": f"run-{index}",
                    },
                    "event_type": "model_request",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {"turn_number": index},
                }
            )

        insert(1)
        insert(2)
        external = db.get_chain_checkpoint()

        exact = db.verify_checkpoint(external)
        assert exact["valid"]
        assert exact["exact"]
        assert exact["appended_events"] == 0
        assert exact["checkpoint_event_count"] == 2
        assert exact["current_event_count"] == 2

        insert(3)
        insert(4)
        prefix = db.verify_checkpoint(external)
        assert prefix["valid"]
        assert not prefix["exact"]
        assert prefix["appended_events"] == 2
        assert prefix["current_event_count"] == 4

        forged_head = {**external, "head": "0" * 64}
        mismatch = db.verify_checkpoint(forged_head)
        assert not mismatch["valid"]
        assert mismatch["appended_events"] is None
        assert "not the chain prefix" in mismatch["error"]

        forged_boundary = {
            **external,
            "legacy_event_count": external["legacy_event_count"] + 1,
        }
        boundary = db.verify_checkpoint(forged_boundary)
        assert not boundary["valid"]
        assert "legacy_event_count" in boundary["error"]

        ahead = {
            **external,
            "event_count": 99,
            "last_event_id": "does-not-exist",
        }
        future = db.verify_checkpoint(ahead)
        assert not future["valid"]
        assert "ahead" in future["error"]

        raw = sqlite3.connect(db_path)
        raw.execute(
            "UPDATE events SET outcome = ? WHERE event_id = 'checkpoint-3'",
            (json.dumps({"status": "blocked"}),),
        )
        raw.commit()
        raw.close()
        corrupt = db.verify_checkpoint(external)
        assert not corrupt["valid"]
        assert corrupt["error"].startswith("Current hash chain is invalid:")
        db.close()


def test_batch_conflict_rolls_back_events_and_chain_head():
    """A late conflict rolls back earlier batch rows and chain metadata."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "rollback-chain.db"))
        original = {
            "event_id": "existing",
            "timestamp": "2026-07-10T10:00:00.000Z",
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
        db.insert_event(original)
        before = db.get_chain_checkpoint()

        new_event = {
            "event_id": "would-have-been-inserted",
            "timestamp": "2026-07-10T10:00:01.000Z",
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r2"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {},
        }
        conflicting = {
            **original,
            "outcome": {"status": "error"},
        }
        with pytest.raises(EventConflictError):
            db.insert_events([new_event, conflicting])

        assert [event["event_id"] for event in db.query(limit=20)] == ["existing"]
        assert db.get_chain_checkpoint() == before
        assert db.verify_chain()["valid"]
        db.close()


def test_fresh_schema_has_chain_storage():
    """A fresh DB has hash-chain columns and metadata."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_v3.db")
        db = AuditDB(db_path)
        checkpoint = db.get_chain_checkpoint()
        assert checkpoint["initialized"]
        assert checkpoint["event_count"] == 0
        assert checkpoint["legacy_event_count"] == 0
        assert checkpoint["coverage"] == "complete"
        assert db.verify_chain()["valid"]
        db.close()

        conn = sqlite3.connect(db_path)

        col_names = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
        assert "prev_hash" in col_names, "prev_hash column missing on fresh DB"
        assert "event_hash" in col_names, "event_hash column missing on fresh DB"

        table_names = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert "chain_meta" in table_names
        assert not {"baselines", "trust_events", "alerts"} & table_names

        conn.close()


def test_verify_detects_duplicate_keys_that_keep_the_parsed_hash():
    """Stored JSON must match its written bytes, not just its parsed value.

    SQLite's json_extract keeps the first duplicate key and Python the last,
    so a duplicate-key rewrite would otherwise verify while changing what
    queries and aggregates read.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "audit.db")
        db = AuditDB(db_path)
        db.insert_event(
            {
                "event_id": "evt-dup",
                "timestamp": "2026-07-17T12:00:00.000Z",
                "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                "event_type": "model_request",
                "action": {},
                "outcome": {"status": "blocked"},
                "context": {},
            }
        )
        assert db.verify_chain()["valid"] is True
        conn = db._get_conn()
        try:
            stored = conn.execute(
                "SELECT outcome FROM events WHERE event_id = 'evt-dup'"
            ).fetchone()[0]
            forged = stored.replace(
                '"status": "blocked"', '"status": "success", "status": "blocked"'
            )
            assert forged != stored
            conn.execute(
                "UPDATE events SET outcome = ? WHERE event_id = 'evt-dup'", (forged,)
            )
            conn.commit()
        finally:
            db._put_conn(conn)
        result = db.verify_chain()
        db.close()
        assert result["valid"] is False
        assert result["broken_event_id"] == "evt-dup"
