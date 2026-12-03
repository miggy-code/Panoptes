"""A stripped or forged chain never reads as an intact one."""

import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from panoptes import AuditDB
from panoptes.db import (
    ChainIntegrityError,
    EventConflictError,
    _load_chain_for_append,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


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
    if name == "metadata deleted only":
        with pytest.raises(ChainIntegrityError):
            AuditDB(str(path), chain=True)
        with pytest.raises(ChainIntegrityError):
            AuditDB(str(path), chain=False)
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


@pytest.mark.parametrize("count", [0, 3], ids=["empty", "populated"])
def test_a_disabled_marker_beside_a_live_chain_is_broken_everywhere(tmp_path, count):
    path = chained_db(tmp_path / "audit.db", count)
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


@pytest.mark.parametrize("shared", [True, False], ids=["one-store", "two-stores"])
def test_concurrent_batches_do_not_fork_chain(tmp_path, shared):
    path = str(tmp_path / "concurrent.db")
    with ExitStack() as stack:
        first = stack.enter_context(closing(AuditDB(path)))
        second = first if shared else stack.enter_context(closing(AuditDB(path)))
        barrier = threading.Barrier(2)

        def write(db, start):
            events = [event(i) for i in range(start, start + 10)]
            barrier.wait(timeout=5)
            return db.insert_events(events)

        with ThreadPoolExecutor(max_workers=2) as pool:
            left = pool.submit(write, first, 0)
            right = pool.submit(write, second, 10)
            assert left.result(timeout=10) == [f"e{i}" for i in range(10)]
            assert right.result(timeout=10) == [f"e{i}" for i in range(10, 20)]

    with closing(AuditDB.open_readonly(path)) as reader:
        verification = reader.verify_chain()
        assert verification["valid"] and verification["checked_events"] == 20


def test_hash_chain_detects_canonical_payload_tampering(tmp_path):
    path = chained_db(tmp_path / "tamper.db", 3)
    assert read_only_verify(path)["valid"]
    edit(
        path,
        """UPDATE events SET outcome = '{"status":"blocked"}' WHERE event_id = 'e1'""",
    )
    verification = read_only_verify(path)
    assert not verification["valid"]
    assert verification["broken_event_id"] == "e1"
    assert "hash mismatch" in verification["error"].lower()


def test_chain_append_validation_is_indexed_not_history_scanning(tmp_path):
    """The ingest hot path validates only the metadata-addressed chain head."""
    path = chained_db(tmp_path / "append-cost.db", 1)
    with closing(sqlite3.connect(path)) as raw:
        raw.row_factory = sqlite3.Row
        statements = []
        raw.set_trace_callback(statements.append)
        checkpoint = _load_chain_for_append(raw)
    assert checkpoint["event_count"] == 1
    sql = " ".join(" ".join(stmt.upper().split()) for stmt in statements)
    assert "COUNT(" not in sql
    assert "WHERE EVENT_ID = 'E0'" in sql

    with closing(AuditDB(str(path))) as db:
        edit(path, f"UPDATE events SET event_hash = '{'0' * 64}'")
        with pytest.raises(ChainIntegrityError, match="recorded head"):
            db.insert_event(event(1))


def test_verify_checkpoint_recognizes_exact_prefix_and_later_appends(tmp_path):
    path = chained_db(tmp_path / "checkpoint.db", 2)
    with closing(AuditDB(str(path))) as db:
        external = db.get_chain_checkpoint()
        exact = db.verify_checkpoint(external)
        assert exact["valid"] and exact["exact"]
        assert exact["appended_events"] == 0
        assert exact["checkpoint_event_count"] == exact["current_event_count"] == 2

        db.insert_events([event(2), event(3)])
        prefix = db.verify_checkpoint(external)
        assert prefix["valid"] and not prefix["exact"]
        assert prefix["appended_events"] == 2 and prefix["current_event_count"] == 4

        edit(
            path,
            """UPDATE events SET outcome = '{"status":"blocked"}' WHERE event_id = 'e3'""",
        )
        corrupt = db.verify_checkpoint(external)
        assert not corrupt["valid"]
        assert corrupt["error"].startswith("Current hash chain is invalid:")


@pytest.mark.parametrize(
    ("claims", "reason"),
    [
        ({"head": "0" * 64}, "not the chain prefix"),
        ({"legacy_event_count": 1}, "legacy_event_count"),
        ({"event_count": 99, "last_event_id": "missing"}, "ahead"),
    ],
)
def test_checkpoint_rejects_forged_claims(tmp_path, claims, reason):
    path = chained_db(tmp_path / "checkpoint.db", 2)
    with closing(AuditDB.open_readonly(str(path))) as db:
        proof = db.verify_checkpoint({**db.get_chain_checkpoint(), **claims})
    assert not proof["valid"] and proof["appended_events"] is None
    assert reason in proof["error"]


def test_batch_conflict_rolls_back_events_and_chain_head(tmp_path):
    path = chained_db(tmp_path / "rollback.db", 1)
    with closing(AuditDB(str(path))) as db:
        before = db.get_chain_checkpoint()
        conflicting = dict(event(0), outcome={"status": "error"})
        with pytest.raises(EventConflictError):
            db.insert_events([event(1), conflicting])
        assert [row["event_id"] for row in db.query()] == ["e0"]
        assert db.get_chain_checkpoint() == before
        assert db.verify_chain()["valid"]


def test_verify_detects_duplicate_keys_that_keep_the_parsed_hash(tmp_path):
    # SQLite sees the first status, while a permissive JSON decoder sees the last.
    path = chained_db(tmp_path / "duplicate.db", 1)
    edit(
        path, """UPDATE events SET outcome = '{"status":"error", "status":"success"}'"""
    )
    result = read_only_verify(path)
    assert result["valid"] is False
    assert result["broken_event_id"] == "e0"
