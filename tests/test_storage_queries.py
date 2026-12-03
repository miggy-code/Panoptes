"""Stored evidence paths, session queries, and aggregation."""

import os
import tempfile
import uuid

import pytest

from panoptes import AuditDB
from panoptes.schema import SCHEMA_VERSION


@pytest.fixture
def db(tmp_path):
    database = AuditDB(str(tmp_path / "audit.db"))
    yield database
    database.close()


def observation(event_type, *, agent="hermes", run="r1", turn=1, call_id=None):
    action = {"tool_name": "read_file"} if event_type.startswith("tool_") else {}
    if call_id is not None:
        action["call_id"] = call_id
    return {
        "agent": {"type": agent, "session_id": "session", "run_id": run},
        "event_type": event_type,
        "action": action,
        "outcome": {"status": "success"},
        "context": {"turn_number": turn},
    }


def test_database_stats(db):
    stats = db.get_stats()
    assert stats["schema_version"] == SCHEMA_VERSION
    assert stats["total_events"] == 0

    db.insert_events(
        [
            observation("tool_call"),
            observation("model_response", agent="codex"),
            observation("tool_call", agent="claude_code"),
        ]
    )
    stats = db.get_stats()
    assert stats["total_events"] == 3
    assert stats["events_by_agent"] == {"hermes": 1, "codex": 1, "claude_code": 1}
    assert stats["events_by_type"] == {"tool_call": 2, "model_response": 1}


def test_query_filters_and_pagination(db):
    for i, (kind, tag) in enumerate(
        [
            ("tool_call", "customer_db"),
            ("tool_call", "config"),
            ("model_response", "config"),
        ]
    ):
        event = observation(kind, agent="codex" if i == 1 else "hermes")
        event["event_id"] = f"e{i}"
        event["timestamp"] = f"2026-07-05T10:0{i}:00.000Z"
        event["action"]["data_accessed"] = [tag]
        db.insert_event(event)

    def ids(**filters):
        return [e["event_id"] for e in db.query(**filters)]

    assert ids(agent_type="hermes") == ["e2", "e0"]
    assert ids(event_type="tool_call") == ["e1", "e0"]
    assert ids(agent_type="hermes", event_type="tool_call") == ["e0"]
    assert ids(data_accessed="config") == ["e2", "e1"]
    middle = "2026-07-05T10:01:00.000Z"
    assert ids(since=middle) == ["e2", "e1"]
    assert ids(until=middle) == ["e1", "e0"]
    assert ids(since=middle, until=middle) == ["e1"]
    assert ids(limit=1, offset=1) == ["e1"]


def test_evidence_chain_by_turn(db):
    previous = db.insert_event(observation("model_request", turn=1))
    anchor = db.insert_event(observation("tool_call", turn=2))
    following = db.insert_event(observation("model_response", turn=3))
    db.insert_event(observation("model_request", turn=4))

    assert [e["event_id"] for e in db.get_evidence_chain(anchor)] == [
        previous,
        anchor,
        following,
    ]
    assert db.get_evidence_chain("missing") == []


def test_evidence_chain_by_call_and_run(db):
    request = db.insert_event(observation("model_request"))
    anchor = db.insert_event(observation("tool_call", call_id="call-1"))
    result = db.insert_event(observation("tool_result", run="r2", call_id="call-1"))
    response = db.insert_event(observation("model_response"))
    db.insert_event(observation("tool_call", run="r2", call_id="other"))

    assert [e["event_id"] for e in db.get_evidence_chain(anchor)] == [
        request,
        anchor,
        result,
        response,
    ]


def test_evidence_chain_temporal_fallback_parses_iso8601():
    """The no-turn fallback compares timestamp instants, not text formats."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "evidence-time.db"))
        timestamps = {
            "before": "2026-07-10T09:59:30.000Z",
            "anchor": "2026-07-10T10:00:00.000Z",
            "after": "2026-07-10T10:00:45.000Z",
            "outside": "2026-07-10T10:01:30.000Z",
        }
        for event_id, timestamp in timestamps.items():
            db.insert_event(
                {
                    "event_id": event_id,
                    "timestamp": timestamp,
                    "agent": {
                        "type": "hermes",
                        "session_id": "time-window",
                        "run_id": event_id,
                    },
                    "event_type": "model_request",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {},
                }
            )

        chain = db.get_evidence_chain("anchor")
        assert [event["event_id"] for event in chain] == [
            "before",
            "anchor",
            "after",
        ]
        db.close()


@pytest.mark.parametrize("event_type", ["tool_call", "tool_result"])
def test_repeated_deliveries_are_preserved(db, event_type):
    event = observation(event_type, call_id="same-call")
    first = db.insert_event(event)
    second = db.insert_event(event)

    assert first != second
    assert {e["event_id"] for e in db.query()} == {first, second}
    assert db.get_chain_checkpoint()["event_count"] == 2
    assert db.verify_chain()["valid"]


def test_call_id_correlation_across_sessions():
    """The same call_id can correlate events without imposing uniqueness."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_dedup_sessions.db")
        db = AuditDB(db_path)

        call_id = "shared-call-id"

        for sid in ("sess-A", "sess-B"):
            db.insert_event(
                {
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
            )

        results = db.query(event_type="tool_result")
        assert len(results) == 2, (
            f"Same call_id in different sessions should produce 2 rows, got {len(results)}"
        )

        db.close()


def test_session_access():
    """get_session and list_sessions work correctly."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_sessions.db")
        db = AuditDB(db_path)

        # Two sessions, different agents
        sid1 = uuid.uuid4().hex
        sid2 = uuid.uuid4().hex

        for i in range(3):
            db.insert_event(
                {
                    "agent": {"type": "hermes", "session_id": sid1, "run_id": "r1"},
                    "event_type": "tool_call",
                    "action": {
                        "tool_name": "read_file",
                        "parameters": {},
                        "data_accessed": [],
                    },
                    "outcome": {"status": "success"},
                    "context": {"turn_number": i},
                }
            )

        for i in range(5):
            db.insert_event(
                {
                    "agent": {
                        "type": "claude_code",
                        "session_id": sid2,
                        "run_id": "r2",
                    },
                    "event_type": "model_request" if i % 2 == 0 else "model_response",
                    "action": {
                        "tool_name": None,
                        "parameters": {},
                        "data_accessed": [],
                    },
                    "outcome": {"status": "success"},
                    "context": {"turn_number": i},
                }
            )

        # get_session
        s1_events = db.get_session(sid1)
        assert len(s1_events) == 3

        s2_events = db.get_session(sid2)
        assert len(s2_events) == 5

        # list_sessions (all)
        sessions = db.list_sessions()
        assert len(sessions) == 2
        session_ids = {s["session_id"] for s in sessions}
        assert sid1 in session_ids
        assert sid2 in session_ids

        # list_sessions filtered by agent_type
        sessions_hermes = db.list_sessions(agent_type="hermes")
        assert len(sessions_hermes) == 1
        assert sessions_hermes[0]["session_id"] == sid1
        assert sessions_hermes[0]["event_count"] == 3

        sessions_codex = db.list_sessions(agent_type="codex")
        assert len(sessions_codex) == 0

        db.close()


def test_aggregate_basic():
    """aggregate() groups by dimension and computes whitelisted metrics."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_agg.db")
        db = AuditDB(db_path)

        # hermes: 3 tool_calls (1 error), 100/50 tokens each
        # claude_code: 2 tool_calls (1 blocked), 200/20 tokens each
        sid_h, sid_c = "sess-h", "sess-c"
        for i in range(3):
            db.insert_event(
                {
                    "agent": {"type": "hermes", "session_id": sid_h, "run_id": f"h{i}"},
                    "event_type": "tool_call",
                    "action": {"tool_name": f"tool_{i}", "parameters": {}},
                    "outcome": {"status": "error" if i == 0 else "success"},
                    "context": {},
                    "cost": {"tokens_in": 100, "tokens_out": 50, "estimated_usd": 0.01},
                }
            )
        for i in range(2):
            db.insert_event(
                {
                    "agent": {
                        "type": "claude_code",
                        "session_id": sid_c,
                        "run_id": f"c{i}",
                    },
                    "event_type": "tool_call",
                    "action": {"tool_name": "terminal", "parameters": {}},
                    "outcome": {"status": "blocked" if i == 0 else "success"},
                    "context": {},
                    "cost": {"tokens_in": 200, "tokens_out": 20, "estimated_usd": 0.02},
                }
            )

        rows = db.aggregate(
            group_by=["agent_type"],
            metrics=[
                "count",
                "tokens_in",
                "tokens_out",
                "error_count",
                "blocked_count",
                "distinct_tools",
            ],
        )
        by_agent = {r["agent_type"]: r for r in rows}
        assert set(by_agent) == {"hermes", "claude_code"}, f"Got: {by_agent}"

        h = by_agent["hermes"]
        assert h["count"] == 3 and h["tokens_in"] == 300 and h["tokens_out"] == 150
        assert h["error_count"] == 1 and h["blocked_count"] == 0
        assert h["distinct_tools"] == 3

        c = by_agent["claude_code"]
        assert c["count"] == 2 and c["tokens_in"] == 400
        assert c["error_count"] == 0 and c["blocked_count"] == 1
        assert c["distinct_tools"] == 1

        # Default ordering: first metric ("count") descending
        assert rows[0]["agent_type"] == "hermes", f"Expected hermes first: {rows}"

        # Empty group_by → whole-table totals, one row
        totals = db.aggregate(group_by=[], metrics=["count", "distinct_sessions"])
        assert len(totals) == 1
        assert totals[0]["count"] == 5 and totals[0]["distinct_sessions"] == 2

        db.close()


def test_aggregate_buckets_and_filters():
    """aggregate() supports day/hour buckets and the query() filter set."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_agg_time.db")
        db = AuditDB(db_path)

        timestamps = [
            "2026-07-01T09:00:00.000Z",
            "2026-07-01T15:00:00.000Z",
            "2026-07-02T10:00:00.000Z",
        ]
        for i, ts in enumerate(timestamps):
            db.insert_event(
                {
                    "timestamp": ts,
                    "agent": {"type": "hermes", "session_id": "s1", "run_id": f"r{i}"},
                    "event_type": "tool_call",
                    "action": {"tool_name": "terminal", "parameters": {}},
                    "outcome": {"status": "success"},
                    "context": {},
                }
            )

        # Day buckets, ascending
        days = db.aggregate(group_by=["day"], order_by="day", descending=False)
        assert [(d["day"], d["count"]) for d in days] == [
            ("2026-07-01", 2),
            ("2026-07-02", 1),
        ], f"Got: {days}"

        # Hour bucket + since filter + first/last seen
        hours = db.aggregate(
            group_by=["hour"],
            metrics=["count", "first_seen", "last_seen"],
            since="2026-07-01T12:00:00.000Z",
            order_by="hour",
            descending=False,
        )
        assert [h["hour"] for h in hours] == ["2026-07-01T15", "2026-07-02T10"]
        assert hours[0]["first_seen"] == "2026-07-01T15:00:00.000Z"

        # Equality filter parity with query()
        filtered = db.aggregate(group_by=["tool_name"], agent_type="codex")
        assert filtered == [], f"Expected no codex rows, got: {filtered}"

        db.close()


def test_aggregate_validation():
    """aggregate() rejects unknown dimensions, metrics, and order_by keys."""

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_agg_val.db")
        db = AuditDB(db_path)

        for bad_call in (
            lambda: db.aggregate(group_by=["evil; DROP TABLE events"]),
            lambda: db.aggregate(group_by=["agent_type"], metrics=["1); DELETE"]),
            lambda: db.aggregate(group_by=["agent_type"], order_by="timestamp"),
            lambda: db.aggregate(group_by=[], limit=-1),
            lambda: db.query(limit=-1),
            lambda: db.query(limit=10_001),
            lambda: db.query(offset=-1),
            lambda: db.list_sessions(limit=0),
        ):
            with pytest.raises(ValueError):
                bad_call()

        db.close()


def test_usage_breakdown_storage_and_aggregation(tmp_path):
    db = AuditDB(str(tmp_path / "usage.db"))
    for i, cost in enumerate(({"reasoning_tokens": 0}, {"reasoning_tokens": 12}, {})):
        db.insert_event(
            {
                "agent": {"type": "hermes", "session_id": "usage", "run_id": str(i)},
                "event_type": "model_response",
                "action": {},
                "outcome": {"status": "success"},
                "context": {},
                "cost": cost,
            }
        )
    rows = db.aggregate(
        group_by=[],
        metrics=[
            "reasoning_tokens",
            "reasoning_tokens_reported",
            "cached_input_tokens",
            "cached_input_tokens_reported",
        ],
    )
    assert rows == [
        {
            "reasoning_tokens": 12,
            "reasoning_tokens_reported": 2,
            "cached_input_tokens": None,
            "cached_input_tokens_reported": 0,
        }
    ]
