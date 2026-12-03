"""Stored evidence paths, session queries, and aggregation."""

import os
import tempfile

import pytest

from panoptes import AuditDB
from panoptes.schema import SCHEMA_VERSION


@pytest.fixture
def db(tmp_path):
    database = AuditDB(str(tmp_path / "audit.db"))
    yield database
    database.close()


def observation(
    event_type, *, agent="hermes", session="session", run="r1", turn=1, call_id=None
):
    action = {"tool_name": "read_file"} if event_type.startswith("tool_") else {}
    if call_id is not None:
        action["call_id"] = call_id
    return {
        "agent": {"type": agent, "session_id": session, "run_id": run},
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


def test_evidence_chain_temporal_fallback(db):
    timestamps = {
        "before": "2026-07-10T09:59:30.000Z",
        "anchor": "2026-07-10T10:00:00.000Z",
        "after": "2026-07-10T10:00:45.000Z",
        "outside": "2026-07-10T10:01:30.000Z",
    }
    db.insert_events(
        [
            dict(
                observation("model_request"),
                event_id=event_id,
                timestamp=stamp,
                context={},
            )
            for event_id, stamp in timestamps.items()
        ]
    )
    assert [e["event_id"] for e in db.get_evidence_chain("anchor")] == [
        "before",
        "anchor",
        "after",
    ]


def test_call_id_evidence_does_not_cross_sessions(db):
    call_id = "shared-call"
    first = db.insert_event(observation("tool_result", session="a", call_id=call_id))
    second = db.insert_event(observation("tool_result", session="b", call_id=call_id))
    assert first != second
    assert [e["event_id"] for e in db.get_evidence_chain(first)] == [first]


def test_list_sessions_filters_and_counts(db):
    hermes = observation("tool_call", session="hermes-session")
    codex = observation("model_request", agent="codex", session="codex-session")
    db.insert_events([hermes, hermes, codex])
    assert {s["session_id"] for s in db.list_sessions()} == {
        "hermes-session",
        "codex-session",
    }
    [session] = db.list_sessions(agent_type="hermes")
    assert (session["session_id"], session["event_count"]) == ("hermes-session", 2)
    assert db.list_sessions(agent_type="claude_code") == []


def test_aggregate_groups_and_sums_metrics(db):
    def tool(agent, session, name, status, tokens_in, tokens_out):
        return dict(
            observation("tool_call", agent=agent, session=session),
            action={"tool_name": name},
            outcome={"status": status},
            cost={"tokens_in": tokens_in, "tokens_out": tokens_out},
        )

    db.insert_events(
        [
            tool("hermes", "h", "read", "error", 100, 50),
            tool("hermes", "h", "list", "success", 100, 50),
            tool("hermes", "h", "write", "success", 100, 50),
            tool("codex", "c", "read", "blocked", 200, 20),
            tool("codex", "c", "read", "success", 200, 20),
        ]
    )
    metrics = [
        "count",
        "tokens_in",
        "tokens_out",
        "error_count",
        "blocked_count",
        "distinct_tools",
    ]
    assert db.aggregate(group_by=["agent_type"], metrics=metrics) == [
        {
            "agent_type": "hermes",
            **dict(zip(metrics, [3, 300, 150, 1, 0, 3], strict=True)),
        },
        {
            "agent_type": "codex",
            **dict(zip(metrics, [2, 400, 40, 0, 1, 1], strict=True)),
        },
    ]
    assert db.aggregate(group_by=[], metrics=["count", "distinct_sessions"]) == [
        {"count": 5, "distinct_sessions": 2},
    ]


def test_aggregate_groups_by_time_and_filters(db):
    timestamps = [
        "2026-07-01T09:00:00.000Z",
        "2026-07-01T15:00:00.000Z",
        "2026-07-02T10:00:00.000Z",
    ]
    db.insert_events(
        [dict(observation("tool_call"), timestamp=ts) for ts in timestamps]
    )
    assert db.aggregate(group_by=["day"], order_by="day", descending=False) == [
        {"day": "2026-07-01", "count": 2},
        {"day": "2026-07-02", "count": 1},
    ]
    hours = db.aggregate(
        group_by=["hour"],
        metrics=["count", "first_seen", "last_seen"],
        since="2026-07-01T12:00:00.000Z",
        order_by="hour",
        descending=False,
    )
    assert [h["hour"] for h in hours] == ["2026-07-01T15", "2026-07-02T10"]
    assert hours[0]["first_seen"] == timestamps[1]
    assert db.aggregate(group_by=["tool_name"], agent_type="codex") == []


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
