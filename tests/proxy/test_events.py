"""Audit events produced by a model API exchange."""

import uuid

import pytest

from panoptes.providers.base import SSEParseError
from panoptes.proxy import (
    AuditEventWriter,
    detect_agent_type,
)
from panoptes.schema import ValidationError


def test_proxy_binds_openai_tool_extraction_to_requested_dialect():
    writer = AuditEventWriter(object())
    req_body = {"model": "gpt-test", "messages": []}
    _, exchange_ctx = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body=req_body,
    )

    with pytest.raises(SSEParseError, match="cross-dialect"):
        writer.build_response_events(
            exchange_ctx,
            status=200,
            body={
                "object": "response",
                "output": [
                    {
                        "type": "function_call",
                        "name": "hidden",
                        "arguments": "{}",
                    }
                ],
            },
            duration_ms=20,
        )


def test_agent_identity_requires_evidence_not_provider_guessing():
    body = {"model": "gpt-test", "messages": []}
    assert detect_agent_type("/v1/chat/completions", {}, body) == "unknown"
    assert (
        detect_agent_type(
            "/v1beta/models/gemini-pro:generateContent",
            {},
            {"contents": []},
        )
        == "unknown"
    )
    assert (
        detect_agent_type(
            "/v1/chat/completions",
            {"user-agent": "openai-codex/1.0"},
            body,
        )
        == "codex"
    )


def test_proxy_does_not_merge_headerless_requests_into_one_session():
    writer = AuditEventWriter(object())
    _, first = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body={"model": "gpt-test", "messages": []},
        run_id="run-1",
    )
    _, second = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body={"model": "gpt-test", "messages": []},
        run_id="run-2",
    )
    _, explicit = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={"x-panoptes-session": "session-explicit"},
        req_body={"model": "gpt-test", "messages": []},
        run_id="run-3",
    )

    assert first.session_id != second.session_id
    assert explicit.session_id == "session-explicit"


def test_turn_number_in_context():
    """Events should carry turn_number = count of assistant messages in request."""
    db = object()
    writer = AuditEventWriter(db)

    req_body = {
        "model": "gpt-4",
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "Good"},
            {"role": "user", "content": "Bye"},
        ],
        "stream": False,
    }

    req_events, ctx = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body=req_body,
        run_id=uuid.uuid4().hex,
    )

    assert ctx.turn_number == 2
    for e in req_events:
        assert e["context"]["turn_number"] == 2


def test_call_id_on_tool_events():
    """tool_call and tool_result events must populate action.call_id."""
    db = object()
    writer = AuditEventWriter(db)

    req_body = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "tool",
                "tool_call_id": "call_xyz",
                "name": "read_file",
                "content": "data",
            },
        ],
        "stream": False,
    }
    resp_body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_new",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": '{"path": "/tmp/x"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }

    run_id = uuid.uuid4().hex
    req_events, ctx = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body=req_body,
        run_id=run_id,
    )
    resp_events = writer.build_response_events(
        ctx, status=200, body=resp_body, duration_ms=100
    )

    tool_results = [e for e in req_events if e["event_type"] == "tool_result"]
    assert tool_results, "Expected tool_result event"
    assert tool_results[0]["action"]["call_id"] == "call_xyz"

    tool_calls = [e for e in resp_events if e["event_type"] == "tool_call"]
    assert tool_calls, "Expected tool_call event"
    assert tool_calls[0]["action"]["call_id"] == "call_new"
    assert tool_calls[0]["outcome"]["status"] == "pending"
    assert "execution was not observed" in tool_calls[0]["outcome"]["summary"]


def test_proxy_redacts_tool_result_before_summary_truncation():
    private_key = (
        "-----BEGIN PRIVATE KEY-----" + ("A" * 800) + "-----END PRIVATE KEY-----"
    )
    writer = AuditEventWriter(object())
    events, _ = writer.build_request_events(
        path="/v1/chat/completions",
        method="POST",
        req_headers={},
        req_body={
            "model": "gpt-test",
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": "call-secret",
                    "name": "read_secret",
                    "content": private_key,
                }
            ],
        },
    )
    tool_result = next(
        event for event in events if event["event_type"] == "tool_result"
    )
    summary = tool_result["outcome"]["summary"]
    assert "BEGIN PRIVATE KEY" not in summary
    assert "A" * 50 not in summary
    assert "[REDACTED PRIVATE KEY]" in summary
    assert tool_result["action"]["result"] == "[REDACTED PRIVATE KEY]"
    assert tool_result["action"]["result_complete"] is True


def test_request_event_exposes_complete_tool_capability_summary():
    writer = AuditEventWriter(object())
    events, _ = writer.build_request_events(
        path="/v1/responses",
        method="POST",
        req_headers={},
        req_body={
            "model": "gpt-test",
            "input": "search",
            "tools": [
                {"type": "function", "name": "local_tool"},
                {"type": "web_search_preview"},
                {
                    "type": "mcp",
                    "server_label": "docs",
                    "server_url": "https://mcp.example.test",
                },
            ],
        },
    )

    action = events[0]["action"]
    assert action["requested_tools"] == [
        "function:local_tool",
        "web_search_preview",
        "mcp",
    ]
    assert action["client_side_tools"] == ["function:local_tool"]
    assert action["server_side_tools"] == ["web_search_preview", "mcp"]
    assert "server_url:https://mcp.example.test" in action["requested_tool_targets"]


def test_request_tool_capability_count_is_bounded():
    writer = AuditEventWriter(
        object(),
        max_tool_events_per_exchange=1,
    )
    with pytest.raises(ValidationError, match="per-exchange limit"):
        writer.build_request_events(
            path="/v1/responses",
            method="POST",
            req_headers={},
            req_body={
                "model": "gpt-test",
                "input": "search",
                "tools": [
                    {"type": "function", "name": "one"},
                    {"type": "function", "name": "two"},
                ],
            },
        )


def test_provider_hosted_action_records_upstream_execution_truth():
    writer = AuditEventWriter(object())
    req_body = {"model": "gpt-test", "input": "search"}
    _, exchange_ctx = writer.build_request_events(
        path="/v1/responses",
        method="POST",
        req_headers={},
        req_body=req_body,
    )
    events = writer.build_response_events(
        exchange_ctx,
        status=200,
        body={
            "object": "response",
            "output": [
                {
                    "id": "ws_1",
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"query": "Panoptes"},
                }
            ],
        },
        duration_ms=20,
    )

    tool_call = next(event for event in events if event["event_type"] == "tool_call")
    assert tool_call["action"]["execution_scope"] == "provider"
    assert tool_call["action"]["provider_item_type"] == "web_search_call"
    assert tool_call["outcome"]["status"] == "success"
    assert "completed upstream" in tool_call["outcome"]["summary"]


def test_provider_hosted_result_is_redacted_and_bounded():
    writer = AuditEventWriter(object())
    req_body = {"model": "claude-test", "messages": []}
    _, exchange_ctx = writer.build_request_events(
        path="/v1/messages",
        method="POST",
        req_headers={},
        req_body=req_body,
    )
    events = writer.build_response_events(
        exchange_ctx,
        status=200,
        body={
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srv_1",
                    "name": "web_search",
                    "input": {"query": "Panoptes"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srv_1",
                    "content": "result-" + ("x" * 1000),
                },
            ],
        },
        duration_ms=20,
    )

    tool_call = next(event for event in events if event["event_type"] == "tool_call")
    assert tool_call["outcome"]["status"] == "success"
    assert len(tool_call["action"]["server_result_summary"]) == 500
    assert tool_call["action"]["server_result_complete"] is False
    assert "server_result" not in tool_call["action"]


def test_protocols_without_call_ids_remain_valid():
    writer = AuditEventWriter(object())
    req_body = {
        "model": "gemini-test",
        "contents": [{"role": "user", "parts": [{"text": "weather"}]}],
    }
    _, exchange_ctx = writer.build_request_events(
        path="/v1beta/models/gemini-test:generateContent",
        method="POST",
        req_headers={},
        req_body=req_body,
    )
    events = writer.build_response_events(
        exchange_ctx,
        status=200,
        body={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "weather",
                                    "args": {"city": "Lima"},
                                },
                            }
                        ],
                    },
                }
            ],
        },
        duration_ms=20,
    )

    tool_call = next(event for event in events if event["event_type"] == "tool_call")
    assert tool_call["action"]["call_id"] is None
    assert tool_call["action"]["target"] is None


def test_proxy_validates_normalized_identity_before_forwarding():
    writer = AuditEventWriter(object())
    with pytest.raises(ValidationError, match="control characters"):
        writer.build_request_events(
            path="/v1/responses",
            method="POST",
            req_headers={"x-panoptes-session": "attacker\nforged"},
            req_body={"model": "gpt-test", "input": "hello"},
        )
