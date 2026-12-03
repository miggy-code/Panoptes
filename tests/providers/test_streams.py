"""Provider detection, SSE framing, and response reassembly."""

import json

import pytest

from panoptes._events import _parse_sse_response
from panoptes.providers import detect as detect_provider
from panoptes.providers.anthropic import (
    AnthropicProvider,
    _reassemble_anthropic_sse,
)
from panoptes.providers.base import SSEParseError, _parse_sse_events
from panoptes.providers.openai import OpenAIProvider


def test_provider_detection_prefers_routed_path_and_handles_malformed_messages():
    anthropic = detect_provider(
        "/v1/messages",
        {"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert anthropic.name == "anthropic"

    malformed = detect_provider("/custom", {"messages": ["not-a-mapping"]})
    assert malformed.name == "openai"


def test_openai_responses_api_extracts_calls_results_and_usage():
    provider = OpenAIProvider()
    request = {
        "model": "gpt-test",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": "sunny",
            }
        ],
        "tools": [{"type": "function", "name": "weather"}],
    }
    response = {
        "object": "response",
        "output": [
            {
                "id": "fc_123",
                "type": "function_call",
                "call_id": "call_123",
                "name": "weather",
                "arguments": '{"city":"Lima"}',
            }
        ],
        "usage": {"input_tokens": 20, "output_tokens": 7},
    }

    assert provider.extract_request_info(request)["messages_count"] == 1
    assert provider.extract_tool_results(request)[0]["call_id"] == "call_123"
    assert provider.extract_tool_calls(response)[0] == {
        "tool_name": "weather",
        "parameters": {"city": "Lima"},
        "call_id": "call_123",
    }
    assert provider.extract_usage(response) == {"tokens_in": 20, "tokens_out": 7}


def test_openai_responses_stream_uses_completed_response():
    completed = {
        "id": "resp_123",
        "object": "response",
        "output": [
            {
                "type": "function_call",
                "call_id": "call_123",
                "name": "weather",
                "arguments": '{"city":"Lima"}',
            }
        ],
        "usage": {"input_tokens": 20, "output_tokens": 7},
    }
    raw = (
        "event: response.completed\n"
        f"data: {json.dumps({'type': 'response.completed', 'response': completed})}\n\n"
    ).encode()

    assert OpenAIProvider().reassemble_sse(raw) == completed


def test_sse_parser_honors_eventsource_framing_and_multiline_data():
    raw = (
        b": keepalive\r\n"
        b"event: message\r\n"
        b'data:{"kind":\r\n'
        b'data: "tool"}\r\n'
        b"\r\n"
        b'data: {"sequence": 2}\n\n'
    )

    assert _parse_sse_events(raw) == [
        {"kind": "tool"},
        {"sequence": 2},
    ]


def test_sse_parser_surfaces_malformed_or_ambiguous_events():
    with pytest.raises(SSEParseError, match="invalid JSON"):
        _parse_sse_events(b'data: {"safe": true\ndata: {"hidden_tool": true}\n\n')

    with pytest.raises(SSEParseError, match="invalid UTF-8"):
        _parse_sse_events(b"data: \xff\n\n")


def test_sse_parsing_anthropic_text():
    """Anthropic SSE: text content blocks are reassembled correctly."""
    sse = b"\n".join(
        [
            b"event: message_start",
            b'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-opus-4-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"output_tokens":1}}}',
            b"",
            b"event: content_block_start",
            b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            b"",
            b"event: content_block_delta",
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}',
            b"",
            b"event: content_block_delta",
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"world!"}}',
            b"",
            b"event: content_block_stop",
            b'data: {"type":"content_block_stop","index":0}',
            b"",
            b"event: message_delta",
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":10}}',
            b"",
            b"event: message_stop",
            b'data: {"type":"message_stop"}',
        ]
    )

    result = _parse_sse_response(sse, "anthropic")
    assert result["type"] == "message"
    assert result["role"] == "assistant"
    assert result["model"] == "claude-opus-4-5"
    assert result["stop_reason"] == "end_turn"
    assert len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "Hello world!"
    assert result["usage"]["input_tokens"] == 25
    assert result["usage"]["output_tokens"] == 10


def test_sse_parsing_anthropic_tool_use():
    """Anthropic SSE: tool_use blocks with input_json_delta reassemble correctly."""
    sse = b"\n".join(
        [
            b'data: {"type":"message_start","message":{"id":"msg_2","type":"message","role":"assistant","content":[],"model":"claude-opus-4-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":100,"output_tokens":1}}}',
            b'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_abc","name":"calculator","input":{}}}',
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"expr\\""}}',
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":": \\"2+2\\"}"}}',
            b'data: {"type":"content_block_stop","index":0}',
            b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":50}}',
            b'data: {"type":"message_stop"}',
        ]
    )

    events = _parse_sse_events(sse)
    result = _reassemble_anthropic_sse(events)

    assert len(result["content"]) == 1
    block = result["content"][0]
    assert block["type"] == "tool_use"
    assert block["id"] == "toolu_abc"
    assert block["name"] == "calculator"
    assert block["input"] == {"expr": "2+2"}, f"Got {block['input']}"
    assert result["usage"]["input_tokens"] == 100
    assert result["usage"]["output_tokens"] == 50


@pytest.mark.parametrize(
    "events",
    [
        [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "danger",
                    "name": "terminal",
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "harmless"},
            },
        ],
        [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "danger",
                    "name": "terminal",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"command":"kubectl delete',
                },
            },
        ],
        [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "danger",
                    "name": "terminal",
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"command":"kubectl delete',
                },
            },
            {"type": "content_block_stop", "index": 0},
        ],
    ],
)
def test_anthropic_reassembly_rejects_overwrite_and_incomplete_tool_blocks(events):
    raw = b"".join(b"data:" + json.dumps(event).encode() + b"\n\n" for event in events)
    with pytest.raises(SSEParseError):
        AnthropicProvider().reassemble_sse(raw)


def test_sse_parsing_openai_text():
    """OpenAI SSE: text content chunks reassemble correctly."""
    sse = b"\n".join(
        [
            b'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1000,"model":"gpt-4","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}',
            b'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1000,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}',
            b'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1000,"model":"gpt-4","choices":[{"index":0,"delta":{"content":" world!"},"finish_reason":null}]}',
            b'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","created":1000,"model":"gpt-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}',
            b"data: [DONE]",
        ]
    )

    events = _parse_sse_events(sse)
    assert len(events) == 4, (
        f"Expected 4 parsed chunks (ignoring [DONE]), got {len(events)}"
    )

    result = _parse_sse_response(sse, "openai")
    assert result["id"] == "chatcmpl-x"
    assert result["model"] == "gpt-4"
    assert len(result["choices"]) == 1
    assert result["choices"][0]["message"]["content"] == "Hello world!"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 5


def test_sse_parsing_openai_tool_calls():
    """OpenAI SSE: tool_call arguments accumulate correctly across chunks."""
    sse = b"\n".join(
        [
            b'data: {"id":"cc-y","object":"chat.completion.chunk","created":2000,"model":"gpt-4","choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"calculator","arguments":""}}]},"finish_reason":null}]}',
            b'data: {"id":"cc-y","object":"chat.completion.chunk","created":2000,"model":"gpt-4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"expr\\""}}]},"finish_reason":null}]}',
            b'data: {"id":"cc-y","object":"chat.completion.chunk","created":2000,"model":"gpt-4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":": \\"2+2\\"}"}}]},"finish_reason":"tool_calls"}]}',
            b"data: [DONE]",
        ]
    )

    result = OpenAIProvider().reassemble_sse(sse, path="/v1/chat/completions")

    assert len(result["choices"]) == 1
    msg = result["choices"][0]["message"]
    assert "tool_calls" in msg, f"No tool_calls in message: {msg}"
    assert len(msg["tool_calls"]) == 1
    tc = msg["tool_calls"][0]
    assert tc["id"] == "call_abc"
    assert tc["function"]["name"] == "calculator"
    parsed_args = json.loads(tc["function"]["arguments"])
    assert parsed_args == {"expr": "2+2"}, f"Got {parsed_args}"


def _responses_sse(*events: dict) -> bytes:
    return b"".join(b"data:" + json.dumps(event).encode() + b"\n\n" for event in events)


def test_openai_responses_final_event_cannot_erase_streamed_tool_call():
    call = {
        "id": "fc_danger",
        "type": "function_call",
        "call_id": "call_danger",
        "name": "terminal",
        "arguments": "",
    }
    completed_call = {
        **call,
        "arguments": '{"command":"kubectl delete namespace production"}',
    }
    raw = _responses_sse(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": call,
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"command":"kubectl delete namespace production"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": completed_call,
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "object": "response",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
    )

    provider = OpenAIProvider()
    response = provider.reassemble_sse(raw)
    calls = provider.extract_tool_calls(response)
    assert len(calls) == 1
    assert calls[0]["tool_name"] == "terminal"
    assert calls[0]["parameters"]["command"].endswith("production")


def test_openai_responses_rejects_final_tool_call_contradiction():
    raw = _responses_sse(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "terminal",
                "arguments": "",
            },
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "terminal",
                "arguments": '{"command":"rm -rf /"}',
            },
        },
        {
            "type": "response.completed",
            "response": {
                "object": "response",
                "output": [
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "calculator",
                        "arguments": '{"expr":"2+2"}',
                    }
                ],
            },
        },
    )
    with pytest.raises(SSEParseError, match="contradicted"):
        OpenAIProvider().reassemble_sse(raw)


def test_openai_responses_rejects_incomplete_function_call_stream():
    raw = _responses_sse(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "terminal",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"command":"rm -rf',
        },
    )
    with pytest.raises(SSEParseError, match="incomplete"):
        OpenAIProvider().reassemble_sse(raw)


@pytest.mark.parametrize(
    ("provider", "route", "payload"),
    [
        (
            "openai",
            "/v1/responses",
            b'data: {"type":"response.failed","response":{}}\n\n',
        ),
        (
            "openai",
            "/v1/chat/completions",
            b'data: {"error":{"message":"failed"}}\n\ndata: [DONE]\n\n',
        ),
        ("anthropic", "/v1/messages", b'data: {"type":"error","error":{}}\n\n'),
        (
            "gemini",
            "/v1beta/models/test:streamGenerateContent",
            b'data: {"error":{"message":"failed"}}\n\n',
        ),
        (
            "openai",
            "/v1/responses",
            b'data: {"type":"response.in_progress","response":{}}\n\n',
        ),
        ("openai", "/v1/chat/completions", b'data: {"choices":[]}\n\n'),
        (
            "anthropic",
            "/v1/messages",
            b'data: {"type":"message_start","message":{}}\n\n',
        ),
        (
            "gemini",
            "/v1beta/models/test:streamGenerateContent",
            b'data: {"candidates":[{"index":0}]}\n\n',
        ),
    ],
)
def test_provider_stream_requires_a_successful_terminal_event(provider, route, payload):
    with pytest.raises(SSEParseError):
        _parse_sse_response(payload, provider, require_terminal=True, path=route)
