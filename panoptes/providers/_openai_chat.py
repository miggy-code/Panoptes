"""OpenAI Chat Completions choices, tool results, and stream reconstruction."""

from __future__ import annotations

from typing import Any

from .base import SSEParseError, _decode_function_arguments


def extract_tool_calls(resp_body: dict) -> list[dict]:
    events: list[dict] = []
    choices = resp_body.get("choices", [])
    if not isinstance(choices, list):
        raise SSEParseError("Chat Completions choices must be a list")
    for choice_index, choice in enumerate(choices):
        if not isinstance(choice, dict):
            raise SSEParseError(
                f"Chat Completions choice {choice_index} must be an object"
            )
        message = choice.get("message", {})
        if not isinstance(message, dict):
            raise SSEParseError(
                f"Chat Completions choice {choice_index} message must be an object"
            )
        tool_calls = message.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            raise SSEParseError("Chat Completions tool_calls must be a list")
        for call_index, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("type", "function") != "function":
                raise SSEParseError(
                    f"Chat Completions tool call {call_index} is not a function object"
                )
            func = tc.get("function", {})
            if not isinstance(func, dict):
                raise SSEParseError(
                    f"Chat Completions tool call {call_index} function must be an object"
                )
            params = _decode_function_arguments(
                func.get("arguments", "{}"),
                source=f"Chat Completions tool call {call_index}",
            )
            events.append(
                {
                    "tool_name": func.get("name", "unknown"),
                    "parameters": params,
                    "call_id": tc.get("id") or None,
                }
            )
        legacy_call = message.get("function_call")
        if legacy_call is not None:
            if tool_calls:
                raise SSEParseError(
                    "Chat Completions message contains both tool_calls and function_call"
                )
            if not isinstance(legacy_call, dict):
                raise SSEParseError("Chat Completions function_call must be an object")
            events.append(
                {
                    "tool_name": legacy_call.get("name", "unknown"),
                    "parameters": _decode_function_arguments(
                        legacy_call.get("arguments", "{}"),
                        source="Chat Completions legacy function call",
                    ),
                    "call_id": None,
                }
            )
    return events


def extract_tool_results(req_body: dict) -> list[dict]:
    events: list[dict] = []
    for msg in req_body.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") in ("tool", "function"):
            events.append(
                {
                    "tool_name": msg.get("name", "unknown"),
                    "result": msg.get("content", ""),
                    "call_id": msg.get("tool_call_id") or None,
                }
            )
    return events


def _validate_function_call(item: dict, *, source: str) -> None:
    """Require a complete, inspectable Chat Completions function call."""
    if not isinstance(item.get("name"), str) or not item["name"]:
        raise SSEParseError(f"{source} function call is missing a name")
    _decode_function_arguments(
        item.get("arguments"),
        source=f"{source} function call",
    )


def reassemble(chunks: list[dict]) -> dict:
    """Reassemble OpenAI chat completion SSE chunks into a final response dict."""
    result: dict[str, Any] = {
        "id": None,
        "object": "chat.completion",
        "created": None,
        "model": None,
        "choices": [],
        "usage": {},
    }
    choices: dict[int, dict] = {}

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        result["id"] = result["id"] or chunk.get("id")
        result["model"] = result["model"] or chunk.get("model")
        result["created"] = result["created"] or chunk.get("created")
        if chunk.get("usage"):
            result["usage"] = chunk["usage"]

        chunk_choices = chunk.get("choices", [])
        if not isinstance(chunk_choices, list):
            raise SSEParseError("Chat Completions stream choices must be a list")
        for choice in chunk_choices:
            if not isinstance(choice, dict):
                raise SSEParseError("Chat Completions stream choice must be an object")
            idx = choice.get("index", 0)
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise SSEParseError(f"invalid Chat Completions choice index: {idx!r}")
            if idx not in choices:
                choices[idx] = {
                    "index": idx,
                    "message": {"role": "assistant", "content": "", "tool_calls": {}},
                    "finish_reason": None,
                }
            c = choices[idx]
            if choice.get("finish_reason"):
                c["finish_reason"] = choice["finish_reason"]

            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise SSEParseError("Chat Completions stream delta must be an object")
            if delta.get("role"):
                c["message"]["role"] = delta["role"]
            if delta.get("content"):
                if not isinstance(delta["content"], str):
                    raise SSEParseError(
                        "Chat Completions content delta must be a string"
                    )
                c["message"]["content"] = (c["message"]["content"] or "") + delta[
                    "content"
                ]

            tool_call_deltas = delta.get("tool_calls") or []
            if not isinstance(tool_call_deltas, list):
                raise SSEParseError("Chat Completions tool-call delta must be a list")
            if tool_call_deltas and delta.get("function_call") is not None:
                raise SSEParseError(
                    "Chat Completions delta contains both tool_calls and function_call"
                )
            for tc_delta in tool_call_deltas:
                if not isinstance(tc_delta, dict):
                    raise SSEParseError(
                        "Chat Completions tool-call delta must be an object"
                    )
                tc_idx = tc_delta.get("index", 0)
                if (
                    isinstance(tc_idx, bool)
                    or not isinstance(tc_idx, int)
                    or tc_idx < 0
                ):
                    raise SSEParseError(
                        f"invalid Chat Completions tool-call index: {tc_idx!r}"
                    )
                if tc_idx not in c["message"]["tool_calls"]:
                    c["message"]["tool_calls"][tc_idx] = {
                        "index": tc_idx,
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    }
                tc = c["message"]["tool_calls"][tc_idx]
                call_type = tc_delta.get("type")
                if call_type not in (None, "", "function"):
                    raise SSEParseError(
                        f"unsupported Chat Completions tool-call type: {call_type!r}"
                    )
                new_id = tc_delta.get("id")
                if new_id:
                    if not isinstance(new_id, str):
                        raise SSEParseError(
                            "Chat Completions tool-call id must be a string"
                        )
                    if tc["id"] and tc["id"] != new_id:
                        raise SSEParseError(
                            "Chat Completions stream contradicted a tool-call id"
                        )
                    tc["id"] = new_id
                func = tc_delta.get("function", {})
                if not isinstance(func, dict):
                    raise SSEParseError(
                        "Chat Completions tool-call function delta must be an object"
                    )
                name_delta = func.get("name", "")
                argument_delta = func.get("arguments", "")
                if not isinstance(name_delta, str) or not isinstance(
                    argument_delta, str
                ):
                    raise SSEParseError(
                        "Chat Completions function deltas must be strings"
                    )
                tc["function"]["name"] += name_delta
                tc["function"]["arguments"] += argument_delta

            legacy_delta = delta.get("function_call")
            if legacy_delta is not None:
                if not isinstance(legacy_delta, dict):
                    raise SSEParseError(
                        "Chat Completions function_call delta must be an object"
                    )
                if c["message"]["tool_calls"]:
                    raise SSEParseError(
                        "Chat Completions mixed tool_calls and function_call"
                    )
                legacy = c["message"].setdefault(
                    "function_call", {"name": "", "arguments": ""}
                )
                name_delta = legacy_delta.get("name", "")
                argument_delta = legacy_delta.get("arguments", "")
                if not isinstance(name_delta, str) or not isinstance(
                    argument_delta, str
                ):
                    raise SSEParseError(
                        "Chat Completions legacy function deltas must be strings"
                    )
                legacy["name"] += name_delta
                legacy["arguments"] += argument_delta

    for idx in sorted(choices.keys()):
        c = choices[idx]
        tc_dict = c["message"].get("tool_calls", {})
        if tc_dict:
            c["message"]["tool_calls"] = [tc_dict[i] for i in sorted(tc_dict.keys())]
            for call_index, tool_call in enumerate(c["message"]["tool_calls"]):
                if not tool_call["id"]:
                    raise SSEParseError(
                        f"Chat Completions tool call {call_index} is missing an id"
                    )
                _validate_function_call(
                    tool_call["function"],
                    source=f"Chat Completions tool call {call_index}",
                )
        else:
            del c["message"]["tool_calls"]
        legacy_call = c["message"].get("function_call")
        if legacy_call is not None:
            _validate_function_call(
                legacy_call,
                source="Chat Completions legacy",
            )
        if not c["message"].get("content"):
            c["message"]["content"] = None
        result["choices"].append(c)

    return result
