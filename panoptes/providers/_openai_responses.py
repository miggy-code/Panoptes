"""OpenAI Responses items, tool results, and stream reconstruction."""

from __future__ import annotations

import json
from typing import Any

from .base import SSEParseError, _decode_function_arguments, _strict_json_loads

_CLIENT_ACTION_OUTPUT_TYPES = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "computer_call",
        "local_shell_call",
        "shell_call",
        "apply_patch_call",
    }
)
_SERVER_ACTION_OUTPUT_TYPES = frozenset(
    {
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "mcp_call",
        "mcp_list_tools",
        "mcp_approval_request",
        "tool_search_call",
    }
)
_ACTION_OUTPUT_TYPES = _CLIENT_ACTION_OUTPUT_TYPES | _SERVER_ACTION_OUTPUT_TYPES
_ACTION_RESULT_OUTPUT_TYPES = frozenset(
    {
        "shell_call_output",
        "apply_patch_call_output",
    }
)
_NON_ACTION_OUTPUT_TYPES = frozenset(
    {
        "message",
        "reasoning",
        "compaction",
    }
)


def _required_text(value: Any, *, source: str) -> str:
    if not isinstance(value, str) or not value:
        raise SSEParseError(f"{source} must be a non-empty string")
    return value


def _optional_call_id(item: dict, *, source: str) -> str | None:
    value = item.get("call_id") or item.get("id")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise SSEParseError(f"{source} has an invalid call identifier")
    return value


def _responses_action_parameters(
    item: dict,
    *,
    item_type: str,
    source: str,
) -> dict:
    """Return complete structured policy input for a Responses action item."""
    if item_type == "function_call":
        return _decode_function_arguments(
            item.get("arguments", "{}"),
            source=source,
        )
    if item_type == "custom_tool_call":
        if "input" not in item:
            raise SSEParseError(f"{source} is missing custom tool input")
        return {"input": item["input"]}

    for field in ("action", "operation"):
        if field in item:
            value = item[field]
            if not isinstance(value, dict):
                raise SSEParseError(f"{source} {field} must be an object")
            return dict(value)

    parameters: dict[str, Any] = {}
    if "arguments" in item:
        arguments = item["arguments"]
        if isinstance(arguments, str):
            try:
                arguments = _strict_json_loads(arguments)
            except (json.JSONDecodeError, ValueError) as exc:
                raise SSEParseError(
                    f"{source} has invalid or ambiguous arguments"
                ) from exc
        if not isinstance(arguments, dict):
            raise SSEParseError(f"{source} arguments must be an object")
        parameters.update(arguments)

    # These are the security-relevant inputs used by current hosted-tool
    # output items. Results and generated content are intentionally excluded:
    # they can be large and are not instructions to execute.
    for field in (
        "query",
        "queries",
        "code",
        "input",
        "name",
        "server_label",
        "container_id",
    ):
        if field in item and field not in parameters:
            parameters[field] = item[field]
    return parameters


def _extract_responses_action(item: dict, *, index: int) -> dict | None:
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise SSEParseError(f"Responses output item {index} is missing a type")
    if item_type in _NON_ACTION_OUTPUT_TYPES:
        return None
    if item_type in _ACTION_RESULT_OUTPUT_TYPES:
        _extract_responses_action_result(item, index=index)
        return None
    if item_type not in _ACTION_OUTPUT_TYPES:
        # A new output-item type may be a new execution primitive. Treating it
        # as harmless would silently weaken enforcement until the adapter is
        # upgraded.
        raise SSEParseError(f"unsupported Responses output item type {item_type!r}")

    source = f"Responses {item_type} item {index}"
    if item_type in ("function_call", "custom_tool_call"):
        tool_name = _required_text(item.get("name"), source=f"{source} name")
    elif item_type.startswith("mcp_") and isinstance(item.get("name"), str):
        tool_name = item["name"] or item_type.removesuffix("_call")
    else:
        tool_name = item_type.removesuffix("_call")

    status = item.get("status")
    if status is not None and not isinstance(status, str):
        raise SSEParseError(f"{source} status must be a string")
    execution_scope = (
        "client" if item_type in _CLIENT_ACTION_OUTPUT_TYPES else "provider"
    )
    if execution_scope == "client" or item_type == "mcp_approval_request":
        outcome_status = "pending"
    elif status in ("failed", "error", "cancelled"):
        outcome_status = "error"
    elif status in ("in_progress", "queued"):
        outcome_status = "pending"
    else:
        # Hosted actions in a completed response have crossed the provider
        # execution boundary even when no per-item status is supplied.
        outcome_status = "success"

    action = {
        "tool_name": tool_name,
        "parameters": _responses_action_parameters(
            item,
            item_type=item_type,
            source=source,
        ),
        "call_id": _optional_call_id(item, source=source),
    }
    # Preserve the long-standing function-call adapter contract. Extended
    # metadata is needed for non-function action types, where the proxy must
    # distinguish a client proposal from an already executed hosted tool.
    if item_type != "function_call":
        action.update(
            {
                "execution_scope": execution_scope,
                "provider_item_type": item_type,
                "outcome_status": outcome_status,
            }
        )
    return action


def _extract_responses_action_result(item: dict, *, index: int) -> dict:
    item_type = item.get("type")
    if item_type not in _ACTION_RESULT_OUTPUT_TYPES:
        raise SSEParseError(
            f"Responses output item {index} is not a supported action result"
        )
    source = f"Responses {item_type} item {index}"
    call_id = _required_text(item.get("call_id"), source=f"{source} call_id")
    status = item.get("status")
    if status is not None and not isinstance(status, str):
        raise SSEParseError(f"{source} status must be a string")
    return {
        "call_id": call_id,
        "status": status,
        "result": item.get("output"),
        "result_type": item_type,
    }


def extract_tool_calls(resp_body: dict) -> list[dict]:
    events: list[dict] = []
    output = resp_body.get("output", [])
    if not isinstance(output, list):
        raise SSEParseError("Responses output must be a list")
    action_results: dict[tuple[str, str], dict] = {}
    for index, item in enumerate(output):
        if not isinstance(item, dict):
            raise SSEParseError(f"Responses output item {index} must be an object")
        item_type = item.get("type")
        if item_type in _ACTION_RESULT_OUTPUT_TYPES:
            result = _extract_responses_action_result(item, index=index)
            action_type = item_type.removesuffix("_output")
            key = (action_type, result["call_id"])
            if key in action_results:
                raise SSEParseError(
                    f"duplicate Responses result for {result['call_id']!r}"
                )
            action_results[key] = result

    for index, item in enumerate(output):
        action = _extract_responses_action(item, index=index)
        if action is not None:
            action_type = item["type"]
            call_id = action.get("call_id")
            if isinstance(call_id, str):
                paired_result = action_results.pop(
                    (action_type, call_id),
                    None,
                )
            else:
                paired_result = None
            if action_type == "shell_call" and paired_result is not None:
                result_status = paired_result["status"]
                action.update(
                    {
                        "execution_scope": "provider",
                        "outcome_status": (
                            "error"
                            if result_status
                            in (
                                "failed",
                                "error",
                                "cancelled",
                            )
                            else "pending"
                            if result_status in ("queued", "in_progress")
                            else "success"
                        ),
                        "server_result": paired_result["result"],
                        "server_result_type": paired_result["result_type"],
                    }
                )
            events.append(action)
    if action_results:
        raise SSEParseError("Responses output contains an unpaired action result")
    return events


def extract_tool_results(req_body: dict) -> list[dict]:
    events: list[dict] = []
    input_items = req_body.get("input")
    if isinstance(input_items, list):
        result_types = {
            "function_call_output": "unknown",
            "custom_tool_call_output": "custom",
            "computer_call_output": "computer",
            "shell_call_output": "shell",
            "local_shell_call_output": "local_shell",
            "apply_patch_call_output": "apply_patch",
        }
        for index, item in enumerate(input_items):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type not in result_types:
                continue
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                raise SSEParseError(
                    f"OpenAI {item_type} item {index} is missing call_id"
                )
            status = item.get("status")
            if status is not None and not isinstance(status, str):
                raise SSEParseError(
                    f"OpenAI {item_type} item {index} status must be a string"
                )
            name = item.get("name")
            if not isinstance(name, str) or not name:
                name = result_types[item_type]
            events.append(
                {
                    "tool_name": name,
                    "result": item.get("output", ""),
                    "call_id": call_id,
                    "is_error": (
                        status in ("failed", "error", "cancelled")
                        or item.get("error") is not None
                    ),
                }
            )
    return events


def _output_index(event: dict, fallback: int = 0) -> int:
    """Return a valid Responses output index or reject ambiguous state."""
    index = event.get("output_index", fallback)
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise SSEParseError(f"invalid Responses output_index: {index!r}")
    return index


def _arguments_equal(left: Any, right: Any) -> bool:
    """Compare function arguments semantically when both sides are JSON strings."""
    if left == right:
        return True
    if isinstance(left, str) and isinstance(right, str):
        try:
            return _strict_json_loads(left) == _strict_json_loads(right)
        except (json.JSONDecodeError, ValueError, TypeError):
            return False
    return False


def _merge_function_call(
    earlier: dict,
    later: dict,
    *,
    source: str,
) -> dict:
    """Monotonically merge two representations of one function call.

    Security-relevant identity or argument contradictions are rejected instead
    of letting a later event overwrite what enforcement already observed.
    """
    if earlier.get("type") not in (None, "", "function_call"):
        raise SSEParseError(f"{source} changed an output item into a function call")
    if later.get("type") not in (None, "", "function_call"):
        raise SSEParseError(f"{source} changed a function call into another item type")

    merged = dict(earlier)
    for field in ("id", "call_id", "name"):
        old = earlier.get(field)
        new = later.get(field)
        if old not in (None, "") and new not in (None, "") and old != new:
            raise SSEParseError(
                f"{source} contradicted function-call {field}: {old!r} != {new!r}"
            )
        if old in (None, "") and new not in (None, ""):
            merged[field] = new

    old_arguments = earlier.get("arguments")
    new_arguments = later.get("arguments")
    if (
        old_arguments not in (None, "")
        and new_arguments not in (None, "")
        and not _arguments_equal(old_arguments, new_arguments)
    ):
        raise SSEParseError(f"{source} contradicted function-call arguments")
    if old_arguments in (None, "") and new_arguments not in (None, ""):
        merged["arguments"] = new_arguments

    for key, value in later.items():
        if key not in merged:
            merged[key] = value
    merged["type"] = "function_call"
    return merged


def _merge_action_item(
    earlier: dict,
    later: dict,
    *,
    source: str,
) -> dict:
    """Monotonically merge two representations of one action output item."""
    earlier_type = earlier.get("type")
    later_type = later.get("type")
    if earlier_type == "function_call" or later_type == "function_call":
        return _merge_function_call(earlier, later, source=source)
    if earlier_type not in _ACTION_OUTPUT_TYPES:
        raise SSEParseError(f"{source} targeted a non-action output item")
    if later_type not in (None, "", earlier_type):
        raise SSEParseError(
            f"{source} changed action type {earlier_type!r} to {later_type!r}"
        )

    merged = dict(earlier)
    immutable_fields = (
        "id",
        "call_id",
        "name",
        "action",
        "operation",
        "arguments",
        "input",
        "query",
        "queries",
        "code",
        "server_label",
        "container_id",
    )
    for field in immutable_fields:
        old = earlier.get(field)
        new = later.get(field)
        if old not in (None, "", [], {}) and new not in (None, "", [], {}):
            equal = _arguments_equal(old, new) if field == "arguments" else old == new
            if not equal:
                raise SSEParseError(
                    f"{source} contradicted {earlier_type} field {field!r}"
                )
        if old in (None, "", [], {}) and new not in (None, "", [], {}):
            merged[field] = new

    # Status may advance monotonically as execution completes. Preserve the
    # latest status while keeping action identity and inputs immutable.
    if later.get("status") is not None:
        if not isinstance(later["status"], str):
            raise SSEParseError(f"{source} action status must be a string")
        merged["status"] = later["status"]
    for key, value in later.items():
        if key not in merged:
            merged[key] = value
    merged["type"] = earlier_type
    return merged


def _validate_responses_output_item(item: dict, *, index: int) -> None:
    """Validate a final output item and reject unknown execution surfaces."""
    _extract_responses_action(item, index=index)


def _matching_final_action(
    streamed: dict,
    index: int,
    final_output: list[dict],
) -> int | None:
    """Find a corresponding final action without trusting positional overwrite."""
    streamed_type = streamed.get("type")
    identifiers = {
        value
        for value in (streamed.get("call_id"), streamed.get("id"))
        if isinstance(value, str) and value
    }
    identity_matches: list[int] = []
    if identifiers:
        for final_index, item in enumerate(final_output):
            if item.get("type") != streamed_type:
                continue
            final_identifiers = {
                value
                for value in (item.get("call_id"), item.get("id"))
                if isinstance(value, str) and value
            }
            if identifiers & final_identifiers:
                identity_matches.append(final_index)
        if len(identity_matches) > 1:
            raise SSEParseError("final response duplicated a streamed function call")
        if identity_matches:
            return identity_matches[0]

    if index < len(final_output) and final_output[index].get("type") == streamed_type:
        return index
    return None


def reassemble(events: list[dict]) -> dict:
    """Reassemble Responses API events with monotonic tool-call evidence."""
    response: dict[str, Any] = {"object": "response", "output": [], "usage": {}}
    streamed_output: dict[int, dict] = {}
    started: set[int] = set()
    item_done: set[int] = set()
    arguments_done: set[int] = set()
    custom_input_done: set[int] = set()
    final_response: dict | None = None

    for event in events:
        event_type = event.get("type")
        if event_type in ("response.created", "response.in_progress"):
            partial = event.get("response")
            if not isinstance(partial, dict):
                raise SSEParseError(f"{event_type} is missing a response object")
            response.update(
                {key: value for key, value in partial.items() if key != "output"}
            )
        elif event_type == "response.output_item.added":
            index = _output_index(event, len(streamed_output))
            item = event.get("item")
            if not isinstance(item, dict):
                raise SSEParseError("response.output_item.added is missing an item")
            if index in started:
                raise SSEParseError(
                    f"duplicate response.output_item.added for output index {index}"
                )
            started.add(index)
            streamed_output[index] = dict(item)
        elif event_type == "response.output_item.done":
            index = _output_index(event, len(streamed_output))
            item = event.get("item")
            if not isinstance(item, dict):
                raise SSEParseError("response.output_item.done is missing an item")
            if index in item_done:
                raise SSEParseError(
                    f"duplicate response.output_item.done for output index {index}"
                )
            existing = streamed_output.get(index)
            existing_type = existing.get("type") if existing is not None else None
            item_type = item.get("type")
            if existing is not None and (
                existing_type in _ACTION_OUTPUT_TYPES
                or item_type in _ACTION_OUTPUT_TYPES
            ):
                if existing_type not in _ACTION_OUTPUT_TYPES:
                    raise SSEParseError(
                        "response.output_item.done changed a non-action item "
                        "into an action"
                    )
                streamed_output[index] = _merge_action_item(
                    existing, item, source="response.output_item.done"
                )
            elif (
                existing is not None
                and existing_type not in (None, "")
                and item_type not in (None, "", existing_type)
            ):
                raise SSEParseError(
                    "response.output_item.done changed an output item type"
                )
            else:
                streamed_output[index] = dict(item)
            started.add(index)
            item_done.add(index)
        elif event_type == "response.function_call_arguments.delta":
            index = _output_index(event)
            if index in item_done or index in arguments_done:
                raise SSEParseError(
                    f"function-call arguments continued after completion at index {index}"
                )
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise SSEParseError("function-call argument delta must be a string")
            item = streamed_output.setdefault(
                index, {"type": "function_call", "arguments": ""}
            )
            if item.get("type") != "function_call":
                raise SSEParseError(
                    f"function-call arguments targeted non-call output index {index}"
                )
            existing_arguments = item.get("arguments", "")
            if not isinstance(existing_arguments, str):
                raise SSEParseError("function-call arguments changed representation")
            item["arguments"] = existing_arguments + delta
            started.add(index)
        elif event_type == "response.function_call_arguments.done":
            index = _output_index(event)
            if index in arguments_done:
                raise SSEParseError(
                    f"duplicate function-call arguments completion at index {index}"
                )
            arguments = event.get("arguments")
            if not isinstance(arguments, str):
                raise SSEParseError(
                    "response.function_call_arguments.done is missing arguments"
                )
            existing = streamed_output.setdefault(
                index, {"type": "function_call", "arguments": ""}
            )
            streamed_output[index] = _merge_function_call(
                existing,
                {"type": "function_call", "arguments": arguments},
                source="response.function_call_arguments.done",
            )
            started.add(index)
            arguments_done.add(index)
        elif event_type == "response.custom_tool_call_input.delta":
            index = _output_index(event)
            if index in item_done or index in custom_input_done:
                raise SSEParseError(
                    f"custom-tool input continued after completion at index {index}"
                )
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise SSEParseError("custom-tool input delta must be a string")
            item = streamed_output.setdefault(
                index, {"type": "custom_tool_call", "input": ""}
            )
            if item.get("type") != "custom_tool_call":
                raise SSEParseError(
                    f"custom-tool input targeted non-custom output index {index}"
                )
            existing_input = item.get("input", "")
            if not isinstance(existing_input, str):
                raise SSEParseError("custom-tool input changed representation")
            item["input"] = existing_input + delta
            started.add(index)
        elif event_type == "response.custom_tool_call_input.done":
            index = _output_index(event)
            if index in custom_input_done:
                raise SSEParseError(
                    f"duplicate custom-tool input completion at index {index}"
                )
            input_value = event.get("input")
            if not isinstance(input_value, str):
                raise SSEParseError(
                    "response.custom_tool_call_input.done is missing input"
                )
            existing = streamed_output.setdefault(
                index, {"type": "custom_tool_call", "input": ""}
            )
            streamed_output[index] = _merge_action_item(
                existing,
                {"type": "custom_tool_call", "input": input_value},
                source="response.custom_tool_call_input.done",
            )
            started.add(index)
            custom_input_done.add(index)
        elif event_type == "response.completed":
            completed = event.get("response")
            if not isinstance(completed, dict):
                raise SSEParseError("response.completed is missing a response object")
            if final_response is not None:
                raise SSEParseError("duplicate response.completed event")
            final_response = dict(completed)

    if final_response is not None:
        response.update(final_response)
        raw_final_output = final_response.get("output", [])
        if not isinstance(raw_final_output, list) or not all(
            isinstance(item, dict) for item in raw_final_output
        ):
            raise SSEParseError("response.completed output must be a list of objects")
        final_output = [dict(item) for item in raw_final_output]
    else:
        final_output = [
            dict(streamed_output[index]) for index in sorted(streamed_output)
        ]

    # Output indices are part of the Responses stream protocol. A completed
    # response cannot rewrite an item at a previously announced index into a
    # different kind of evidence.
    for index, streamed in streamed_output.items():
        if index >= len(final_output):
            continue
        streamed_type = streamed.get("type")
        final_type = final_output[index].get("type")
        if streamed_type not in (None, "") and final_type not in (
            None,
            "",
            streamed_type,
        ):
            raise SSEParseError(
                f"response.completed changed output type at index {index}"
            )

    for index in sorted(streamed_output):
        streamed = streamed_output[index]
        if streamed.get("type") not in _ACTION_OUTPUT_TYPES:
            continue
        match = _matching_final_action(streamed, index, final_output)
        if match is None:
            completed_by_delta = index in arguments_done or index in custom_input_done
            if index not in item_done and not completed_by_delta:
                raise SSEParseError(
                    f"incomplete streamed action at output index {index}"
                )
            _validate_responses_output_item(streamed, index=index)
            final_output.append(dict(streamed))
            continue

        merged = _merge_action_item(
            streamed,
            final_output[match],
            source="response.completed",
        )
        _validate_responses_output_item(merged, index=match)
        final_output[match] = merged

    for index in sorted(streamed_output):
        streamed = streamed_output[index]
        if streamed.get("type") not in _ACTION_RESULT_OUTPUT_TYPES:
            continue
        if index < len(final_output):
            continue
        if index not in item_done:
            raise SSEParseError(
                f"incomplete streamed action result at output index {index}"
            )
        _validate_responses_output_item(streamed, index=index)
        final_output.append(dict(streamed))

    for index, item in enumerate(final_output):
        _validate_responses_output_item(item, index=index)

    response["output"] = final_output
    return response
