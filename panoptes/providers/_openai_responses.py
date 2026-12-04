"""OpenAI Responses items, tool results, and stream reconstruction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from dataclasses import field as dataclass_field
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


@dataclass
class _StreamedItem:
    item: dict
    done: bool = False
    completed_fields: set[str] = dataclass_field(default_factory=set)

    def extend_text(
        self, event: dict, *, index: int, kind: str, key: str, label: str, target: str
    ) -> None:
        if self.done or key in self.completed_fields:
            raise SSEParseError(f"{label} continued after completion at index {index}")
        delta = event.get("delta")
        if not isinstance(delta, str):
            description = "function-call argument" if key == "arguments" else label
            raise SSEParseError(f"{description} delta must be a string")
        if self.item.get("type") != kind:
            raise SSEParseError(f"{label} targeted {target} output index {index}")
        existing = self.item.get(key, "")
        if not isinstance(existing, str):
            raise SSEParseError(f"{label} changed representation")
        self.item[key] = existing + delta

    def finish_text(
        self, event: dict, *, index: int, kind: str, key: str, label: str
    ) -> None:
        if key in self.completed_fields:
            raise SSEParseError(f"duplicate {label} completion at index {index}")
        value = event.get(key)
        source = event["type"]
        if not isinstance(value, str):
            raise SSEParseError(f"{source} is missing {key}")
        merge = _merge_function_call if key == "arguments" else _merge_action_item
        self.item = merge(self.item, {"type": kind, key: value}, source=source)
        self.completed_fields.add(key)


def _record_output_item(items: dict[int, _StreamedItem], event: dict) -> None:
    source = event["type"]
    index = _output_index(event, len(items))
    item = event.get("item")
    if not isinstance(item, dict):
        raise SSEParseError(f"{source} is missing an item")
    existing = items.get(index)
    if source == "response.output_item.added":
        if existing is not None:
            raise SSEParseError(f"duplicate {source} for output index {index}")
        items[index] = _StreamedItem(dict(item))
        return

    if existing is None:
        items[index] = _StreamedItem(dict(item), done=True)
        return
    if existing.done:
        raise SSEParseError(f"duplicate {source} for output index {index}")
    earlier_type = existing.item.get("type")
    item_type = item.get("type")
    if earlier_type in _ACTION_OUTPUT_TYPES or item_type in _ACTION_OUTPUT_TYPES:
        if earlier_type not in _ACTION_OUTPUT_TYPES:
            raise SSEParseError(f"{source} changed a non-action item into an action")
        existing.item = _merge_action_item(existing.item, item, source=source)
    elif earlier_type not in (None, "") and item_type not in (None, "", earlier_type):
        raise SSEParseError(f"{source} changed an output item type")
    else:
        existing.item = dict(item)
    existing.done = True


_STREAM_TEXT_FIELDS = {
    "function_call": ("arguments", "function-call arguments", "non-call"),
    "custom_tool_call": ("input", "custom-tool input", "non-custom"),
}


def _record_output_text(
    items: dict[int, _StreamedItem], event: dict, kind: str
) -> None:
    key, label, target = _STREAM_TEXT_FIELDS[kind]
    index = _output_index(event)
    state = items.setdefault(index, _StreamedItem({"type": kind, key: ""}))
    if event["type"].endswith(".done"):
        state.finish_text(event, index=index, kind=kind, key=key, label=label)
    else:
        state.extend_text(
            event, index=index, kind=kind, key=key, label=label, target=target
        )


def reassemble(events: list[dict]) -> dict:
    """Reassemble Responses API events with monotonic tool-call evidence."""
    response: dict[str, Any] = {"object": "response", "output": [], "usage": {}}
    streamed_output: dict[int, _StreamedItem] = {}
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
        elif event_type in ("response.output_item.added", "response.output_item.done"):
            _record_output_item(streamed_output, event)
        elif event_type in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            _record_output_text(streamed_output, event, "function_call")
        elif event_type in (
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
        ):
            _record_output_text(streamed_output, event, "custom_tool_call")
        elif event_type == "response.completed":
            completed = event.get("response")
            if not isinstance(completed, dict):
                raise SSEParseError("response.completed is missing a response object")
            if final_response is not None:
                raise SSEParseError("duplicate response.completed event")
            final_response = dict(completed)

    if final_response is not None:
        response.update(final_response)
    response["output"] = _reconcile_output(streamed_output, final_response)
    return response


def _reconcile_output(
    streamed_output: dict[int, _StreamedItem], final_response: dict | None
) -> list[dict]:
    if final_response is not None:
        raw_final_output = final_response.get("output", [])
        if not isinstance(raw_final_output, list) or not all(
            isinstance(item, dict) for item in raw_final_output
        ):
            raise SSEParseError("response.completed output must be a list of objects")
        final_output = [dict(item) for item in raw_final_output]
    else:
        final_output = [
            dict(streamed_output[index].item) for index in sorted(streamed_output)
        ]

    # Output indices are part of the Responses stream protocol. A completed
    # response cannot rewrite an item at a previously announced index into a
    # different kind of evidence.
    for index, state in streamed_output.items():
        streamed = state.item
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
        state = streamed_output[index]
        streamed = state.item
        if streamed.get("type") not in _ACTION_OUTPUT_TYPES:
            continue
        match = _matching_final_action(streamed, index, final_output)
        if match is None:
            if not state.done and not state.completed_fields:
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
        state = streamed_output[index]
        streamed = state.item
        if streamed.get("type") not in _ACTION_RESULT_OUTPUT_TYPES:
            continue
        if index < len(final_output):
            continue
        if not state.done:
            raise SSEParseError(
                f"incomplete streamed action result at output index {index}"
            )
        _validate_responses_output_item(streamed, index=index)
        final_output.append(dict(streamed))

    for index, item in enumerate(final_output):
        _validate_responses_output_item(item, index=index)

    return final_output
