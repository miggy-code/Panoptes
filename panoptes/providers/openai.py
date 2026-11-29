"""OpenAI API provider adapter."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from . import _openai_chat, _openai_responses
from .base import (
    Provider,
    SSEParseError,
    _optional_usage_counts,
    _parse_sse_frames,
    _route_matches,
)

_ROUTES = (
    re.compile(r"/v1/chat/completions"),
    re.compile(r"/v1/completions"),
    re.compile(r"/v1/responses(?:/[^/]+)?"),
    re.compile(r"/v1/models(?:/[^/]+)?"),
)


class OpenAIProvider(Provider):
    """Adapter for the OpenAI Chat Completions / Responses API."""

    name = "openai"

    def matches_path(self, path: str) -> bool:
        return _route_matches(path, _ROUTES)

    def matches_body(self, body: dict | None) -> bool:
        if not isinstance(body, dict):
            return False
        return isinstance(body.get("messages"), list) or "input" in body

    @property
    def default_upstream(self) -> str:
        return "https://api.openai.com"

    def _request_info(self, body: dict) -> dict[str, Any]:
        tools = body.get("tools") or body.get("functions")
        if "input" in body and "messages" not in body:
            input_value = body.get("input")
            messages_count = (
                len(input_value)
                if isinstance(input_value, list)
                else int(input_value is not None)
            )
        else:
            messages_count = len(body.get("messages", []))
        return {
            "model": body.get("model", "unknown"),
            "messages_count": messages_count,
            "tools_count": len(tools) if isinstance(tools, list) else 0,
            "stream": bool(body.get("stream", False)),
        }

    def _fingerprint_parts(self, body: dict) -> tuple[Any, list, list]:
        tools = body.get("tools") or body.get("functions")
        names: list = []
        for tool in tools if isinstance(tools, list) else []:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            names.append(
                (function.get("name") if isinstance(function, dict) else None)
                or tool.get("name")
                or tool.get("type")
            )
        if "input" in body and "messages" not in body:
            value = body.get("input")
            turns = (
                value
                if isinstance(value, list)
                else ([value] if value is not None else [])
            )
            return body.get("instructions"), turns, names
        messages = body.get("messages")
        system: list = []
        turns = []
        for message in messages if isinstance(messages, list) else []:
            if isinstance(message, dict) and message.get("role") in (
                "system",
                "developer",
            ):
                system.append(message.get("content"))
            else:
                turns.append(message)
        return system or None, turns, names

    @staticmethod
    def _response_dialect(
        *,
        path: str | None,
        has_responses_shape: bool,
        has_chat_shape: bool,
    ) -> str:
        """Select one response dialect without trusting response-controlled hints."""
        route = urlparse(path).path.rstrip("/") if path else ""
        if route.endswith("/responses") or "/responses/" in route:
            if has_chat_shape:
                raise SSEParseError(
                    "Responses endpoint returned a cross-dialect Chat payload"
                )
            return "responses"
        if route.endswith("/chat/completions") or route.endswith("/completions"):
            if has_responses_shape:
                raise SSEParseError(
                    "Chat Completions endpoint returned a cross-dialect Responses payload"
                )
            return "chat"

        # Backward-compatible/custom-upstream fallback. Ambiguous content is
        # rejected; an untrusted response never gets to choose which evidence
        # the policy layer sees when both dialects are present.
        if has_responses_shape and has_chat_shape:
            raise SSEParseError("OpenAI response mixes Chat and Responses dialects")
        return "responses" if has_responses_shape else "chat"

    def extract_tool_calls(
        self,
        resp_body: dict,
        *,
        path: str | None = None,
    ) -> list[dict]:
        dialect = self._response_dialect(
            path=path,
            has_responses_shape="output" in resp_body,
            has_chat_shape="choices" in resp_body,
        )
        if dialect == "responses":
            return _openai_responses.extract_tool_calls(resp_body)
        return _openai_chat.extract_tool_calls(resp_body)

    def extract_tool_results(self, req_body: dict) -> list[dict]:
        return _openai_responses.extract_tool_results(
            req_body
        ) or _openai_chat.extract_tool_results(req_body)

    def extract_requested_tools(self, req_body: dict) -> dict[str, list[str]]:
        requested: list[str] = []
        client_side: list[str] = []
        server_side: list[str] = []
        unknown: list[str] = []
        targets: list[str] = []
        client_types = {
            "function",
            "custom",
            "computer",
            "computer_use_preview",
            "apply_patch",
            "local_shell",
            "namespace",
        }
        server_types = {
            "web_search",
            "web_search_preview",
            "file_search",
            "code_interpreter",
            "image_generation",
            "mcp",
            "tool_search",
        }
        raw_tools = req_body.get("tools", [])
        if raw_tools is None:
            raw_tools = []
        if not isinstance(raw_tools, list):
            raise SSEParseError("OpenAI request tools must be a list")
        for index, tool in enumerate(raw_tools):
            if not isinstance(tool, dict):
                raise SSEParseError(f"OpenAI request tool {index} must be an object")
            tool_type = tool.get("type")
            if not isinstance(tool_type, str) or not tool_type:
                raise SSEParseError(f"OpenAI request tool {index} is missing a type")
            name = tool.get("name")
            if tool_type == "function" and isinstance(tool.get("function"), dict):
                name = tool["function"].get("name", name)
            label = (
                f"{tool_type}:{name}" if isinstance(name, str) and name else tool_type
            )
            requested.append(label)
            if tool_type == "shell":
                environment = tool.get("environment")
                if not isinstance(environment, dict):
                    unknown.append("shell:missing_environment")
                else:
                    environment_type = environment.get("type")
                    if not isinstance(environment_type, str):
                        environment_type = ""
                    if environment_type == "local":
                        client_side.append(label)
                    elif environment_type in (
                        "container_auto",
                        "container_reference",
                    ):
                        server_side.append(label)
                    else:
                        unknown.append(
                            f"shell:environment:{environment_type or 'missing'}"
                        )
                    if environment_type:
                        targets.append(f"environment.type:{environment_type}")
                    container_id = environment.get("container_id")
                    if isinstance(container_id, str) and container_id:
                        targets.append(f"container_id:{container_id}")
                    network_policy = environment.get("network_policy")
                    if isinstance(network_policy, dict):
                        allowed_domains = network_policy.get("allowed_domains", [])
                        if not isinstance(allowed_domains, list):
                            raise SSEParseError(
                                "OpenAI shell allowed_domains must be a list"
                            )
                        for domain in allowed_domains:
                            if isinstance(domain, str) and domain:
                                targets.append(f"allowed_domain:{domain}")
            elif tool_type in client_types:
                client_side.append(label)
            elif tool_type in server_types:
                server_side.append(label)
            else:
                unknown.append(label)
            for key in (
                "server_url",
                "server_label",
                "container",
                "vector_store_ids",
            ):
                value = tool.get(key)
                if isinstance(value, str) and value:
                    targets.append(f"{key}:{value}")
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item:
                            targets.append(f"{key}:{item}")

        legacy_functions = req_body.get("functions", [])
        if legacy_functions is None:
            legacy_functions = []
        if not isinstance(legacy_functions, list):
            raise SSEParseError("OpenAI request functions must be a list")
        for index, function in enumerate(legacy_functions):
            if not isinstance(function, dict):
                raise SSEParseError(f"OpenAI legacy function {index} must be an object")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise SSEParseError(f"OpenAI legacy function {index} is missing a name")
            label = f"function:{name}"
            requested.append(label)
            client_side.append(label)

        return {
            "requested_tools": requested,
            "client_side_tools": client_side,
            "server_side_tools": server_side,
            "unknown_tool_types": unknown,
            "requested_tool_targets": targets,
        }

    def extract_usage(self, resp_body: dict) -> dict:
        usage = resp_body.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        responses = "input_tokens" in usage or "output_tokens" in usage
        input_details = usage.get(
            "input_tokens_details" if responses else "prompt_tokens_details"
        )
        output_details = usage.get(
            "output_tokens_details" if responses else "completion_tokens_details"
        )
        return {
            **_optional_usage_counts(
                usage,
                {
                    "input_tokens" if responses else "prompt_tokens": "tokens_in",
                    "output_tokens" if responses else "completion_tokens": "tokens_out",
                },
            ),
            **_optional_usage_counts(
                input_details,
                {
                    "cached_tokens": "cached_input_tokens",
                    "cache_write_tokens": "cache_creation_input_tokens",
                },
            ),
            **_optional_usage_counts(
                output_details, {"reasoning_tokens": "reasoning_tokens"}
            ),
        }

    def reassemble_sse(
        self,
        raw_bytes: bytes,
        *,
        path: str | None = None,
        require_terminal: bool = False,
    ) -> dict:
        events, done = _parse_sse_frames(raw_bytes)
        if not events:
            raise SSEParseError("OpenAI SSE response contained no JSON data events")
        has_responses_shape = any(
            str(event.get("type", "")).startswith("response.") or "output" in event
            for event in events
        )
        has_chat_shape = any("choices" in event for event in events)
        dialect = self._response_dialect(
            path=path,
            has_responses_shape=has_responses_shape,
            has_chat_shape=has_chat_shape,
        )
        for event in events:
            kind = event.get("type")
            if (
                kind in ("error", "response.failed", "response.incomplete")
                or "error" in event
            ):
                raise SSEParseError(f"OpenAI stream reported {kind or 'error'}")
        if dialect == "responses":
            result = _openai_responses.reassemble(events)
            if require_terminal and events[-1].get("type") != "response.completed":
                raise SSEParseError("Responses stream ended before response.completed")
            return result
        if require_terminal and not done:
            raise SSEParseError("Chat Completions stream ended before [DONE]")
        return _openai_chat.reassemble(events)
