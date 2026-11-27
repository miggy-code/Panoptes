#!/usr/bin/env python3
"""Tests for panoptes/schema.py — normalization, derivation, and redaction.

Covers:
  - DATA_ACCESS_CLASSIFIERS: tag derivation from parameter strings and targets
  - redact_secrets: key-based and content-based redaction
  - normalize_event: data_accessed derivation end-to-end
  - extract_index_fields: explicit call_id extraction
"""

import json
import os
import tempfile

import pytest

from panoptes.capture import HERMES_CAPABILITIES
from panoptes.db import AuditDB
from panoptes.schema import (
    MAX_COST_INTEGER,
    ValidationError,
    _derive_data_accessed,
    extract_index_fields,
    normalize_event,
    redact_secrets,
    validate_event,
)


def test_redaction_recognizes_sensitive_keys_and_preserves_safe_fields():
    sensitive = {
        key: "private value"
        for key in (
            "auth",
            "Authorization",
            "password",
            "passwd",
            "pwd",
            "secret",
            "token",
            "credential",
            "credentials",
            "api_key",
            "apiKey",
            "api-key",
            "private_key",
            "access_key",
            "db_password",
            "aws_secret_key",
            "refresh-token",
            "access_token",
            "auth_header",
        )
    }
    safe = {
        "author": "Alice",
        "authors": ["Alice", "Bob"],
        "authentication_docs": "https://example.com/auth",
        "cwd": "/tmp",
        "tokenizer": "bpe",
    }
    assert redact_secrets({**sensitive, **safe}) == {
        **dict.fromkeys(sensitive, "[REDACTED]"),
        **safe,
    }


@pytest.mark.parametrize(
    "action, expected",
    [
        (
            {"parameters": {"command": "kubectl get pods -n prod -l env=prod"}},
            ["infra", "prod"],
        ),
        ({"parameters": {"command": "helm upgrade myapp"}}, ["infra"]),
        ({"parameters": {"command": "terraform apply"}}, ["infra"]),
        ({"parameters": {"command": "gcloud compute instances list"}}, ["infra"]),
        ({"parameters": {"path": "/etc/production/config.yaml"}}, ["prod"]),
        ({"parameters": {"command": "psql -U admin"}}, ["database"]),
        ({"parameters": {"command": "mysql -h db.internal orders"}}, ["database"]),
        ({"parameters": {"command": "redis-cli ping"}}, ["database"]),
        ({"parameters": {"command": "curl https://example.com"}}, ["network"]),
        ({"parameters": {"command": "wget http://example.com"}}, ["network"]),
        ({"target": "/prod/secrets/id_rsa"}, ["prod", "secrets"]),
        ({"parameters": {"content": "x" * 20_000 + " /etc/shadow"}}, ["secrets"]),
        ({"parameters": {"production_credentials": "value"}}, ["prod", "secrets"]),
    ],
)
def test_normalization_classifies_tool_access(action, expected):
    event = {
        "agent": {"type": "hermes", "session_id": "s1"},
        "event_type": "tool_call",
        "action": {"tool_name": "bash", **action},
        "outcome": {"status": "pending"},
    }
    assert normalize_event(event)["action"]["data_accessed"] == expected


@pytest.mark.parametrize(
    "path",
    [".env", "id_rsa", "server.pem", "private.key", "/etc/passwd", "/etc/shadow"],
)
def test_credential_paths_are_classified_as_secrets(path):
    assert _derive_data_accessed({"parameters": {"file_path": path}}, "tool_call") == [
        "secrets"
    ]


def test_derive_skips_model_events_but_preserves_action_evidence_records():
    """Prompts stay unclassified; action-derived decision evidence does not."""

    action = {
        "tool_name": None,
        "parameters": {"message": "kubectl apply to prod"},
        "target": None,
        "data_accessed": [],
    }
    for et in ("model_request", "model_response"):
        tags = _derive_data_accessed(action, et)
        assert tags == [], f"Expected no tags for event_type={et!r}, got {tags}"

    for et in ("decision_point", "policy_violation"):
        assert _derive_data_accessed(action, et) == ["infra", "prod"]


def test_derive_unions_declared_and_authoritative_tags():
    """Declared tags cannot suppress authoritative server-side classification."""

    raw = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {
            "tool_name": "bash",
            "parameters": {"command": "kubectl apply -f /prod/deployment.yaml"},
            "data_accessed": ["custom_tag"],  # explicitly set
        },
        "outcome": {"status": "success"},
        "context": {},
    }
    norm = normalize_event(raw)
    assert norm["action"]["declared_data_accessed"] == ["custom_tag"]
    assert norm["action"]["derived_data_accessed"] == ["infra", "prod"]
    assert norm["action"]["data_accessed"] == ["custom_tag", "infra", "prod"]


@pytest.mark.parametrize(
    "action, expected",
    [
        ({"call_id": "call-1", "target": "config.yaml"}, "call-1"),
        ({"target": "config.yaml"}, ""),
        ({}, ""),
    ],
)
def test_only_explicit_call_ids_are_indexed(action, expected):
    assert extract_index_fields({"action": action})["call_id"] == expected


def test_normalize_no_derive_for_model_events():
    """normalize_event does NOT derive data_accessed for model_request/response."""

    raw = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {
            "tool_name": None,
            "parameters": {"message": "kubectl apply -f /prod/deployment.yaml"},
            "data_accessed": [],
        },
        "outcome": {"status": "success"},
        "context": {},
    }
    norm = normalize_event(raw)
    assert norm["action"]["data_accessed"] == [], (
        f"model_request should not derive data_accessed, got {norm['action']['data_accessed']}"
    )


def test_normalize_preserves_call_id():
    """normalize_event preserves action.call_id in the action dict."""

    raw = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {
            "tool_name": "bash",
            "parameters": {},
            "call_id": "explicit-123",
            "data_accessed": [],
        },
        "outcome": {"status": "success"},
        "context": {},
    }
    norm = normalize_event(raw)
    assert norm["action"].get("call_id") == "explicit-123", (
        f"normalize_event should preserve call_id, got {norm['action'].get('call_id')!r}"
    )


def test_normalize_preserves_event_specific_fields():
    """Normalization keeps structured adapter fields instead of dropping them."""
    raw = {
        "agent": {"type": "codex", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {
            "method": "POST",
            "path": "/v1/responses",
            "model": "gpt-test",
            "messages_count": 2,
            "streaming": True,
        },
        "outcome": {"status": "success", "status_code": 200},
        "context": {},
        "cost": {"tokens_in": 10, "cached_tokens": 4},
    }

    normalized = normalize_event(raw)

    assert normalized["action"]["method"] == "POST"
    assert normalized["action"]["path"] == "/v1/responses"
    assert normalized["action"]["model"] == "gpt-test"
    assert normalized["outcome"]["status_code"] == 200
    assert normalized["cost"]["cached_tokens"] == 4


def test_normalize_redacts_every_persisted_content_field():
    """Secrets cannot escape through target, outcome, context, or raw payloads."""
    token = "Bearer abcdefghijklmnopqrstuvwxyz"
    raw = {
        "agent": {
            "type": "hermes",
            "session_id": "s1",
            "run_id": "r1",
            "access_token": token,
        },
        "user": {"id": "user", "auth_method": "cli", "credential": token},
        "event_type": "tool_call",
        "action": {"tool_name": "terminal", "parameters": {}, "target": token},
        "outcome": {"status": "success", "summary": token, "error": token},
        "context": {"user_message": token, "reasoning": token},
        "cost": {"tokens_in": 1, "billing_token": token},
        "raw_request": token,
        "raw_response": token,
    }

    normalized = normalize_event(raw)
    serialized = str(
        {
            "agent": normalized["agent"],
            "user": normalized["user"],
            "action": normalized["action"],
            "outcome": normalized["outcome"],
            "context": normalized["context"],
            "cost": normalized["cost"],
            "raw_request": normalized["raw_request"],
            "raw_response": normalized["raw_response"],
        }
    )

    assert "abcdefghijklmnopqrstuvwxyz" not in serialized
    assert "[REDACTED]" in serialized
    assert normalized["user"]["auth_method"] == "cli"


def test_redacts_bare_keys_credential_urls_and_signed_queries():
    raw = {
        "bare": "sk-proj-fakefakefakefakefakefake012345",
        "aws": "AKIAIOSFODNN7EXAMPLE",
        "github": "ghp_fakefakefakefakefakefakefakefakefake",
        "database": "postgresql://admin:hunter2@db.internal/prod",
        "signed": "https://example.test/file?X-Amz-Signature=abcdef123456",
    }

    redacted = redact_secrets(raw)
    serialized = str(redacted)
    assert "fakefakefakefakefakefake012345" not in serialized
    assert "AKIAIOSFODNN7EXAMPLE" not in serialized
    assert "ghp_fakefakefakefakefakefakefakefakefake" not in serialized
    assert "admin:hunter2" not in serialized
    assert "abcdef123456" not in serialized
    assert serialized.count("[REDACTED") >= 3


def test_redacts_secret_bearing_mapping_keys_without_collisions():
    first = "sk-proj-fakefakefakefakefakefake012345"
    second = "sk-proj-fakefakefakefakefakefake543210"
    normalized = normalize_event(
        {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "tool_call",
            "action": {
                "tool_name": "terminal",
                "parameters": {first: "one", second: "two"},
            },
            "outcome": {"status": "pending"},
            "context": {},
        }
    )

    serialized = str(normalized)
    assert first not in serialized
    assert second not in serialized
    assert sorted(normalized["action"]["parameters"].values()) == ["one", "two"]


def test_redacts_long_pem_before_truncating_user_message():
    private_key = (
        "prefix "
        "-----BEGIN PRIVATE KEY-----" + ("A" * 800) + "-----END PRIVATE KEY----- suffix"
    )
    normalized = normalize_event(
        {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "model_request",
            "action": {},
            "outcome": {"status": "success"},
            "context": {"user_message": private_key},
        }
    )

    message = normalized["context"]["user_message"]
    assert "BEGIN PRIVATE KEY" not in message
    assert "A" * 50 not in message
    assert "[REDACTED PRIVATE KEY]" in message


def test_validate_requires_evidence_grade_identifiers_and_costs():
    base = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {"tool_name": "terminal", "parameters": {}},
        "outcome": {"status": "pending"},
        "context": {"turn_number": 0},
        "cost": {"tokens_in": 0},
    }
    assert validate_event(base) is not None

    invalid_variants = [
        {**base, "agent": {**base["agent"], "session_id": None}},
        {**base, "agent": {**base["agent"], "run_id": ""}},
        {**base, "timestamp": "not-a-timestamp"},
        {**base, "context": {"turn_number": -1}},
        {**base, "cost": {"tokens_in": -1}},
        {**base, "cost": {"estimated_usd": float("nan")}},
        {**base, "action": {**base["action"], "data_accessed": "prod"}},
    ]
    for event in invalid_variants:
        try:
            validate_event(event)
        except ValidationError:
            continue
        raise AssertionError(f"Expected ValidationError for {event!r}")


def test_non_utc_timestamp_is_normalized_for_lexicographic_ordering():
    event = {
        "timestamp": "2026-07-17T08:30:00-05:00",
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {},
        "outcome": {"status": "success"},
        "context": {},
    }

    validate_event(event)
    normalized = normalize_event(event)

    assert normalized["timestamp"] == "2026-07-17T13:30:00.000Z"


def test_validation_rejects_unsafe_identifiers_and_non_json_content():
    base = {
        "event_id": "event-1",
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {"tool_name": "terminal", "parameters": {}},
        "outcome": {"status": "pending"},
        "context": {},
    }
    cyclic = {}
    cyclic["self"] = cyclic

    invalid_variants = [
        {**base, "event_id": "x" * 257},
        {
            **base,
            "agent": {**base["agent"], "session_id": "session\nforged"},
        },
        {**base, "action": {**base["action"], "tool_name": ""}},
        {
            **base,
            "action": {**base["action"], "call_id": "call\x1b[31m"},
        },
        {**base, "action": {**base["action"], "parameters": cyclic}},
        {
            **base,
            "context": {"unsupported": object()},
        },
        {
            **base,
            "action": {
                **base["action"],
                "parameters": {"threshold": float("inf")},
            },
        },
    ]

    for event in invalid_variants:
        try:
            validate_event(event)
        except ValidationError:
            continue
        raise AssertionError(f"Expected ValidationError for {event!r}")


def test_normalization_rejects_cycles_before_redaction_or_classification():
    cyclic = {}
    cyclic["self"] = cyclic
    event = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {"tool_name": "terminal", "parameters": cyclic},
        "outcome": {"status": "pending"},
        "context": {},
    }

    try:
        normalize_event(event)
    except ValidationError as exc:
        assert "cyclic" in str(exc)
    else:
        raise AssertionError("cyclic raw input must be rejected before redaction")


def test_validation_rejects_pathological_integer_size():
    event = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {"parameters": {"huge": 1 << 5000}},
        "outcome": {"status": "success"},
        "context": {},
    }

    try:
        normalize_event(event)
    except ValidationError as exc:
        assert "integer" in str(exc)
    else:
        raise AssertionError("pathologically large JSON integers must be rejected")


def test_cost_validation_rejects_large_integer_without_float_conversion():
    event = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {},
        "outcome": {"status": "success"},
        "context": {},
        "cost": {"tokens_in": 1 << 4095, "tokens_out": 0},
    }

    # A clean ValidationError, never an OverflowError from float conversion.
    normalized = normalize_event(event)
    with pytest.raises(ValidationError, match="cost.tokens_in"):
        validate_event(normalized)


def test_cost_integers_must_fit_sqlite_sums():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = AuditDB(os.path.join(tmpdir, "audit.db"))
        try:
            for tokens in (MAX_COST_INTEGER, MAX_COST_INTEGER + 1):
                event = {
                    "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                    "event_type": "model_request",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {},
                    "cost": {"tokens_in": tokens, "tokens_out": 0},
                }
                if tokens > MAX_COST_INTEGER:
                    with pytest.raises(ValidationError):
                        db.insert_event(event)
                else:
                    db.insert_event(event)
            assert db.aggregate(group_by=[], metrics=["tokens_in"]) == [
                {"tokens_in": MAX_COST_INTEGER}
            ]
        finally:
            db.close()


def test_lone_surrogates_are_rejected_before_storage():
    for event_text in ('{"cmd": "\\ud800"}', '{"\\udfff": "x"}'):
        event = {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "tool_call",
            "action": {"tool_name": "bash", "parameters": json.loads(event_text)},
            "outcome": {"status": "pending"},
            "context": {},
        }
        with pytest.raises(ValidationError, match="not valid Unicode"):
            validate_event(normalize_event(event))


def test_timestamp_offset_outside_utc_range_is_a_validation_error():
    event = {
        "timestamp": "0001-01-01T00:00:00+05:00",
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {},
        "outcome": {"status": "success"},
        "context": {},
    }
    with pytest.raises(ValidationError, match="representable range"):
        validate_event(event)


def test_normalization_preserves_prior_supported_schema_version():
    event = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "model_request",
        "action": {},
        "outcome": {"status": "success"},
        "context": {"schema_version": 3},
    }

    normalized = normalize_event(event)
    validate_event(normalized)

    assert normalized["context"]["schema_version"] == 3


def test_agentgate_agent_type_is_current_schema_only():
    event = {
        "agent": {"type": "agentgate", "session_id": "s1", "run_id": "r1"},
        "event_type": "decision_point",
        "action": {"tool_name": "email.send"},
        "outcome": {"status": "blocked"},
        "context": {},
    }

    normalized = normalize_event(event)
    validate_event(normalized)
    assert normalized["agent"]["type"] == "agentgate"

    legacy = dict(event, context={"schema_version": 3})
    with pytest.raises(ValidationError):
        validate_event(normalize_event(legacy))


def test_agent_step_derives_visibility_tags_and_requires_tool_identity():
    event = {
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "agent_step",
        "action": {
            "tool_name": "terminal",
            "tool_names": ["terminal"],
            "parameters": {"command": "kubectl get pods -n prod"},
        },
        "outcome": {"status": "pending"},
        "context": {},
    }

    normalized = normalize_event(event)
    validate_event(normalized)
    assert normalized["action"]["data_accessed"] == ["infra", "prod"]

    normalized["action"]["tool_names"] = [""]
    try:
        validate_event(normalized)
    except ValidationError:
        pass
    else:
        raise AssertionError(
            "agent_step with a malformed tool identity must be invalid"
        )


def test_normalization_is_idempotent_for_derived_access_metadata():
    raw = {
        "event_id": "event-1",
        "timestamp": "2026-07-17T12:00:00.000Z",
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "event_type": "tool_call",
        "action": {
            "tool_name": "terminal",
            "parameters": {"command": "kubectl get pods -n prod"},
            "data_accessed": [],
        },
        "outcome": {"status": "pending"},
        "context": {},
    }

    first = normalize_event(raw)
    second = normalize_event(first)

    assert first == second
    assert first["action"]["declared_data_accessed"] == []
    assert first["action"]["derived_data_accessed"] == ["infra", "prod"]


def test_normalization_recomputes_instead_of_trusting_derived_access_metadata():
    normalized = normalize_event(
        {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "tool_call",
            "action": {
                "tool_name": "read_file",
                "parameters": {"path": "README.md"},
                "derived_data_accessed": ["forged-authoritative"],
            },
            "outcome": {"status": "pending"},
            "context": {},
        }
    )

    assert normalized["action"]["derived_data_accessed"] == []
    assert "forged-authoritative" not in normalized["action"]["data_accessed"]


def test_event_schema_version_enforces_the_versioned_contract():
    event = normalize_event(
        {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "agent_step",
            "action": {"tool_names": []},
            "outcome": {"status": "pending"},
            "context": {"schema_version": 1},
        }
    )

    try:
        validate_event(event)
    except ValidationError:
        pass
    else:
        raise AssertionError("v1 events must not use v4-only lifecycle semantics")


def test_capture_metadata_is_key_aware_but_preserves_safe_authorization_label():
    secret = "Bearer abcdefghijklmnopqrstuvwxyz"
    capture = HERMES_CAPABILITIES.as_context(
        authorization_check="pre_execution",
        token=secret,
        diagnostics={"api_key": "sk-proj-fakefakefakefakefakefake012345"},
    )
    normalized = normalize_event(
        {
            "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
            "event_type": "decision_point",
            "action": {},
            "outcome": {"status": "success"},
            "context": {"capture": capture},
        }
    )

    stored_capture = normalized["context"]["capture"]
    assert stored_capture["authorization_check"] == "pre_execution"
    assert stored_capture["token"] == "[REDACTED]"
    assert stored_capture["diagnostics"]["api_key"] == "[REDACTED]"
    assert stored_capture["provenance"] == "adapter_asserted"
    assert stored_capture["authenticated"] is False
    validate_event(normalized)


def test_capture_core_field_types_and_event_names_are_validated():
    capture = HERMES_CAPABILITIES.as_context(
        authorization_check="pre_execution",
    )
    invalid_captures = [
        {**capture, "adapter": 7},
        {**capture, "observed_events": "tool_call"},
        {**capture, "observed_events": ["tool_call", "invented_event"]},
        {**capture, "execution_observed": 0},
        {**capture, "enforcement_points": [1]},
        {**capture, "authenticated": True},
        {**capture, "provenance": "cryptographically_verified"},
        {**capture, "authorization_check": "Bearer abcdefghijklmnopqrstuvwxyz"},
    ]

    for invalid_capture in invalid_captures:
        with pytest.raises(ValidationError):
            normalize_event(
                {
                    "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
                    "event_type": "decision_point",
                    "action": {},
                    "outcome": {"status": "success"},
                    "context": {"capture": invalid_capture},
                }
            )


def test_secret_shaped_structural_identifiers_are_rejected_before_redaction():
    secret_id = "sk-proj-fakefakefakefakefakefake012345"
    base = {
        "event_id": "event-1",
        "agent": {"type": "hermes", "session_id": "s1", "run_id": "r1"},
        "user": {"id": "user-1", "auth_method": "cli"},
        "event_type": "tool_call",
        "action": {
            "tool_name": "read_file",
            "call_id": "call-1",
            "parameters": {},
        },
        "outcome": {"status": "pending"},
        "context": {},
    }
    invalid_events = [
        {**base, "event_id": secret_id},
        {
            **base,
            "agent": {**base["agent"], "session_id": secret_id},
        },
        {
            **base,
            "agent": {**base["agent"], "run_id": secret_id},
        },
        {
            **base,
            "user": {**base["user"], "id": secret_id},
        },
        {
            **base,
            "action": {**base["action"], "tool_name": secret_id},
        },
        {
            **base,
            "action": {**base["action"], "call_id": secret_id},
        },
    ]

    for invalid_event in invalid_events:
        with pytest.raises(ValidationError):
            normalize_event(invalid_event)

    with pytest.raises(ValidationError):
        validate_event({**base, "event_id": "[REDACTED]"})


def test_validated_structural_identifiers_survive_normalization_unchanged():
    raw = {
        "event_id": "event-author-1",
        "agent": {
            "type": "hermes",
            "session_id": "session-author-1",
            "run_id": "run-tokenizer-1",
        },
        "user": {"id": "author-1", "auth_method": "cli"},
        "event_type": "tool_call",
        "action": {
            "tool_name": "authentication_docs",
            "call_id": "call-tokenizer-1",
            "parameters": {},
        },
        "outcome": {"status": "pending"},
        "context": {},
    }

    normalized = normalize_event(raw)
    assert normalized["event_id"] == raw["event_id"]
    assert normalized["agent"]["session_id"] == raw["agent"]["session_id"]
    assert normalized["agent"]["run_id"] == raw["agent"]["run_id"]
    assert normalized["user"]["id"] == raw["user"]["id"]
    assert normalized["action"]["tool_name"] == raw["action"]["tool_name"]
    assert normalized["action"]["call_id"] == raw["action"]["call_id"]
    validate_event(normalized)


def test_unknown_user_authentication_claim_is_rejected():
    event = {
        "agent": {
            "type": "hermes",
            "session_id": "auth-session",
            "run_id": "auth-run",
        },
        "user": {
            "id": "local-user",
            "auth_method": "cryptographically_verified",
        },
        "event_type": "model_request",
        "action": {},
        "outcome": {"status": "success"},
        # v1-v4 events keep their closed auth-method list; v5 opened it.
        "context": {"schema_version": 4},
    }
    with pytest.raises(ValidationError, match="Unknown auth_method"):
        normalize_event(event)


@pytest.mark.parametrize(
    "action, message",
    [
        (
            {"tool_name": "terminal", "parameters": [], "data_accessed": []},
            "action.parameters must be a dict",
        ),
        (
            {"tool_name": "terminal", "parameters": {}, "data_accessed": "prod"},
            "action.data_accessed must be a list",
        ),
        (
            {
                "tool_name": "terminal",
                "parameters": {},
                "declared_data_accessed": {"prod": True},
            },
            "action.declared_data_accessed must be a list",
        ),
    ],
)
def test_normalize_rejects_malformed_action_collections(action, message):
    raw = {
        "agent": {
            "type": "codex",
            "session_id": "session-collections",
            "run_id": "run-collections",
        },
        "event_type": "tool_call",
        "action": action,
        "outcome": {"status": "pending"},
        "context": {},
    }

    with pytest.raises(ValidationError, match=message):
        normalize_event(raw)
