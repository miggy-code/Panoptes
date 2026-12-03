"""Public import paths used by embedders and the installed Hermes plugin."""

from importlib import import_module

import panoptes


def test_public_imports():
    modules = {
        "schema": {
            "ValidationError",
            "IdentifierRewriteError",
            "validate_identifier",
            "validate_event",
            "normalize_event",
            "ALLOWED_OUTCOME_STATUSES",
            "redact_secrets",
            "SCHEMA_VERSION",
            "KNOWN_AGENT_TYPES",
        },
        "db": {
            "AuditDB",
            "NotAnAuditDatabaseError",
            "EventConflictError",
            "ChainIntegrityError",
            "UnsupportedSchemaVersionError",
        },
        "proxy": {"ProxyServer", "Upstream"},
        "hooks": {
            "Exchange",
            "Identity",
            "OutboundHeaders",
            "ProxyHooks",
            "Reject",
            "Upstream",
            "User",
        },
        "pricing": {"PricingTable"},
        "hermes_plugin": {"AuditPlugin", "get_plugin"},
        "hermes_hooks": {"register"},
    }
    for module, names in modules.items():
        exported = vars(import_module(f"panoptes.{module}"))
        assert names <= exported.keys(), (module, names - exported.keys())

    public = (
        modules["db"]
        | (modules["schema"] - {"ALLOWED_OUTCOME_STATUSES"})
        | {
            "CaptureCapabilities",
            "HERMES_CAPABILITIES",
            "PROXY_CAPABILITIES",
            "__version__",
        }
    )
    assert public <= set(panoptes.__all__)
    for name in public:
        assert hasattr(panoptes, name)
