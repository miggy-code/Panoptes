"""Short message hashes that join proxy records to Hermes reports.

The proxy records them on a Chat Completions ``model_request``, and the Hermes
plugin records them for ``pre_api_request``. Both must hash the same way, so
the code lives here once. The Hermes installer copies this file beside
``hermes_hooks.py``, so it imports only the standard library.
"""

import hashlib
import json
from collections.abc import Iterable

_UNHASHED_ROLES = ("system", "developer")


def message_hashes(messages: Iterable[object]) -> list[str]:
    """The first 16 hex digits of each conversation message's SHA-256.

    System and developer messages are left out: a host may rewrite them on
    each turn, so they do not identify the conversation.
    """
    return [
        hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
        for m in messages
        if isinstance(m, dict) and m.get("role") not in _UNHASHED_ROLES
    ]
