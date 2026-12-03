"""Finding exchanges that have a request record and no response record."""

import json

import httpx
import pytest

from panoptes.cli import main
from panoptes.db import AuditDB
from panoptes.hooks import ProxyHooks, Reject
from panoptes.proxy import ProxyServer

from fake_upstream import BODY, FakeUpstream

LATER = "9999-01-01T00:00:00.000Z"


class LosesResponses:
    """A real AuditDB whose response writes fail, as a crash would leave it."""

    def __init__(self, path):
        self.db = AuditDB(str(path))

    def insert_events(self, events):
        if any(e["event_type"] == "model_response" for e in events):
            raise OSError("disk unavailable")
        return self.db.insert_events(events)


class RejectAll(ProxyHooks):
    def before_forward(self, exchange):
        return Reject(403, reason="denied")


def send(store_or_path, hooks=None, *, stream=False):
    kwargs = (
        {"db_path": str(store_or_path)}
        if not isinstance(store_or_path, LosesResponses)
        else {"db": store_or_path}
    )
    server = ProxyServer(port=0, hooks=hooks, **kwargs)
    try:
        port = server.start()
        httpx.post(
            f"http://127.0.0.1:{port}/v1/messages", json=dict(BODY, stream=stream)
        )
    finally:
        server.stop()


@pytest.fixture(scope="module")
def audit(tmp_path_factory):
    """Two finished exchanges, one refused, and two without a response."""
    path = tmp_path_factory.mktemp("unfinished") / "audit.db"
    upstream = FakeUpstream()
    try:
        with pytest.MonkeyPatch.context() as env:
            env.setenv(
                "PANOPTES_UPSTREAM_ANTHROPIC", f"http://127.0.0.1:{upstream.port}"
            )
            send(path)
            send(path, stream=True)
            send(path, RejectAll())
            lossy = LosesResponses(path)
            try:
                send(lossy)
                send(lossy, stream=True)
            finally:
                lossy.db.close()
    finally:
        upstream.close()
    return path


def test_only_exchanges_without_a_response_are_unfinished(audit):
    db = AuditDB.open_readonly(str(audit))
    try:
        requests = list(db.iter_events(event_type="model_request"))
        found = db.unfinished_exchanges(before=LATER)
    finally:
        db.close()

    assert len(requests) == 5
    assert found["matching_count"] == 2
    lost = [e["attributes"]["exchange_id"] for e in requests[-2:]]
    # Newest first, as every bounded read is.
    assert [e["attributes"]["exchange_id"] for e in found["events"]] == lost[::-1]


def test_recent_exchanges_are_left_out(audit):
    db = AuditDB.open_readonly(str(audit))
    try:
        found = db.unfinished_exchanges(before="2000-01-01T00:00:00.000Z")
    finally:
        db.close()
    assert found == {"matching_count": 0, "events": []}


def test_the_selection_is_bounded_and_says_so(audit):
    db = AuditDB.open_readonly(str(audit))
    try:
        found = db.unfinished_exchanges(before=LATER, limit=1)
    finally:
        db.close()
    assert found["matching_count"] == 2 and len(found["events"]) == 1


def test_cli_lists_unfinished_exchanges_with_counts(audit, capsys):
    main(["unfinished", "--db-path", str(audit), "--older-than", "0"])
    out = capsys.readouterr().out
    assert "2 of 2 exchanges" in out
    assert out.count("model_request") == 2

    main(["unfinished", "--db-path", str(audit), "--older-than", "0", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (report["selected_count"], report["matching_count"]) == (2, 2)
    assert report["partial"] is False


def test_cli_never_creates_a_database(tmp_path, capsys):
    missing = tmp_path / "missing.db"
    with pytest.raises(SystemExit) as exc:
        main(["unfinished", "--db-path", str(missing)])
    assert exc.value.code == 2 and not missing.exists()
