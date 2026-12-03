"""HTTP proxy routing, forwarding, and failure recovery."""

import gzip
import io
import socket
from email.message import Message

import httpx
import pytest

from panoptes._forward import (
    Forwarder,
    ForwardReport,
    Outbound,
    UpstreamTarget,
    check_content_encoding,
    default_outbound_headers,
    filter_hop_by_hop,
    upstream_client,
)
from panoptes._request import merge_headers, read_body, route
from panoptes.db import AuditDB
from panoptes.hooks import ProxyHooks
from panoptes.providers.anthropic import (
    AnthropicProvider,
)
from panoptes.proxy import (
    NoUpstreamError,
    ProxyServer,
    RequestBodyTooLarge,
    RequestFramingError,
    ResponseInspectionError,
    UpstreamBodyTooLarge,
)

from fake_upstream import BODY


class _CountingHooks(ProxyHooks):
    def __init__(self) -> None:
        self.before: list = []
        self.after: list = []

    def before_forward(self, exchange):
        self.before.append(exchange)

    def after_exchange(self, exchange):
        self.after.append(exchange)


class _Proxy:
    """A running proxy. ``recorded()`` stops it, so every write has landed."""

    def __init__(self, db_path, hooks=None) -> None:
        self.db_path = db_path
        self.server = ProxyServer(port=0, db_path=str(db_path), hooks=hooks)
        self.url = f"http://127.0.0.1:{self.server.start()}"

    def recorded(self, event_type=None) -> list[dict]:
        self.server.stop()
        db = AuditDB.open_readonly(str(self.db_path))
        try:
            events = list(db.iter_events())
        finally:
            db.close()
        return [e for e in events if event_type in (None, e["event_type"])]


@pytest.fixture
def proxy(tmp_path, upstream):
    """Start a proxy against the fake upstream; hooks are optional."""
    started: list[_Proxy] = []

    def start(hooks=None) -> _Proxy:
        started.append(_Proxy(tmp_path / f"audit-{len(started)}.db", hooks))
        return started[-1]

    yield start
    for running in started:
        running.server.stop()


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_request_body_framing_and_size_are_strict():
    def read(headers, body=b""):
        return read_body(headers, io.BytesIO(body), limit=4)

    duplicate = Message()
    duplicate.add_header("Content-Length", "1")
    duplicate.add_header("Content-Length", "1")
    with pytest.raises(RequestFramingError, match="Multiple"):
        read(duplicate, b"x")

    chunked = Message()
    chunked.add_header("Transfer-Encoding", "chunked")
    with pytest.raises(RequestFramingError, match="not supported"):
        read(chunked, b"1\r\nx\r\n0\r\n\r\n")

    oversized = Message()
    oversized.add_header("Content-Length", "5")
    with pytest.raises(RequestBodyTooLarge):
        read(oversized, b"12345")

    incomplete = Message()
    incomplete.add_header("Content-Length", "4")
    with pytest.raises(RequestFramingError, match="ended before"):
        read(incomplete, b"12")


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "proxy.local"])
def test_proxy_rejects_non_loopback_bind_without_explicit_opt_in(host):
    with pytest.raises(ValueError, match="Refusing non-loopback"):
        ProxyServer(host=host, port=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"client_socket_timeout_seconds": 0},
        {"max_concurrent_requests": 0},
        {"max_tool_events_per_exchange": 0},
    ],
)
def test_proxy_rejects_nonpositive_resource_limits(kwargs):
    with pytest.raises(ValueError, match="must be positive"):
        ProxyServer(port=0, **kwargs)


def test_proxy_start_failure_releases_partial_resources(monkeypatch):
    def _fail_server(*args, **kwargs):
        raise OSError("bind failed")

    monkeypatch.setattr("panoptes.proxy.BoundedThreadingHTTPServer", _fail_server)
    server = ProxyServer(port=0)

    with pytest.raises(OSError, match="bind failed"):
        server.start()

    assert server._server is None
    assert server._thread is None
    assert server._http_client is None
    assert server._db is None
    assert server._tmp_db_path is None
    assert server.writer is None


def test_upstream_client_ignores_proxy_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    client = upstream_client(5.0)
    try:
        assert client.trust_env is False
    finally:
        client.close()


def test_proxy_does_not_forward_internal_identity_headers():
    forwarded = default_outbound_headers(
        {
            "Host": "localhost",
            "Authorization": "Bearer upstream-token",
            "X-Panoptes-Agent": "codex",
            "x-panoptes-session": "session-1",
        }
    )

    assert forwarded["Authorization"] == "Bearer upstream-token"
    assert not any(key.lower().startswith("x-panoptes-") for key in forwarded)


@pytest.fixture
def default_upstreams(monkeypatch):
    """Route to each provider's public API, whatever the shell exports."""
    for provider in ("ANTHROPIC", "OPENAI", "GEMINI"):
        monkeypatch.delenv(f"PANOPTES_UPSTREAM_{provider}", raising=False)


def test_reverse_proxy_routing(default_upstreams):
    """Origin-form paths route to the provider that owns them."""
    target, name = route("/v1/messages", {})
    assert (target.scheme, target.host, target.port) == (
        "https",
        "api.anthropic.com",
        443,
    )
    assert name == "anthropic"

    target, _ = route("/v1/messages?beta=true", {})
    assert target.host == "api.anthropic.com"

    assert route("/v1/chat/completions", {})[0].host == "api.openai.com"
    assert route("/v1/models", {})[0].host == "api.openai.com"
    for path in (
        "/v1beta/models/gemini-pro:generateContent",
        "/v1beta/models/gemini-pro:streamGenerateContent",
    ):
        assert "googleapis" in route(path, {})[0].host

    # Absolute-form targets are never accepted by the reverse proxy.
    with pytest.raises(ValueError, match="Absolute-form"):
        route("http://api.openai.com/v1/chat/completions", {})


def test_reverse_proxy_no_upstream_raises():
    """Unmatched provider paths are rejected."""
    with pytest.raises(NoUpstreamError):
        route("/unknown/endpoint", {})


def test_proxy_errors_and_request_logs_do_not_expose_query_secrets(proxy, caplog):
    caplog.set_level("INFO", logger="panoptes")
    running = proxy()

    response = httpx.post(
        f"{running.url}/unknown/endpoint?key=gemini-secret", json={}, timeout=10
    )
    running.server.stop()  # every log line is written

    assert response.status_code == 502
    assert "gemini-secret" not in response.text
    assert "gemini-secret" not in caplog.text
    assert "/unknown/endpoint" in caplog.text


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_an_uninspectable_response_is_delivered_and_recorded_as_incomplete(
    proxy, upstream, stream
):
    malformed = b'data: {"choices": []}\n\ndata: {not-json}\n\n'
    upstream.mode = "raw"
    upstream.raw = (200, [("Content-Type", "text/event-stream")], malformed)
    running = proxy()

    response = httpx.post(
        f"{running.url}/v1/chat/completions",
        json={"model": "gpt-test", "messages": [], "stream": stream},
        timeout=10,
    )

    # Panoptes records what it could not read; it does not withhold the reply.
    assert response.status_code == 200
    assert response.content == malformed
    [recorded] = running.recorded("model_response")
    assert recorded["outcome"]["status"] == "error"
    assert recorded["context"]["capture"]["inspection_status"] == "incomplete"


class _Sink:
    """A client connection that keeps what a stream relayed to it."""

    def __init__(self) -> None:
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = bytearray()

    def start_stream(self, status, headers):
        self.status, self.headers = status, dict(headers)

    def write_stream(self, chunk):
        self.body.extend(chunk)

    def flush_stream(self):
        pass


_TARGET = UpstreamTarget("https", "api.openai.com", 443)


_OUTBOUND = Outbound({}, "/v1/responses")


def _forwarder(make_response, *, buffered=1024, audit=1024) -> Forwarder:
    """A Forwarder whose upstream answers every request with make_response()."""
    transport = httpx.MockTransport(lambda request: make_response())
    return Forwarder(
        httpx.Client(transport=transport),
        max_buffered_response_bytes=buffered,
        max_audit_stream_bytes=audit,
    )


def test_buffered_and_stream_audit_bodies_are_bounded():
    def chunked():
        return httpx.Response(200, content=iter([b"abc", b"def"]))

    with pytest.raises(UpstreamBodyTooLarge):
        _forwarder(chunked, buffered=5).buffered(
            "POST", _TARGET, _OUTBOUND, b"{}", ForwardReport()
        )

    sink = _Sink()
    reply = _forwarder(chunked, audit=4).stream(
        "POST", _TARGET, _OUTBOUND, b"{}", ForwardReport(), sink, drain_seconds=0
    )
    assert (reply.status, reply.body, reply.truncated) == (200, b"abcd", True)
    assert bytes(sink.body) == b"abcdef"  # the client still gets every byte


def test_connection_nominated_headers_are_removed():
    filtered = filter_hop_by_hop(
        {
            "Connection": "X-Internal, Keep-Alive",
            "X-Internal": "must-not-cross",
            "Keep-Alive": "timeout=5",
            "Content-Type": "application/json",
        }
    )
    assert filtered == {"Content-Type": "application/json"}


def test_relayed_headers_describe_the_decoded_body():
    def gzipped():
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            content=gzip.compress(b"{}"),
        )

    def framing(headers):
        return {key.lower() for key in headers} & {"content-encoding", "content-length"}

    reply = _forwarder(gzipped).buffered(
        "POST", _TARGET, _OUTBOUND, b"{}", ForwardReport()
    )
    assert reply.body == b"{}"
    assert framing(reply.headers) == set()

    sink = _Sink()
    reply = _forwarder(gzipped).stream(
        "POST", _TARGET, _OUTBOUND, b"{}", ForwardReport(), sink, drain_seconds=0
    )
    assert bytes(sink.body) == b"{}"
    assert framing(sink.headers) == framing(reply.headers) == set()


def test_proxy_rejects_duplicate_request_object_keys_before_forwarding(proxy, upstream):
    running = proxy()

    response = httpx.post(
        f"{running.url}/v1/responses",
        content=b'{"model":"gpt-safe","model":"gpt-confused","input":"hello"}',
        headers={"Content-Type": "application/json"},
        timeout=10,
    )

    assert response.status_code == 400
    assert "unambiguous" in response.json()["error"]
    assert upstream.requests == []


def test_buffered_proxy_rejects_duplicate_response_keys_before_delivery(
    proxy, upstream
):
    ambiguous = (
        b'{"object":"response","output":[],'
        b'"output":[{"type":"function_call","name":"hidden",'
        b'"arguments":"{}"}]}'
    )
    upstream.mode = "raw"
    upstream.raw = (200, [("Content-Type", "application/json")], ambiguous)
    running = proxy()

    response = httpx.post(
        f"{running.url}/v1/responses",
        json={"model": "gpt-test", "input": "hello"},
        timeout=10,
    )

    assert response.status_code == 502
    assert response.headers["x-panoptes-inspection-blocked"] == "true"
    assert response.content != ambiguous
    [recorded] = running.recorded("model_response")
    assert recorded["outcome"]["status"] == "blocked"
    assert recorded["context"]["capture"]["response_delivered"] is False


def test_upstream_client_never_stores_cookies():
    """One client serves every session, so it must not replay Set-Cookie."""
    import httpx

    client = upstream_client(5.0)
    try:
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx.Response(
            200, headers={"set-cookie": "sess=SECRET; Path=/"}, request=request
        )
        client.cookies.extract_cookies(response)
        assert len(client.cookies.jar) == 0
    finally:
        client.close()


def test_undecodable_upstream_content_encoding_is_refused():
    check_content_encoding(httpx.Headers({"Content-Encoding": "gzip"}))
    check_content_encoding(httpx.Headers())
    for coding in ("br", "zstd", "gzip, br"):
        with pytest.raises(ResponseInspectionError):
            check_content_encoding(httpx.Headers({"Content-Encoding": coding}))


def test_repeated_request_headers_are_combined():
    merged = merge_headers(
        [
            ("anthropic-beta", "beta-one"),
            ("Anthropic-Beta", "beta-two"),
            ("Cookie", "a=1"),
            ("cookie", "b=2"),
        ]
    )
    assert merged == {"anthropic-beta": "beta-one, beta-two", "Cookie": "a=1; b=2"}


def test_thread_start_failure_rolls_back_resources_and_can_restart(monkeypatch):
    import threading

    server = ProxyServer(port=0)
    with monkeypatch.context() as patch:

        def fail_start(thread):
            raise RuntimeError("thread launch failed")

        patch.setattr(threading.Thread, "start", fail_start)
        with pytest.raises(RuntimeError, match="thread launch failed"):
            server.start()
    assert server._server is None
    assert server._thread is None
    assert server._http_client is None
    assert server._db is None
    assert server._tmp_db_path is None
    assert server.writer is None
    try:
        assert server.start() > 0
    finally:
        server.stop()


@pytest.mark.parametrize("hooked", [False, True], ids=["observed", "hooked"])
def test_a_request_whose_events_cannot_be_built_is_refused(
    proxy, upstream, monkeypatch, hooked
):
    def broken_fingerprint(self, body):
        raise RuntimeError("fingerprint bug")

    monkeypatch.setattr(AnthropicProvider, "request_fingerprint", broken_fingerprint)
    hooks = _CountingHooks() if hooked else None
    running = proxy(hooks)

    response = httpx.post(f"{running.url}/v1/messages", json=BODY, timeout=10)

    # Forwarding it would leave the exchange unrecorded.
    assert response.status_code == 500
    assert response.json() == {"error": "The request could not be recorded"}
    assert upstream.requests == []
    if hooks is not None:
        assert hooks.before == hooks.after == []


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_an_unreachable_upstream_is_recorded_the_same_way_in_both_paths(
    proxy, monkeypatch, stream
):
    monkeypatch.setenv(
        "PANOPTES_UPSTREAM_ANTHROPIC", f"http://127.0.0.1:{_unused_port()}"
    )
    running = proxy()

    response = httpx.post(
        f"{running.url}/v1/messages",
        json=dict(BODY, stream=stream),
        timeout=10,
    )

    assert response.status_code == 502
    assert response.json() == {"error": "Bad Gateway"}
    [recorded] = running.recorded("model_response")
    assert recorded["action"]["status_code"] == 502
    assert recorded["outcome"]["status"] == "error"
    assert recorded["outcome"]["summary"] == "Server error HTTP 502"
    # The gateway error is what happened, not an inspection limit.
    assert "inspection_status" not in recorded["context"]["capture"]


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_response_events_that_fail_to_build_leave_an_incomplete_record(
    proxy, upstream, monkeypatch, stream
):
    def broken_extraction(self, resp_body, *, path=None):
        raise RuntimeError("provider extraction exploded")

    monkeypatch.setattr(AnthropicProvider, "extract_tool_calls", broken_extraction)
    upstream.mode = "stream" if stream else "json"
    running = proxy()

    response = httpx.post(
        f"{running.url}/v1/messages",
        json=dict(BODY, stream=stream),
        timeout=10,
    )

    assert response.status_code == 200  # delivered: Panoptes only observes
    [recorded] = running.recorded("model_response")
    assert recorded["outcome"]["status"] == "error"
    assert "Response event construction failed" in recorded["outcome"]["summary"]
    assert recorded["context"]["capture"]["inspection_status"] == "incomplete"


@pytest.mark.parametrize("hooked", [False, True], ids=["observed", "hooked"])
def test_a_parser_that_breaks_leaves_an_incomplete_record(
    proxy, upstream, monkeypatch, hooked
):
    def broken_reassembly(self, raw, *, path=None, require_terminal=False):
        raise RuntimeError("stream reassembly exploded")

    monkeypatch.setattr(AnthropicProvider, "reassemble_sse", broken_reassembly)
    upstream.mode = "stream"
    running = proxy(_CountingHooks() if hooked else None)

    response = httpx.post(
        f"{running.url}/v1/messages",
        json=dict(BODY, stream=True),
        timeout=10,
    )

    assert response.status_code == 200  # already relayed
    [recorded] = running.recorded("model_response")
    assert recorded["context"]["capture"]["inspection_status"] == "incomplete"
    assert "stream reassembly exploded" in recorded["outcome"]["summary"]
