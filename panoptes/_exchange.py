"""One proxied exchange, from the client's request to its settlement.

``serve`` reads and routes a request and builds its request events. A
``ProxyExchange`` then takes it through the rest: admit, forward, inspect,
record, deliver, settle. Whether hooks take part is the ``Lifecycle`` that the
server chose once at start. Private to the proxy.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import time
from collections.abc import Callable, Mapping
from email.message import Message
from typing import Any, Protocol

from panoptes._events import (
    AmbiguousResponseError,
    AuditEventWriter,
    AuditWriteError,
    ExchangeContext,
    ResponseInspectionError,
    ResponseUsage,
    _mark_inspection_failure,
    _parse_provider_response,
)
from panoptes._forward import (
    Forwarder,
    ForwardReport,
    Outbound,
    StreamSink,
    UpstreamBodyTooLarge,
    UpstreamReply,
    default_outbound_headers,
)
from panoptes._request import (
    ProxyRequest,
    ProxyRequestError,
    read_request,
    strip_query_credentials,
)
from panoptes.hooks import Upstream
from panoptes.providers.base import SSEParseError
from panoptes.schema import ValidationError

log = logging.getLogger("panoptes")

_WITHHELD_AMBIGUOUS = (
    "Upstream response denied because it could not be safely inspected"
)
_WITHHELD_INVALID = "Upstream response denied because its audit events were invalid"
_INVALID_AFTER_DELIVERY = (
    "Pass-through response produced invalid audit events after delivery"
)
_STREAM_NOT_INSPECTED = (
    "Audit capture limit reached during pass-through streaming; "
    "response was not fully inspected"
)


class ClientConnection(StreamSink, Protocol):
    """The client end of one exchange. ``ProxyHandler`` implements it."""

    path: str
    headers: Message
    rfile: io.BufferedIOBase

    def send_reply(self, status: int, headers: Mapping[str, str], body: bytes) -> None:
        """Send a whole reply; the length header is the connection's to set."""

    def end_stream(self) -> None:
        """Half-close after a stream, so the client sees its end now."""


class Lifecycle(Protocol):
    """How one exchange is admitted and settled.

    The server picks one kind when it starts: ``ObservedLifecycle`` without
    hooks, ``HookedLifecycle`` with them. Each exchange gets a fresh instance.
    """

    records_identity_source: bool  # events say whether a hook set the identity
    drain_seconds: float  # how long to keep reading after the client leaves

    def admit(self, exchange: ProxyExchange) -> Outbound | None:
        """What to forward, or None when the client has already been answered."""

    def note_response(
        self,
        exchange: ProxyExchange,
        recorded: list[dict],
        usage: ResponseUsage,
        *,
        complete: bool,
    ) -> None:
        """Learn how the response ended, once per relayed exchange.

        ``recorded`` holds only the response events that were stored.
        ``usage`` is what the provider reported, whether or not it was
        stored. ``complete`` means the whole body was read and inspected.
        """

    def finish(self, exchange: ProxyExchange) -> None:
        """Settle the exchange, however it ended."""


class ObservedLifecycle:
    """No hooks: record the request intent if storage allows, then forward.

    A storage outage is logged; it does not stop the request.
    """

    records_identity_source = False
    drain_seconds = 0.0  # a client that leaves ends the relay

    def admit(self, exchange: ProxyExchange) -> Outbound | None:
        exchange.record_request_intent()
        request = exchange.request
        return Outbound(default_outbound_headers(request.headers), request.raw_path)

    def note_response(
        self,
        exchange: ProxyExchange,
        recorded: list[dict],
        usage: ResponseUsage,
        *,
        complete: bool,
    ) -> None:
        pass

    def finish(self, exchange: ProxyExchange) -> None:
        pass


@dataclasses.dataclass(frozen=True)
class ProxyConfig:
    """Everything a request handler needs, fixed when the server starts."""

    writer: AuditEventWriter
    forwarder: Forwarder
    upstreams: Mapping[str, tuple[str, Upstream]]
    max_request_body_bytes: int
    new_lifecycle: Callable[[], Lifecycle]


@dataclasses.dataclass(frozen=True)
class _Inspection:
    """What reading the reply body produced."""

    body: dict | None = None
    error: str | None = None
    ambiguous: bool = False  # two readings of one object; never deliver it


def send_json(client: ClientConnection, status: int, payload: dict[str, Any]) -> None:
    client.send_reply(
        status, {"Content-Type": "application/json"}, json.dumps(payload).encode()
    )


def serve(config: ProxyConfig, client: ClientConnection, method: str) -> None:
    """Handle one client request through to its settlement."""
    started = time.monotonic()
    lifecycle = config.new_lifecycle()
    path, query_credentials = strip_query_credentials(client.path)
    try:
        request = read_request(
            method=method,
            path=path,
            raw_path=client.path,
            query_credentials=query_credentials,
            headers=client.headers,
            rfile=client.rfile,
            upstreams=config.upstreams,
            max_body_bytes=config.max_request_body_bytes,
        )
    except ProxyRequestError as exc:
        send_json(client, exc.status_code, {"error": str(exc)})
        return
    except Exception:
        log.exception("Failed to parse proxy request")
        send_json(client, 400, {"error": "Bad Request"})
        return

    try:
        events, context = config.writer.build_request_events(
            path=request.path,
            method=method,
            req_headers=request.headers,
            req_body=request.json,
            hook_mode=lifecycle.records_identity_source,
        )
    except (ValidationError, SSEParseError, ValueError) as exc:
        log.warning("Rejected invalid proxy audit context: %s", exc)
        send_json(
            client, 400, {"error": "Request metadata cannot be represented safely"}
        )
        return
    except Exception:
        # Forwarding would leave the exchange unrecorded, so any input that
        # broke event construction could pass unseen.
        log.exception("Request events could not be built")
        send_json(client, 500, {"error": "The request could not be recorded"})
        return

    ProxyExchange(
        config, client, request, context, events, lifecycle, started=started
    ).run()


class ProxyExchange:
    """One recorded request on its way upstream and back.

    The lifecycle may replace ``context`` and ``request_events`` while
    admitting the request (a hook can assign the identity). ``outcome`` and
    ``status`` say how the exchange ended for the client.
    """

    def __init__(
        self,
        config: ProxyConfig,
        client: ClientConnection,
        request: ProxyRequest,
        context: ExchangeContext,
        request_events: list[dict],
        lifecycle: Lifecycle,
        *,
        started: float,
    ) -> None:
        self.config = config
        self.client = client
        self.request = request
        self.context = context
        self.request_events = request_events
        self.lifecycle = lifecycle
        self.started = started
        self.report = ForwardReport()
        self._stored: set[str] = set()  # ids of this exchange's stored events
        self.outcome: str | None = None
        self.status: int | None = None

    def run(self) -> None:
        try:
            outbound = self.lifecycle.admit(self)
            if outbound is None:
                return
            if self.context.streaming:
                self._relay_stream(outbound)
            else:
                self._relay_buffered(outbound)
        finally:
            self.lifecycle.finish(self)

    def record_request_intent(self) -> bool:
        """Make the request durable before it leaves the process."""
        try:
            self._store(self.request_events)
        except AuditWriteError:
            log.exception("Request-intent audit could not be persisted")
            return False
        return True

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started) * 1000)

    # ------------------------------------------------------------------
    # The two ways a reply reaches the client
    # ------------------------------------------------------------------

    def _relay_buffered(self, outbound: Outbound) -> None:
        """Read the whole reply, record it, then deliver it or a denial."""
        request = self.request
        try:
            reply = self.config.forwarder.buffered(
                request.method, request.target, outbound, request.body, self.report
            )
        except UpstreamBodyTooLarge as exc:
            self._refuse_oversized(exc)
            return
        duration_ms = self.elapsed_ms()
        inspection = self._inspect(reply)
        if inspection.ambiguous:
            # Two readings of one object: the client could act on a different
            # one than the audit recorded, so the reply is withheld.
            self._record_failure(
                f"{_WITHHELD_AMBIGUOUS}: {inspection.error}",
                reply.status,
                duration_ms,
                blocked=True,
            )
            self._withhold(_WITHHELD_AMBIGUOUS)
            return
        if not self._record_response(reply, inspection, duration_ms, delivered=False):
            self._withhold(_WITHHELD_INVALID)
            return
        self._settle(reply.status)
        self._deliver(reply)

    def _relay_stream(self, outbound: Outbound) -> None:
        """Relay the reply as it arrives, then record what was seen."""
        request = self.request
        reply = self.config.forwarder.stream(
            request.method,
            request.target,
            outbound,
            request.body,
            self.report,
            self.client,
            drain_seconds=self.lifecycle.drain_seconds,
        )
        duration_ms = self.elapsed_ms()
        if reply.relayed:
            self.client.end_stream()
        else:
            self._deliver(reply)  # an upstream failure the client has not seen
        self._settle(reply.status)
        self._record_response(reply, self._inspect(reply), duration_ms, delivered=True)

    # ------------------------------------------------------------------
    # Steps shared by both
    # ------------------------------------------------------------------

    def _inspect(self, reply: UpstreamReply) -> _Inspection:
        if reply.truncated:
            return _Inspection(error=_STREAM_NOT_INSPECTED)
        if not reply.body and reply.status >= 400:
            return _Inspection()
        try:
            return _Inspection(
                body=_parse_provider_response(reply.body, reply.headers, self.context)
            )
        except AmbiguousResponseError as exc:
            return _Inspection(error=str(exc), ambiguous=True)
        except ResponseInspectionError as exc:
            return _Inspection(error=str(exc))
        except Exception as exc:
            # A parser bug must not erase the record of a reply that was seen.
            log.exception("Response inspection failed unexpectedly")
            return _Inspection(error=f"Response inspection failed: {exc}")

    def _record_response(
        self,
        reply: UpstreamReply,
        inspection: _Inspection,
        duration_ms: int,
        *,
        delivered: bool,
    ) -> bool:
        """Write the response events. False when they were invalid.

        Invalid events leave a failure record instead: blocked when the reply
        has not been ``delivered`` (the caller then withholds it), incomplete
        when it has. The provider's usage survives either way.
        """
        writer = self.config.writer
        usage = self._unread_usage()
        try:
            usage = writer.response_usage(
                self.context, self.report.upstream_status, inspection.body
            )
            events = writer.build_response_events(
                self.context,
                usage=usage,
                status=reply.status,
                body=inspection.body,
                duration_ms=duration_ms,
            )
            if inspection.error is not None:
                _mark_inspection_failure(
                    events, inspection.error, blocked=False, truncated=reply.truncated
                )
        except ValidationError as exc:
            message = _INVALID_AFTER_DELIVERY if delivered else _WITHHELD_INVALID
            log.warning("%s: %s", message, exc)
            self._record_failure(
                f"{message}: {exc}",
                reply.status,
                duration_ms,
                blocked=not delivered,
                usage=usage,
            )
            return False
        except Exception as exc:
            log.exception(
                "Response event construction failed; recording an explicit "
                "incomplete fallback"
            )
            self._record_failure(
                f"Response event construction failed: {exc}",
                reply.status,
                duration_ms,
                blocked=False,
                usage=usage,
            )
            return True
        self.lifecycle.note_response(
            self,
            self._write(events),
            usage,
            complete=not reply.truncated and inspection.error is None,
        )
        return True

    def _record_failure(
        self,
        message: str,
        status: int,
        duration_ms: int,
        *,
        blocked: bool,
        truncated: bool = False,
        usage: ResponseUsage | None = None,
    ) -> None:
        """Record a response Panoptes could not inspect or did not deliver."""
        if usage is None:
            usage = self._unread_usage()
        recorded: list[dict] = []
        try:
            events = self.config.writer.build_response_events(
                self.context,
                status=status,
                body=None,
                duration_ms=duration_ms,
                usage=usage,
            )
            _mark_inspection_failure(
                events, message, blocked=blocked, truncated=truncated
            )
        except Exception:
            log.exception("Could not build the response failure record")
        else:
            recorded = self._write(events)
        self.lifecycle.note_response(self, recorded, usage, complete=False)

    def _unread_usage(self) -> ResponseUsage:
        """The usage of a reply whose body Panoptes did not read."""
        return self.config.writer.response_usage(
            self.context, self.report.upstream_status, None
        )

    def _write(self, response_events: list[dict]) -> list[dict]:
        """Write response events, with any request events not stored yet.

        Returns the response events that were stored.
        """
        try:
            self._store(self.request_events + response_events)
        except AuditWriteError:
            log.exception("Response audit could not be persisted")
        return [e for e in response_events if e["event_id"] in self._stored]

    def _store(self, events: list[dict]) -> None:
        """Write the events not stored yet; remember the ones that were."""
        pending = [e for e in events if e["event_id"] not in self._stored]
        try:
            self.config.writer.write(pending)
        except AuditWriteError as exc:
            self._stored |= exc.persisted
            raise
        self._stored.update(e["event_id"] for e in pending)

    def _refuse_oversized(self, exc: UpstreamBodyTooLarge) -> None:
        message = (
            "Upstream response denied because it exceeded the "
            f"{exc.limit}-byte inspection limit"
        )
        self._record_failure(
            message,
            exc.upstream_status or 502,
            self.elapsed_ms(),
            blocked=True,
            truncated=True,
        )
        payload = {
            "error": message,
            "inspection_error": True,
            "response_too_large": True,
        }
        self._settle(502, usable=False)
        self._deliver(
            UpstreamReply(
                502, {"content-type": "application/json"}, json.dumps(payload).encode()
            )
        )

    def _withhold(self, message: str) -> None:
        """Answer 502 instead of a reply the audit could not stand behind."""
        self._settle(502, usable=False)
        self._deliver(
            UpstreamReply(
                502,
                {
                    "content-type": "application/json",
                    "x-panoptes-inspection-blocked": "true",
                },
                json.dumps({"error": message, "inspection_error": True}).encode(),
            )
        )

    def _settle(self, status: int, *, usable: bool = True) -> None:
        """Say how the exchange ended. A reply Panoptes withheld is not usable."""
        relayed = usable and not self.report.upstream_error
        self.outcome = "forwarded" if relayed else "upstream_error"
        self.status = status

    def _deliver(self, reply: UpstreamReply) -> None:
        try:
            self.client.send_reply(reply.status, reply.headers, reply.body)
        except OSError:
            # What Panoptes read from the upstream does not change because the
            # client has gone.
            log.warning(
                "Client disconnected before the %s reply was written", reply.status
            )
