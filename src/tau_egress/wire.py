"""The proxy's side of HTTP: one CONNECT request in, one canned response out.

Only ``CONNECT host:443`` is understood. Every answer the proxy gives is one
of `RESPONSES`, byte for byte the same from the local proxy, a relay and an
exit, so that a program in the sandbox cannot tell them apart by what they
say.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from tau_egress.policy import BAD_REQUEST, LITERAL, NAME, NOT_ALLOWED, PORT, Refused

ESTABLISHED = b"HTTP/1.1 200 Connection established\r\n\r\n"

METHOD = "method"
TOO_LARGE = "too-large"
UNAVAILABLE = "unavailable"
CAPPED = "capped"


def _response(status: str) -> bytes:
    return f"HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode()


RESPONSES: dict[str, bytes] = {
    BAD_REQUEST: _response("400 Bad request: send CONNECT host:443"),
    METHOD: _response("405 Only CONNECT to HTTPS hosts goes through this proxy"),
    TOO_LARGE: _response("431 Request header too large"),
    PORT: _response("403 Only port 443 is allowed"),
    LITERAL: _response("403 IP addresses are not allowed: use a host name"),
    NAME: _response("403 Not a public host name"),
    NOT_ALLOWED: _response("403 Host not in the sandbox's egress allow list"),
    CAPPED: _response("429 The sandbox's egress byte limit is reached for now"),
    UNAVAILABLE: _response("502 Destination unavailable"),
}
"""Every refusal, by kind. `UNAVAILABLE` is the one answer to every failure
after a name is looked up: refused address, no such name, no answer."""

HEADER_BYTES = 8 * 1024


@dataclass(frozen=True, slots=True)
class Request:
    """A CONNECT request: where to, the bytes it was, and what came after them."""

    host: str
    port: int
    raw: bytes
    rest: bytes


def parse_request(raw: bytes) -> tuple[str, int]:
    """The host and port of a CONNECT request's header, or `Refused`."""
    try:
        first = raw.split(b"\r\n", 1)[0].decode("ascii")
    except UnicodeDecodeError as error:
        raise Refused(BAD_REQUEST) from error
    parts = first.split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise Refused(BAD_REQUEST)
    method, target, _ = parts
    if method != "CONNECT":
        raise Refused(METHOD)
    host, colon, port = target.rpartition(":")
    if not colon or not host or not port.isdigit() or len(port) > 5:
        raise Refused(BAD_REQUEST)
    if host.startswith("[") or ":" in host:
        raise Refused(LITERAL)
    return host, int(port)


async def read_request(
    reader: asyncio.StreamReader, prefix: bytes = b"", *, limit: int = HEADER_BYTES
) -> Request:
    """Read one request's header, `prefix` being what was read of it already.

    The caller bounds the time it takes. Raises `Refused` for a header that is
    too large, ends early, or is not a CONNECT request.
    """
    buffer = bytearray(prefix)
    while b"\r\n\r\n" not in buffer:
        if len(buffer) > limit:
            raise Refused(TOO_LARGE)
        chunk = await reader.read(limit + 4 - len(buffer))
        if not chunk:
            raise Refused(BAD_REQUEST, "the request ended before its header did")
        buffer += chunk
    end = buffer.index(b"\r\n\r\n") + 4
    if end > limit:
        raise Refused(TOO_LARGE)
    raw, rest = bytes(buffer[:end]), bytes(buffer[end:])
    host, port = parse_request(raw)
    return Request(host, port, raw, rest)


__all__ = [
    "CAPPED",
    "ESTABLISHED",
    "HEADER_BYTES",
    "METHOD",
    "RESPONSES",
    "TOO_LARGE",
    "UNAVAILABLE",
    "Request",
    "parse_request",
    "read_request",
]
