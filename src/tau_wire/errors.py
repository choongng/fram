"""What can go wrong on the wire, as exceptions.

`ProtocolError` is the codec's own: bytes or a decoded message broke the
protocol. Everything a caller of a remote method can see derives from
`WireError`.
"""

from __future__ import annotations


class WireError(Exception):
    """Base of every error the wire raises."""


class ProtocolError(WireError):
    """The peer sent something the protocol does not allow.

    It is the only exception the frame and payload decoders raise, whatever
    bytes they are given.
    """


class Disconnected(WireError):
    """The connection ended before the reply. The call may or may not have happened."""


class CallTimeout(WireError, TimeoutError):
    """The caller's deadline passed before the reply."""


class RemoteCancelled(WireError):
    """The far side reports the call was cancelled, though this side did not ask."""


ERROR_CODES = frozenset(
    {
        "no_such_capability",
        "no_such_method",
        "bad_arguments",
        "denied",
        "not_found",
        "overloaded",
        "version_mismatch",
        "resume_refused",
        "closed",
        "failed",
    }
)
"""The codes an `ERROR` frame may carry, besides `CANCELLED`."""

CANCELLED = "cancelled"
"""The code of the reply to a call that was cancelled."""


class RemoteError(WireError):
    """The far side answered a call with an error.

    `message` is text from the peer, and so is `data`: neither is to be
    trusted more than the peer is. A handler raises this to choose the code
    its caller sees.
    """

    def __init__(self, code: str, message: str = "", data: object = None) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message
        self.data = data


__all__ = [
    "CANCELLED",
    "ERROR_CODES",
    "CallTimeout",
    "Disconnected",
    "ProtocolError",
    "RemoteCancelled",
    "RemoteError",
    "WireError",
]
