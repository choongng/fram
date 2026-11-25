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


__all__ = ["ProtocolError", "WireError"]
