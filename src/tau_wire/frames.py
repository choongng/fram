"""The frame codec: an 8-byte preamble, then frames with a 24-byte header.

A frame is a fixed header of big-endian fields followed by its payload::

     0               8               16          20   21    22        24
     | capability_id | correlation_id|  length   |kind|flags| reserved| payload
     |      u64      |      u64      |    u32    | u8 | u8  |   u16   |

The layout lives in `pack_frame` and `unpack_header` and nowhere else. A header
is refused, before any of its payload is read, when its length is over the
frame bound, its kind is unknown, its flags or reserved bits are not zero, or
it is an `ACK` or a `RESUME` with an ID that is not zero.

`FrameDecoder` turns a byte stream, in whatever pieces it arrives, into whole
frames. It holds at most one header and one payload, so what it allocates is
bounded by the frame bound however the bytes were cut.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

from tau_wire.errors import ProtocolError

PREAMBLE = b"TAUWIRE" + bytes([1])
"""What each side writes first on a new link. The last byte is the layout version."""

HEADER_SIZE = 24
DEFAULT_MAX_FRAME = 16 * 1024 * 1024
"""The default bound on a payload, in bytes."""

_HEADER = struct.Struct(">QQIBBH")
_U64_MAX = 2**64 - 1


class Kind(IntEnum):
    """What a frame is. It appears in the header only, never in the payload."""

    CALL = 1
    RETURN = 2
    ERROR = 3
    ITEM = 4
    END = 5
    CANCEL = 6
    RELEASE = 7
    CREDIT = 8
    ACK = 9
    RESUME = 10

    @property
    def counted(self) -> bool:
        """Whether frames of this kind are numbered and replayed on resume.

        `ACK` and `RESUME` are about one link and are neither.
        """
        return self <= Kind.CREDIT


_KINDS = {kind.value: kind for kind in Kind}
_LINK_KINDS = (Kind.ACK, Kind.RESUME)


@dataclass(frozen=True, slots=True)
class Header:
    """The fixed part of a frame."""

    kind: Kind
    capability_id: int
    correlation_id: int
    length: int


@dataclass(frozen=True, slots=True)
class Frame:
    """One whole frame."""

    kind: Kind
    capability_id: int = 0
    correlation_id: int = 0
    payload: bytes = b""


def pack_frame(frame: Frame, *, max_frame: int = DEFAULT_MAX_FRAME) -> bytes:
    """Return the bytes of a frame: its header, then its payload.

    Raises `ValueError` for a frame that cannot be sent: a kind there is not,
    an ID outside 64 bits, an ID on a frame that is about the link, or a
    payload over `max_frame`. That is a mistake of the caller, not of the
    peer, so it is not a `ProtocolError`.
    """
    if _KINDS.get(frame.kind) is None:
        raise ValueError(f"unknown frame kind {frame.kind!r}")
    if not 0 <= frame.capability_id <= _U64_MAX or not 0 <= frame.correlation_id <= _U64_MAX:
        raise ValueError("frame IDs must fit in 64 bits")
    if frame.kind in _LINK_KINDS and (frame.capability_id or frame.correlation_id):
        raise ValueError(f"{frame.kind.name} frames carry no IDs")
    length = len(frame.payload)
    if length > max_frame:
        raise ValueError(f"payload of {length} bytes is over the frame bound of {max_frame}")
    header = _HEADER.pack(frame.capability_id, frame.correlation_id, length, frame.kind, 0, 0)
    return header + frame.payload


def unpack_header(data: bytes | bytearray | memoryview, *, max_frame: int) -> Header:
    """Read a header from exactly `HEADER_SIZE` bytes, refusing a bad one."""
    if len(data) != HEADER_SIZE:
        raise ProtocolError(f"a header is {HEADER_SIZE} bytes, not {len(data)}")
    capability_id, correlation_id, length, kind, flags, reserved = _HEADER.unpack(data)
    known = _KINDS.get(kind)
    if known is None:
        raise ProtocolError(f"unknown frame kind {kind}")
    if flags or reserved:
        raise ProtocolError("frame flags and reserved bits must be zero")
    if length > max_frame:
        raise ProtocolError(f"frame of {length} bytes is over the bound of {max_frame}")
    if known in _LINK_KINDS and (capability_id or correlation_id):
        raise ProtocolError(f"{known.name} frames carry no IDs")
    return Header(known, capability_id, correlation_id, length)


def check_preamble(data: bytes) -> None:
    """Refuse a link whose first bytes are not the preamble."""
    if data != PREAMBLE:
        raise ProtocolError("the peer did not open with the wire preamble")


class FrameDecoder:
    """Bytes in, in any pieces; whole frames out.

    `max_frame` may be lowered or raised between frames, as the handshake
    does once both sides have made their offers.
    """

    def __init__(self, *, max_frame: int = DEFAULT_MAX_FRAME) -> None:
        self.max_frame = max_frame
        self._buffer = bytearray()
        self._header: Header | None = None
        self._failed = False

    @property
    def buffered(self) -> int:
        """Bytes held that are not yet part of a returned frame."""
        return len(self._buffer)

    def feed(self, data: bytes | bytearray | memoryview) -> list[Frame]:
        """Take more bytes and return the frames they complete, in order.

        Raises `ProtocolError` on a bad header, and again on every later call:
        after one bad header nothing that follows can be trusted.
        """
        if self._failed:
            raise ProtocolError("the frame stream is already broken")
        frames: list[Frame] = []
        view = memoryview(data)
        while True:
            if self._header is None:
                missing = HEADER_SIZE - len(self._buffer)
                self._buffer += view[:missing]
                view = view[missing:]
                if len(self._buffer) < HEADER_SIZE:
                    return frames
                try:
                    self._header = unpack_header(self._buffer, max_frame=self.max_frame)
                except ProtocolError:
                    self._failed = True
                    self._buffer.clear()
                    raise
                self._buffer.clear()
            header = self._header
            missing = header.length - len(self._buffer)
            self._buffer += view[:missing]
            view = view[missing:]
            if len(self._buffer) < header.length:
                return frames
            frames.append(
                Frame(header.kind, header.capability_id, header.correlation_id, bytes(self._buffer))
            )
            self._buffer.clear()
            self._header = None


__all__ = [
    "DEFAULT_MAX_FRAME",
    "HEADER_SIZE",
    "PREAMBLE",
    "Frame",
    "FrameDecoder",
    "Header",
    "Kind",
    "check_preamble",
    "pack_frame",
    "unpack_header",
]
