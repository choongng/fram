"""The wire: frames, capabilities and declared interfaces between two peers.

This package knows nothing about agents, workspaces or sessions, and imports
nothing else of Tau's. Its one dependency outside the standard library is
`cbor2`. See section 7 of dev-notes/design/disaggregation.md.
"""

from tau_wire.errors import ProtocolError, WireError
from tau_wire.frames import (
    DEFAULT_MAX_FRAME,
    HEADER_SIZE,
    PREAMBLE,
    Frame,
    FrameDecoder,
    Header,
    Kind,
    check_preamble,
    pack_frame,
    unpack_header,
)

__all__ = [
    "DEFAULT_MAX_FRAME",
    "HEADER_SIZE",
    "PREAMBLE",
    "Frame",
    "FrameDecoder",
    "Header",
    "Kind",
    "ProtocolError",
    "WireError",
    "check_preamble",
    "pack_frame",
    "unpack_header",
]
