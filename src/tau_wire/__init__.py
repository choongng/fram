"""The wire: frames, capabilities and declared interfaces between two peers.

This package knows nothing about agents, workspaces or sessions, and imports
nothing else of Tau's. Its one dependency outside the standard library is
`cbor2`. See section 7 of dev-notes/design/disaggregation.md.
"""

from tau_wire.bootstrap import Acceptor, Hello, Welcome, connect, source_version
from tau_wire.call_times import CallTimes, MethodTimes
from tau_wire.connection import (
    CallRate,
    Connection,
    InboundCall,
    PendingCall,
    Reconnect,
    Target,
    current_call,
)
from tau_wire.errors import (
    CANCELLED,
    ERROR_CODES,
    CallTimeout,
    Disconnected,
    ProtocolError,
    RemoteCancelled,
    RemoteError,
    WireError,
)
from tau_wire.exports import BOOTSTRAP_ID, ExportTable, RemoteRef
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
from tau_wire.interface import InterfaceSpec, Served, StubCall, begin_call, interface, ref_of
from tau_wire.links import (
    FramedLink,
    Link,
    LinkLost,
    MemoryLink,
    StreamLink,
    memory_link_pair,
    open_unix_link,
    socket_link,
    socketpair_links,
)
from tau_wire.payload import DEFAULT_LIMITS, Limits, decode_payload, encode_payload
from tau_wire.schema import (
    Capability,
    EncodeError,
    ValidationError,
    declare_wire_form,
    from_wire,
    to_wire,
)
from tau_wire.streams import RemoteSink, Sink, declare_sink_type

__all__ = [
    "Acceptor",
    "Hello",
    "Welcome",
    "connect",
    "source_version",
    "BOOTSTRAP_ID",
    "CANCELLED",
    "DEFAULT_LIMITS",
    "DEFAULT_MAX_FRAME",
    "ERROR_CODES",
    "HEADER_SIZE",
    "PREAMBLE",
    "CallTimeout",
    "CallTimes",
    "Capability",
    "CallRate",
    "Connection",
    "Disconnected",
    "EncodeError",
    "ExportTable",
    "Frame",
    "FrameDecoder",
    "FramedLink",
    "Header",
    "InboundCall",
    "InterfaceSpec",
    "Kind",
    "Limits",
    "Link",
    "LinkLost",
    "MemoryLink",
    "MethodTimes",
    "PendingCall",
    "Reconnect",
    "ProtocolError",
    "RemoteCancelled",
    "RemoteError",
    "RemoteRef",
    "RemoteSink",
    "Served",
    "Sink",
    "StreamLink",
    "StubCall",
    "Target",
    "ValidationError",
    "WireError",
    "begin_call",
    "check_preamble",
    "current_call",
    "declare_sink_type",
    "declare_wire_form",
    "decode_payload",
    "encode_payload",
    "from_wire",
    "interface",
    "memory_link_pair",
    "open_unix_link",
    "pack_frame",
    "ref_of",
    "socket_link",
    "socketpair_links",
    "to_wire",
    "unpack_header",
]
