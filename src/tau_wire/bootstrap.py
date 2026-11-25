"""Starting a connection: the `hello` call, the version check, the root capability.

Each side exports a bootstrap capability with the ID zero. The side that
opened the link calls `hello` on it before anything else, and gets back the
terms of the connection and a capability for the interface it asked for.

The two sides must be the same build: `Hello.version` has to equal the
receiver's own version byte for byte, or the call fails with
`version_mismatch`, naming both versions, and the connection closes. The
secret in `Hello.auth` is checked first, so a caller that does not have it is
told `denied` and never learns the receiver's version.

`source_version` makes a version from the sources of the packages that
define the interfaces, so that a stale daemon is refused during development
as well.

`Welcome.resume_token` is what a later link presents, in a `RESUME` frame
where `hello` would be, to carry on a connection whose link was lost. The
`Acceptor` keeps the connections it greeted with a grace period by their
tokens, and gives such a link to the one it belongs to. A connection can be
resumed once its peer has acknowledged a frame, which shows that the welcome
with the token reached it. If the link is lost before that, the connection
ends with it: nothing holds the token, so nothing is kept waiting for it.

`Hello.auth` and `Welcome.resume_token` are secrets, and are left out of
what `repr` shows.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import importlib.util
import secrets
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tau_wire.connection import Connection, Reconnect, current_call
from tau_wire.errors import ProtocolError, RemoteError
from tau_wire.exports import RemoteRef
from tau_wire.frames import DEFAULT_MAX_FRAME, Frame, Kind, pack_frame
from tau_wire.interface import InterfaceSpec, Served, interface
from tau_wire.links import FramedLink, Link, LinkLost
from tau_wire.payload import decode_payload, encode_payload
from tau_wire.schema import Capability, ValidationError

MIN_MAX_FRAME = 4096
MAX_MAX_FRAME = 2**31 - 1
DEFAULT_GRACE_SECONDS = 60
MAX_GRACE_SECONDS = 24 * 60 * 60
HANDSHAKE_SECONDS = 30.0
REFUSAL_SECONDS = 1.0
TOKEN_BYTES = 32
MAX_AUTH_BYTES = 4096
MAX_VERSION_SHOWN = 80


@dataclass(frozen=True, slots=True)
class Hello:
    version: str
    max_frame: int
    grace_seconds: int
    auth: bytes | None = field(repr=False)
    want: str


@dataclass(frozen=True, slots=True)
class Welcome:
    version: str
    max_frame: int
    grace_seconds: int
    resume_token: bytes = field(repr=False)
    root: Capability


class Bootstrap(Protocol):
    async def hello(self, offer: Hello) -> Welcome: ...


BOOTSTRAP: InterfaceSpec[Bootstrap] = interface(Bootstrap, methods=("hello",))


def source_version(*packages: str) -> str:
    """A version that changes whenever a source file of the named packages does.

    Raises `ValueError` for a package that is not there, and for one with no
    source files: every build shipped without its sources would otherwise
    have the same version as every other.
    """
    digest = hashlib.sha256()
    for package in sorted(packages):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(f"{package} is not an importable package")
        root = Path(next(iter(spec.submodule_search_locations)))
        sources = sorted(root.rglob("*.py"))
        if not sources:
            raise ValueError(f"{package} has no source files to make a version from")
        for path in sources:
            digest.update(f"{package}/{path.relative_to(root).as_posix()}\0".encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return "src-" + digest.hexdigest()[:32]


type RootFactory = Callable[[Connection], Served[Any]]


class _Greeter:
    """The accepting side's bootstrap object, one per connection."""

    def __init__(self, acceptor: Acceptor) -> None:
        self.acceptor = acceptor
        self.greeted = False

    async def hello(self, offer: Hello) -> Welcome:
        call = current_call()
        assert call is not None
        connection = call.connection
        acceptor = self.acceptor
        if self.greeted:
            connection.fail(ProtocolError("a second hello on one connection"))
            raise RemoteError("denied", "a second hello on one connection")
        self.greeted = True
        try:
            welcome = self._welcome(offer, connection)
        except RemoteError:
            connection.close_after_reply()
            raise
        connection.set_max_frame(welcome.max_frame)
        # The peer does not have the token until this call's reply reaches it.
        connection.make_resumable(welcome.resume_token, welcome.grace_seconds, confirmed=False)
        connection.greeted()
        acceptor.greeted(connection)
        return welcome

    def _welcome(self, offer: Hello, connection: Connection) -> Welcome:
        acceptor = self.acceptor
        if offer.auth is not None and len(offer.auth) > MAX_AUTH_BYTES:
            raise RemoteError("bad_arguments", "auth is too long")
        # Before anything else is said: the version is for a caller let in.
        if acceptor.auth is not None and not acceptor.auth(offer.auth):
            raise RemoteError("denied", "not authorised")
        if offer.version != acceptor.version:
            offered = offer.version[:MAX_VERSION_SHOWN]
            raise RemoteError(
                "version_mismatch",
                f"this side is build {acceptor.version}, and the caller is build {offered}; "
                "the two ends of a connection must be the same build",
                {"version": acceptor.version, "offered": offered},
            )
        if not MIN_MAX_FRAME <= offer.max_frame <= MAX_MAX_FRAME:
            raise RemoteError("bad_arguments", "max_frame is out of range")
        if not 0 <= offer.grace_seconds <= MAX_GRACE_SECONDS:
            raise RemoteError("bad_arguments", "grace_seconds is out of range")
        factory = acceptor.roots.get(offer.want)
        if factory is None:
            raise RemoteError("not_found", f"no root interface named {offer.want[:80]!r}")
        root = factory(connection)
        return Welcome(
            version=acceptor.version,
            max_frame=min(offer.max_frame, connection.max_frame),
            grace_seconds=min(offer.grace_seconds, acceptor.grace_limit),
            resume_token=secrets.token_bytes(TOKEN_BYTES),
            root=root,  # type: ignore[arg-type]
        )

    async def aclose(self) -> None:
        return None


class Acceptor:
    """The side that waits for links: it answers `hello` and hands out roots.

    `roots` maps the name a peer may ask for to a factory that makes the
    root capability for one connection. `auth`, if given, is shown
    `Hello.auth` and says whether the peer may connect; it should compare
    secrets in constant time.
    """

    def __init__(
        self,
        *,
        version: str,
        roots: Mapping[str, RootFactory],
        auth: Callable[[bytes | None], bool] | None = None,
        max_frame: int = DEFAULT_MAX_FRAME,
        grace_limit: int = DEFAULT_GRACE_SECONDS,
        handshake_seconds: float = HANDSHAKE_SECONDS,
        **options: Any,
    ) -> None:
        self.version = version
        self.roots = dict(roots)
        self.auth = auth
        self.max_frame = max_frame
        self.grace_limit = grace_limit
        self.handshake_seconds = handshake_seconds
        self.options = options
        self.connections: set[Connection] = set()
        # Every connection started and not yet gone, the ended ones still cleaning up too.
        self._started: weakref.WeakSet[Connection] = weakref.WeakSet()
        self._resumable: dict[bytes, Connection] = {}
        self._resuming: set[asyncio.Task[None]] = set()

    async def accept(self, link: Link) -> Connection | None:
        """Start a connection on a new link and return it once it is running.

        The connection then lives until it ends; wait for that with its
        `wait_closed`.

        A link that turns out to resume an earlier connection is given to
        that one, which carries on; the connection returned here then ends
        at once, without having been greeted.
        """
        connection = Connection(
            link,
            bootstrap=BOOTSTRAP.serve(_Greeter(self)),
            max_frame=self.max_frame,
            **self.options,
        )
        connection.expect_hello(self.handshake_seconds, on_resume=self._resume)
        self.connections.add(connection)
        self._started.add(connection)
        connection.on_end(self._forget)
        connection.start()
        return connection

    def greeted(self, connection: Connection) -> None:
        """Called when a connection's handshake is done."""
        if connection.resumable:
            self._resumable[connection.resume_token] = connection

    def _forget(self, connection: Connection) -> None:
        self.connections.discard(connection)
        self._resumable.pop(connection.resume_token, None)

    def _resume(self, io: FramedLink, frame: Frame) -> None:
        task = asyncio.create_task(self._resume_link(io, frame), name="tau-wire-resume")
        self._resuming.add(task)
        task.add_done_callback(self._resuming.discard)

    def _holder(self, token: bytes) -> Connection | None:
        """The connection a token was issued to. Every token is compared, in constant time."""
        found = None
        for held, connection in self._resumable.items():
            if hmac.compare_digest(held, token):
                found = connection
        return found

    async def _resume_link(self, io: FramedLink, frame: Frame) -> None:
        """Give a link that opened with `RESUME` to its connection, or refuse it."""
        try:
            body = decode_payload(frame.payload)
        except ProtocolError:
            body = None
        if (
            type(body) is list
            and len(body) == 2
            and type(body[0]) is bytes
            and type(body[1]) is int
            and body[1] >= 0
        ):
            connection = self._holder(body[0])
            if connection is not None and connection.resume_on(io, body[1]):
                return
        # One answer for an unknown token and an impossible count.
        refusal = Frame(
            Kind.ERROR,
            payload=encode_payload({"code": "resume_refused", "message": "nothing to resume"}),
        )
        with contextlib.suppress(LinkLost, TimeoutError):
            async with asyncio.timeout(REFUSAL_SECONDS):
                await io.write(pack_frame(refusal))
        await io.close()

    async def aclose(self) -> None:
        """End every connection this acceptor started, and wait for each to clean up."""
        for connection in list(self._started):
            await connection.aclose()
        while self._resuming:
            await asyncio.wait(set(self._resuming))


async def connect[P](
    link: Link,
    *,
    version: str,
    want: InterfaceSpec[P],
    auth: bytes | None = None,
    max_frame: int = DEFAULT_MAX_FRAME,
    grace_seconds: int = 0,
    reconnect: Reconnect | None = None,
    handshake_seconds: float = HANDSHAKE_SECONDS,
    **options: Any,
) -> tuple[Connection, P]:
    """Open a connection over a link and return it with its root capability.

    With `grace_seconds` above zero the connection outlives its link for
    that long, if the peer agrees; `reconnect` is then called for each new
    link to resume on.

    Raises `RemoteError` when the peer refuses, with code `version_mismatch`
    when it is another build: the message names both versions, and the
    error's data has them as ``version`` (the peer's) and ``offered``. Raises
    the transport errors when the peer is not there.
    """
    connection = Connection(link, max_frame=max_frame, **options)
    connection.start()
    try:
        offer = Hello(version, max_frame, grace_seconds, auth, want.name)
        welcome = await asyncio.wait_for(
            BOOTSTRAP.bootstrap(connection).hello(offer), handshake_seconds
        )
        root = welcome.root
        if not isinstance(root, RemoteRef):
            raise ValidationError("the root is not a capability the peer hosts")
        if (
            welcome.version != version
            or not MIN_MAX_FRAME <= welcome.max_frame <= max_frame
            or not 0 <= welcome.grace_seconds <= grace_seconds
            or len(welcome.resume_token) != TOKEN_BYTES
        ):
            root.release()
            raise ValidationError("the welcome does not fit the offer")
        connection.set_max_frame(welcome.max_frame)
        connection.make_resumable(welcome.resume_token, welcome.grace_seconds, reconnect)
        return connection, want.stub(root)
    except BaseException:
        await connection.aclose()
        raise


__all__ = [
    "BOOTSTRAP",
    "DEFAULT_GRACE_SECONDS",
    "Acceptor",
    "Bootstrap",
    "Hello",
    "Welcome",
    "connect",
    "source_version",
]
