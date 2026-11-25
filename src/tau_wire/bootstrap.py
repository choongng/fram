"""Starting a connection: the `hello` call, the version check, the root capability.

Each side exports a bootstrap capability with the ID zero. The side that
opened the link calls `hello` on it before anything else, and gets back the
terms of the connection and a capability for the interface it asked for.

The two sides must be the same build: `Hello.version` has to equal the
receiver's own version byte for byte, or the call fails with
`version_mismatch` and the connection closes. `source_version` makes a
version from the sources of the packages that define the interfaces, so that
a stale daemon is refused during development as well.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tau_wire.connection import Connection, current_call
from tau_wire.errors import ProtocolError, RemoteError
from tau_wire.exports import RemoteRef
from tau_wire.frames import DEFAULT_MAX_FRAME
from tau_wire.interface import InterfaceSpec, Served, interface
from tau_wire.links import Link
from tau_wire.schema import Capability, ValidationError

MIN_MAX_FRAME = 4096
MAX_MAX_FRAME = 2**31 - 1
DEFAULT_GRACE_SECONDS = 60
MAX_GRACE_SECONDS = 24 * 60 * 60
HANDSHAKE_SECONDS = 30.0
TOKEN_BYTES = 32
MAX_AUTH_BYTES = 4096


@dataclass(frozen=True, slots=True)
class Hello:
    version: str
    max_frame: int
    grace_seconds: int
    auth: bytes | None
    want: str


@dataclass(frozen=True, slots=True)
class Welcome:
    version: str
    max_frame: int
    grace_seconds: int
    resume_token: bytes
    root: Capability


class Bootstrap(Protocol):
    async def hello(self, offer: Hello) -> Welcome: ...


BOOTSTRAP = interface(Bootstrap, methods=("hello",))  # type: ignore[type-abstract]


def source_version(*packages: str) -> str:
    """A version that changes whenever a source file of the named packages does."""
    digest = hashlib.sha256()
    for package in sorted(packages):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(f"{package} is not an importable package")
        root = Path(next(iter(spec.submodule_search_locations)))
        for path in sorted(root.rglob("*.py")):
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
        connection.grace_seconds = welcome.grace_seconds
        connection.resume_token = welcome.resume_token
        connection.greeted()
        acceptor.greeted(connection)
        return welcome

    def _welcome(self, offer: Hello, connection: Connection) -> Welcome:
        acceptor = self.acceptor
        if offer.version != acceptor.version:
            raise RemoteError("version_mismatch", acceptor.version)
        if not MIN_MAX_FRAME <= offer.max_frame <= MAX_MAX_FRAME:
            raise RemoteError("bad_arguments", "max_frame is out of range")
        if not 0 <= offer.grace_seconds <= MAX_GRACE_SECONDS:
            raise RemoteError("bad_arguments", "grace_seconds is out of range")
        if offer.auth is not None and len(offer.auth) > MAX_AUTH_BYTES:
            raise RemoteError("bad_arguments", "auth is too long")
        if acceptor.auth is not None and not acceptor.auth(offer.auth):
            raise RemoteError("denied", "not authorised")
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

    async def accept(self, link: Link) -> Connection | None:
        """Start a connection on a new link and return it once it is running.

        The connection then lives until it ends; wait for that with its
        `wait_closed`. Returns None for a link that did not start one.
        """
        connection = Connection(
            link,
            bootstrap=BOOTSTRAP.serve(_Greeter(self)),
            max_frame=self.max_frame,
            **self.options,
        )
        connection.expect_hello(self.handshake_seconds)
        self.connections.add(connection)
        connection.on_end(self._forget)
        connection.start()
        return connection

    def greeted(self, connection: Connection) -> None:
        """Called when a connection's handshake is done."""

    def _forget(self, connection: Connection) -> None:
        self.connections.discard(connection)

    async def aclose(self) -> None:
        """End every connection this acceptor started."""
        for connection in list(self.connections):
            await connection.aclose()


async def connect[P](
    link: Link,
    *,
    version: str,
    want: InterfaceSpec[P],
    auth: bytes | None = None,
    max_frame: int = DEFAULT_MAX_FRAME,
    grace_seconds: int = 0,
    handshake_seconds: float = HANDSHAKE_SECONDS,
    **options: Any,
) -> tuple[Connection, P]:
    """Open a connection over a link and return it with its root capability.

    Raises `RemoteError` when the peer refuses, with code `version_mismatch`
    when it is another build, and the transport errors when it is not there.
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
        connection.grace_seconds = welcome.grace_seconds
        connection.resume_token = welcome.resume_token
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
