"""The handshake: `hello`, the exact version match, and the root capability."""

from __future__ import annotations

import asyncio
import hmac
from typing import Any, Protocol

import pytest

from tau_wire import (
    PREAMBLE,
    Acceptor,
    Connection,
    Disconnected,
    Frame,
    Kind,
    ProtocolError,
    RemoteError,
    Served,
    connect,
    encode_payload,
    interface,
    pack_frame,
    source_version,
)
from wire_support import make_links, no_stray_tasks

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Echo(Protocol):
    async def echo(self, text: str) -> str: ...


class Other(Protocol):
    async def nothing(self) -> None: ...


ECHO = interface(Echo, methods=("echo",), name="BootstrapEcho")
OTHER = interface(Other, methods=("nothing",), name="BootstrapOther")


class LocalEcho:
    def __init__(self) -> None:
        self.closed = 0

    async def echo(self, text: str) -> str:
        return text

    async def aclose(self) -> None:
        self.closed += 1


def acceptor(**options: Any) -> tuple[Acceptor, list[LocalEcho]]:
    made: list[LocalEcho] = []

    def root(connection: Connection) -> Served[Any]:
        made.append(LocalEcho())
        return Served(made[-1], ECHO)

    options.setdefault("version", "v1")
    return Acceptor(roots={"BootstrapEcho": root}, **options), made


@pytest.mark.parametrize("kind", ["memory", "socketpair"])
async def test_hello_settles_the_terms_and_returns_the_root(kind: str) -> None:
    accepting, made = acceptor(max_frame=100_000, grace_limit=30)
    near, far = await make_links(kind)
    served = await accepting.accept(far)
    assert served is not None

    connection, echo = await connect(
        near, version="v1", want=ECHO, max_frame=50_000, grace_seconds=45
    )

    assert await echo.echo("hi") == "hi"
    assert connection.max_frame == served.max_frame == 50_000
    assert connection.grace_seconds == served.grace_seconds == 30
    assert len(connection.resume_token) == 32
    assert connection.resume_token == served.resume_token

    await connection.aclose()
    await served.wait_closed()
    assert made[0].closed == 1
    assert accepting.connections == set()
    await no_stray_tasks()


async def test_each_connection_gets_a_token_and_a_root_of_its_own() -> None:
    accepting, made = acceptor()
    tokens = []
    for _ in range(2):
        near, far = await make_links("memory")
        await accepting.accept(far)
        connection, _ = await connect(near, version="v1", want=ECHO)
        tokens.append(connection.resume_token)
    assert tokens[0] != tokens[1]
    assert len(made) == 2 and made[0] is not made[1]
    await accepting.aclose()
    await asyncio.sleep(0.05)
    await no_stray_tasks()


async def test_another_build_is_refused_with_the_receivers_version() -> None:
    accepting, made = acceptor(version="v2")
    near, far = await make_links("memory")
    served = await accepting.accept(far)
    assert served is not None

    with pytest.raises(RemoteError) as caught:
        await connect(near, version="v1", want=ECHO)

    assert (caught.value.code, caught.value.message) == ("version_mismatch", "v2")
    await asyncio.wait_for(served.wait_closed(), 10)
    assert made == []
    await asyncio.sleep(0)
    await no_stray_tasks()


@pytest.mark.parametrize(
    ("options", "code"),
    [
        ({"want": OTHER}, "not_found"),
        ({"max_frame": 100}, "bad_arguments"),
        ({"grace_seconds": -1}, "bad_arguments"),
        ({"auth": b"wrong"}, "denied"),
        ({}, "denied"),
    ],
)
async def test_an_offer_that_cannot_be_met_is_refused_and_the_connection_closed(
    options: dict[str, Any], code: str
) -> None:
    accepting, made = acceptor(auth=lambda auth: hmac.compare_digest(auth or b"", b"secret"))
    near, far = await make_links("memory")
    served = await accepting.accept(far)
    assert served is not None
    options.setdefault("want", ECHO)
    if code != "denied":
        options["auth"] = b"secret"

    with pytest.raises(RemoteError) as caught:
        await connect(near, version="v1", **options)

    assert caught.value.code == code
    await asyncio.wait_for(served.wait_closed(), 10)
    assert made == []


async def test_the_right_secret_is_let_in() -> None:
    accepting, _ = acceptor(auth=lambda auth: hmac.compare_digest(auth or b"", b"secret"))
    near, far = await make_links("memory")
    await accepting.accept(far)
    connection, echo = await connect(near, version="v1", want=ECHO, auth=b"secret")
    assert await echo.echo("in") == "in"
    await connection.aclose()
    await accepting.aclose()


@pytest.mark.parametrize(
    "first",
    [
        Frame(Kind.CALL, 5, 1, encode_payload(["hello", {}])),
        Frame(Kind.RELEASE, 0, 0, encode_payload(1)),
        Frame(Kind.RETURN, 0, 1, encode_payload(None)),
        Frame(Kind.CANCEL, 0, 1),
    ],
)
async def test_any_frame_before_hello_closes_the_link(first: Frame) -> None:
    accepting, _ = acceptor()
    near, far = await make_links("memory")
    served = await accepting.accept(far)
    assert served is not None

    await near.write(PREAMBLE + pack_frame(first))

    await asyncio.wait_for(served.wait_closed(), 10)
    assert isinstance(served.end_reason, ProtocolError)


async def test_a_peer_that_never_says_hello_is_dropped() -> None:
    accepting, _ = acceptor(handshake_seconds=0.05)
    near, far = await make_links("memory")
    served = await accepting.accept(far)
    assert served is not None
    await near.write(PREAMBLE)

    await asyncio.wait_for(served.wait_closed(), 10)
    assert isinstance(served.end_reason, ProtocolError)
    await no_stray_tasks()


async def test_a_second_hello_ends_the_connection() -> None:
    accepting, _ = acceptor()
    near, far = await make_links("memory")
    served = await accepting.accept(far)
    assert served is not None
    connection, _ = await connect(near, version="v1", want=ECHO)

    offer = {"version": "v1", "max_frame": 65536, "grace_seconds": 0, "auth": None}
    with pytest.raises((RemoteError, Disconnected)):
        await connection.call(0, "hello", {"offer": {**offer, "want": "BootstrapEcho"}})
    await asyncio.wait_for(served.wait_closed(), 10)
    await connection.aclose()


async def test_connecting_to_nothing_fails_and_leaves_nothing_running() -> None:
    near, far = await make_links("memory")
    await far.close()
    with pytest.raises(Disconnected):
        await connect(near, version="v1", want=ECHO)
    await no_stray_tasks()

    near, far = await make_links("memory")
    with pytest.raises(TimeoutError):
        await connect(near, version="v1", want=ECHO, handshake_seconds=0.05, cancel_grace=0.05)
    await no_stray_tasks()


def test_the_source_version_follows_the_sources(tmp_path: Any, monkeypatch: Any) -> None:
    package = tmp_path / "wire_version_probe"
    package.mkdir()
    (package / "__init__.py").write_text("A = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    first = source_version("wire_version_probe")
    assert first == source_version("wire_version_probe")
    assert first.startswith("src-") and len(first) == 36
    (package / "extra.py").write_text("B = 2\n")
    second = source_version("wire_version_probe")
    (package / "extra.py").write_text("B = 3\n")
    assert len({first, second, source_version("wire_version_probe")}) == 3
    assert source_version("tau_wire") != source_version("tau_wire", "wire_version_probe")
    with pytest.raises(ValueError):
        source_version("no_such_package_anywhere")
