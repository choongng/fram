"""Helpers for tests of `tau serve`: a running server and a socket client."""

import json
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import anyio
from anyio.abc import SocketStream
from anyio.streams.buffered import BufferedByteReceiveStream

from rpc_helpers import ClientModel
from tau_coding.rpc import RpcSession
from tau_coding.rpc_serve import ServeInfo, ServeOptions, serve_session

Record = dict[str, object]


@contextmanager
def short_directory() -> Iterator[Path]:
    """Yield a directory whose path leaves room for a Unix socket address.

    pytest's own temporary paths can run past the hundred or so bytes one may
    have.
    """
    directory = Path(tempfile.mkdtemp(prefix="tau-"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@asynccontextmanager
async def serving(session: RpcSession, options: ServeOptions) -> AsyncIterator[ServeInfo]:
    """Run a server for the block; stop it, and wait for it, on the way out."""
    stop = anyio.Event()
    ready = anyio.Event()
    found: list[ServeInfo] = []

    def on_ready(info: ServeInfo) -> None:
        found.append(info)
        ready.set()

    async def run() -> None:
        try:
            await serve_session(session, options, stop=stop, on_ready=on_ready)
        finally:
            ready.set()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run)
        with anyio.fail_after(5):
            await ready.wait()
        try:
            if found:
                yield found[0]
        finally:
            stop.set()


class SocketClient:
    """A client of one connection, keeping every record it has read."""

    def __init__(self, stream: SocketStream) -> None:
        self._stream = stream
        self._lines = BufferedByteReceiveStream(stream)
        self.records: list[Record] = []
        self._ids = 0

    @classmethod
    async def connect(cls, path: Path) -> "SocketClient":
        return cls(await anyio.connect_unix(path))

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def send(self, record: Record) -> None:
        await self._stream.send(json.dumps(record).encode() + b"\n")

    async def send_line(self, line: str) -> None:
        """Send one line as it stands, a command or not."""
        await self._stream.send(line.encode() + b"\n")

    async def read(self) -> Record | None:
        """Read one record; None when the server has closed the connection."""
        try:
            with anyio.fail_after(5):
                line = await self._lines.receive_until(b"\n", 16 * 1024 * 1024)
        except (anyio.EndOfStream, anyio.IncompleteRead, anyio.BrokenResourceError):
            return None
        record: Record = json.loads(line)
        self.records.append(record)
        return record

    async def read_until(self, done: Callable[[Record], bool]) -> Record:
        """Read on to the first record that satisfies `done`."""
        while True:
            record = await self.read()
            assert record is not None, "the server closed the connection"
            if done(record):
                return record

    async def request(self, record: Record) -> Record:
        """Send a command and read on to its response."""
        self._ids += 1
        request_id = f"q{self._ids}"
        await self.send({**record, "id": request_id})
        return await self.read_until(
            lambda reply: reply["type"] == "response" and reply.get("id") == request_id
        )

    @property
    def events(self) -> list[Record]:
        return [record for record in self.records if record["type"] != "response"]


async def attach(client: SocketClient, model: ClientModel, *, resume: bool) -> str:
    """Attach on a fresh connection and return the mode the server chose."""
    await client.send({**model.attach_command(resume=resume), "id": "attach"})
    response = await client.read_until(
        lambda record: record["type"] == "response" and record.get("id") == "attach"
    )
    return model.attached(response)


async def follow(
    client: SocketClient, model: ClientModel, done: Callable[[Record], bool]
) -> Record:
    """Read on, applying each record to the model, to the first that satisfies `done`."""
    while True:
        record = await client.read()
        assert record is not None, "the server closed the connection"
        model.apply(record)
        if done(record):
            return record
