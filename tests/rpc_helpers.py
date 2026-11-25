"""An in-memory client for driving an `RpcConnection` in tests."""

import json
import math
from collections.abc import Callable

import anyio

Record = dict[str, object]


class WireClient:
    """The two ends a connection needs, with the test holding the other side."""

    def __init__(self) -> None:
        self._send, self._receive = anyio.create_memory_object_stream[str | None](math.inf)
        self.records: list[Record] = []
        self._changed = anyio.Event()

    def send(self, record: Record) -> None:
        """Send one command."""
        self._send.send_nowait(json.dumps(record))

    def close(self) -> None:
        """End the input, as a client that disconnects does."""
        self._send.send_nowait(None)

    async def read_line(self) -> str | None:
        return await self._receive.receive()

    def write_line(self, line: str) -> None:
        self.records.append(json.loads(line))
        self._changed.set()

    @property
    def events(self) -> list[Record]:
        """Return the records received that are not responses."""
        return [record for record in self.records if record["type"] != "response"]

    async def wait_for(self, done: Callable[[Record], bool], *, start: int = 0) -> Record:
        """Return the first record from `start` on that satisfies `done`."""
        with anyio.fail_after(5):
            while True:
                for record in self.records[start:]:
                    if done(record):
                        return record
                self._changed = anyio.Event()
                await self._changed.wait()

    async def response(self, request_id: str) -> Record:
        """Return the response to the command sent with this id."""
        return await self.wait_for(
            lambda record: record["type"] == "response" and record.get("id") == request_id
        )

    async def request(self, record: Record) -> Record:
        """Send a command and return its response."""
        request_id = str(record.setdefault("id", f"r{len(self.records)}-{id(record)}"))
        self.send(record)
        return await self.response(request_id)
