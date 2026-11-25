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


def reconstruct_transcript(snapshot: Record, events: list[Record]) -> list[object]:
    """Return the transcript a client holds: a snapshot, and the events after it.

    This is the whole rule a client needs. A record numbered at or below the
    snapshot's `seq` is already in the snapshot.
    """
    messages = list(snapshot["messages"])  # type: ignore[call-overload]
    seen = snapshot["seq"]
    for event in events:
        if event["seq"] <= seen:  # type: ignore[operator]
            continue
        seen = event["seq"]
        if event["type"] == "message_end":
            messages.append(event["message"])
    return messages


class GatedProvider:
    """A provider that replays streams and can be held before any one event.

    `hold_before(n)` makes the provider wait before it yields its nth event,
    counted over all its streams from 0. `held` is set when it gets there and
    `release()` lets it go on.
    """

    def __init__(self, streams: list[list[object]]) -> None:
        self._streams = [list(stream) for stream in streams]
        self._yielded = 0
        self._hold_before: int | None = None
        self.held = anyio.Event()
        self._released = anyio.Event()

    @property
    def event_count(self) -> int:
        return sum(len(stream) for stream in self._streams)

    def hold_before(self, index: int) -> None:
        self._hold_before = index

    def release(self) -> None:
        self._released.set()

    async def stream_response(self, **kwargs: object):  # type: ignore[no-untyped-def]
        del kwargs
        stream = self._streams.pop(0) if self._streams else []
        for event in stream:
            if self._yielded == self._hold_before:
                self.held.set()
                await self._released.wait()
            self._yielded += 1
            yield event
