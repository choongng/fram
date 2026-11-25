"""Measure a coding session's tools in each workspace placement.

    uv run python scripts/bench_workspace_placement.py [--rounds N]

For `in_process` and `local_process` in turn, a session over a scratch
directory runs:

- small calls: the `read` tool on a one-line file, and `workspace.stat`, many
  times, for the cost of a call's round trip;
- a large edit: the `edit` tool changing one line near the end of a large file,
  which applies the edit and makes its diff;
- a large read: the `read` tool on a large file, and `workspace.read_file` of
  all of it.

Alongside each, a ticker on the session's event loop records the longest time
the loop went without running it: the longest stall a frontend sharing that
loop would see. Times are wall-clock, in milliseconds; each line gives the
median and the worst of its rounds.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import tempfile
import time
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

from tau_agent.session import JsonlSessionStorage
from tau_ai.fake import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths

PLACEMENTS = ("in_process", "local_process")
TICK_SECONDS = 0.001
LARGE_LINES = 100_000  # about 5 MB


class StallMeter:
    """Record the longest gap between ticks of a task on this event loop."""

    def __init__(self) -> None:
        self.longest = 0.0
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> StallMeter:
        self._task = asyncio.create_task(self._tick())
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._task is not None
        self._task.cancel()

    async def _tick(self) -> None:
        last = time.perf_counter()
        while True:
            await asyncio.sleep(TICK_SECONDS)
            now = time.perf_counter()
            self.longest = max(self.longest, now - last - TICK_SECONDS)
            last = now


async def _measure(
    rounds: int, operation: Callable[[], Awaitable[object]]
) -> tuple[list[float], float]:
    """The time of each round of `operation`, and the longest stall over all of them."""
    times: list[float] = []
    async with StallMeter() as meter:
        for _ in range(rounds):
            start = time.perf_counter()
            await operation()
            times.append(time.perf_counter() - start)
    return times, meter.longest


def _line(name: str, times: list[float], stall: float) -> str:
    median = statistics.median(times) * 1000
    worst = max(times) * 1000
    return (
        f"  {name:<24} median {median:9.3f}  worst {worst:9.3f}  longest stall {stall * 1000:8.3f}"
    )


def _tool(session: CodingSession, name: str):  # type: ignore[no-untyped-def]
    return next(tool for tool in session.tools if tool.name == name)


async def _bench(placement: str, directory: Path, rounds: int) -> list[str]:
    (directory / "small.txt").write_text("small\n")
    large = "".join(
        f"line {n:06d} of the large file, padded out a little\n" for n in range(LARGE_LINES)
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(directory / "session.jsonl"),
            cwd=directory,
            resource_paths=TauResourcePaths(
                root=directory / "home-tau", cwd=directory, agents_root=directory / "home-agents"
            ),
            workspace_placement=placement,  # type: ignore[arg-type]
        )
    )
    read = _tool(session, "read")
    edit = _tool(session, "edit")
    calls = iter(range(10**9))
    lines = [f"{placement}  ({LARGE_LINES} lines, {len(large) / 1e6:.1f} MB in the large file)"]
    try:
        # Warm both paths once, so the first call's imports are not counted.
        await read.execute("warm", {"path": "small.txt"})

        times, stall = await _measure(
            rounds * 10, lambda: read.execute(f"c{next(calls)}", {"path": "small.txt"})
        )
        lines.append(_line("read, one line", times, stall))
        times, stall = await _measure(rounds * 10, lambda: session.workspace.stat("small.txt"))
        lines.append(_line("workspace.stat", times, stall))

        edits: list[float] = []
        longest = 0.0
        for n in range(rounds):
            (directory / "large.txt").write_text(large)
            old = f"line {LARGE_LINES - 10:06d}"
            arguments = {"path": "large.txt", "edits": [{"oldText": old, "newText": f"edit {n}"}]}
            times, stall = await _measure(1, partial(edit.execute, f"c{next(calls)}", arguments))
            edits.extend(times)
            longest = max(longest, stall)
        lines.append(_line("edit, large file", edits, longest))

        (directory / "large.txt").write_text(large)
        times, stall = await _measure(
            rounds, lambda: read.execute(f"c{next(calls)}", {"path": "large.txt"})
        )
        lines.append(_line("read tool, large file", times, stall))
        times, stall = await _measure(rounds, lambda: session.workspace.read_file("large.txt"))
        lines.append(_line("read_file, large file", times, stall))
    finally:
        await session.aclose()
    return lines


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=20)
    rounds = parser.parse_args().rounds
    print(f"times in ms; {rounds} rounds ({rounds * 10} for the small calls)")
    for placement in PLACEMENTS:
        with tempfile.TemporaryDirectory() as scratch:
            for line in await _bench(placement, Path(scratch), rounds):
                print(line)


if __name__ == "__main__":
    asyncio.run(main())
