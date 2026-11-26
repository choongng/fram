"""How long a connection's calls took to be answered, by method (`CallTimes`).

Sweeps 14 and 15 ran every tool call over the executor link and could not say
what the link cost. A connection given a `CallTimes` counts each call it sends,
by method, until its reply or its error.
"""

from __future__ import annotations

import asyncio

import pytest

from tau_wire import CallTimes, RemoteError
from wire_support import FunctionTarget, connected

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_a_summary_has_each_methods_count_mean_longest_and_total() -> None:
    times = CallTimes()
    times.record("read_file", 0.002)
    times.record("read_file", 0.004)
    times.record("exec", 1.5)
    times.record("stat", -0.001)  # a clock that stepped back counts as nothing
    assert times.summary() == {
        "exec": {"count": 1, "mean_ms": 1500.0, "max_ms": 1500.0, "total_ms": 1500.0},
        "read_file": {"count": 2, "mean_ms": 3.0, "max_ms": 4.0, "total_ms": 6.0},
        "stat": {"count": 1, "mean_ms": 0.0, "max_ms": 0.0, "total_ms": 0.0},
    }


async def test_a_connection_counts_its_calls_and_their_errors() -> None:
    async def add(a: int, b: int) -> int:
        return a + b

    async def slow() -> None:
        await asyncio.sleep(0.05)

    async def fail() -> None:
        raise RemoteError("refused", "no")

    times = CallTimes()
    served = FunctionTarget(add=add, slow=slow, fail=fail)
    async with connected(served=served, call_times=times, redact_errors=False) as (client, _):
        assert await client.call(0, "add", {"a": 1, "b": 2}) == 3
        assert await client.call(0, "add", {"a": 2, "b": 2}) == 4
        await client.call(0, "slow", {})
        with pytest.raises(RemoteError):
            await client.call(0, "fail", {})

    summary = times.summary()
    assert {m: s["count"] for m, s in summary.items()} == {"add": 2, "slow": 1, "fail": 1}
    assert summary["slow"]["max_ms"] >= 50


async def test_a_connection_with_no_collector_keeps_nothing() -> None:
    async def add(a: int, b: int) -> int:
        return a + b

    async with connected(served=FunctionTarget(add=add)) as (client, _):
        await client.call(0, "add", {"a": 1, "b": 2})
        assert client.call_times is None
