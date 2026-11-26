"""How long the calls a connection made took to be answered, by method.

A `Connection` given a `CallTimes` records, for each call it sends, the time
from sending it to its reply, its error, or the end of the connection. That
time is the work the peer did and the wire's own cost together; for a method
that does little work (a file stat, a read), it is mostly the wire's.

Kept cheap: a clock read when the call is sent and one when it is answered,
and three numbers per method. Nothing is kept per call.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MethodTimes:
    """The calls of one method: how many, and their total and longest seconds."""

    count: int = 0
    total: float = 0.0
    longest: float = 0.0

    def add(self, seconds: float) -> None:
        self.count += 1
        self.total += seconds
        self.longest = max(self.longest, seconds)


@dataclass
class CallTimes:
    """The calls made over one connection, or over several in turn."""

    methods: dict[str, MethodTimes] = field(default_factory=dict)

    def record(self, method: str, seconds: float) -> None:
        """Count one call of `method` that took `seconds` to be answered."""
        times = self.methods.get(method)
        if times is None:
            times = self.methods[method] = MethodTimes()
        times.add(max(0.0, seconds))

    def summary(self) -> dict[str, dict[str, float | int]]:
        """Each method's count, and its mean, longest and total in milliseconds,
        busiest first."""
        rows = sorted(self.methods.items(), key=lambda item: (-item[1].total, item[0]))
        return {
            method: {
                "count": times.count,
                "mean_ms": round(1000 * times.total / times.count, 3),
                "max_ms": round(1000 * times.longest, 3),
                "total_ms": round(1000 * times.total, 3),
            }
            for method, times in rows
        }
