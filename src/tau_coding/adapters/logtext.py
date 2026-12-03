"""Text from outside, made safe for a log line.

A model's reply, a card's title or a file's name can hold anything, including
terminal escapes that would clear the screen or retitle the window when the
log goes to a terminal. `brief` shows such characters as escapes instead.
"""

from __future__ import annotations


def brief(text: str, limit: int = 160) -> str:
    """`text` on one line, with no control characters, cut to `limit`."""
    line = " ".join(text.split())
    line = "".join(
        ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in line
    )
    return line if len(line) <= limit else line[: limit - 1] + "…"


__all__ = ["brief"]
