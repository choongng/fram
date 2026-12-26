"""Shared retry helpers for provider adapters."""

from __future__ import annotations

import ssl
from asyncio import sleep

import httpx2

from tau_agent.types import JSONValue
from tau_ai._provider_events import ProviderRetryEvent
from tau_ai.provider import CancellationToken

RETRY_POLL_SECONDS = 0.05
RETRY_BASE_DELAY_SECONDS = 0.25

# Transport failures that are safe to retry before any content is emitted.
# httpcore2's anyio backend only maps ssl.SSLError during the TLS handshake (to
# ConnectError), so post-handshake record errors such as
# SSLV3_ALERT_BAD_RECORD_MAC escape as raw ssl.SSLError.
RETRYABLE_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (httpx2.HTTPError, ssl.SSLError)

#: Why a stream that ended before the model finished, with nothing said, is
#: retried, and the error once retries run out.
STREAM_CUT_SHORT = "the stream ended before the model finished"

#: The error for a stream that ended while a tool call was being written.
STREAM_CUT_IN_TOOL_CALL = "the stream ended in the middle of a tool call"

#: The error for a stream that ended, unfinished, after answer text. The text
#: stays on the errored message.
STREAM_CUT_IN_ANSWER = "the stream ended before the model finished its answer"


class StreamCutShortError(httpx2.RemoteProtocolError):
    """A stream ended before the model finished (a chat stream with no `[DONE]`
    and no finish reason, or one that says the server gave up, a Responses
    stream with no terminal event), before any answer. Retried like a dropped
    connection."""

    def __init__(self) -> None:
        super().__init__(STREAM_CUT_SHORT)


def retry_delay_seconds(attempt: int, *, max_delay_seconds: float) -> float:
    """Return an exponential retry delay capped by provider config."""
    if max_delay_seconds <= 0:
        return 0.0
    base_delay = min(RETRY_BASE_DELAY_SECONDS, max_delay_seconds)
    return float(min(max_delay_seconds, base_delay * (2**attempt)))


def provider_retry_event(
    *,
    attempt: int,
    max_retries: int,
    delay_seconds: float,
    reason: str,
    data: dict[str, JSONValue] | None = None,
) -> ProviderRetryEvent:
    """Build a provider-neutral retry progress event."""
    next_attempt = attempt + 2
    max_attempts = max_retries + 1
    delay_suffix = f" in {delay_seconds:g}s" if delay_seconds else ""
    return ProviderRetryEvent(
        attempt=next_attempt,
        max_attempts=max_attempts,
        delay_seconds=delay_seconds,
        message=(
            f"Retrying provider request {next_attempt}/{max_attempts} after {reason}{delay_suffix}."
        ),
        data=data,
    )


async def wait_for_retry(
    delay_seconds: float,
    *,
    signal: CancellationToken | None,
) -> bool:
    """Sleep before a retry while allowing cancellation to interrupt backoff."""
    if delay_seconds <= 0:
        return signal is None or not signal.is_cancelled()

    remaining = delay_seconds
    while remaining > 0:
        if signal is not None and signal.is_cancelled():
            return False
        step = min(RETRY_POLL_SECONDS, remaining)
        await sleep(step)
        remaining -= step
    return signal is None or not signal.is_cancelled()
