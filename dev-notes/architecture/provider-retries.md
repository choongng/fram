---
title: "Provider Retry Events"
---

Tau retries transient provider failures in `tau_ai`, where HTTP status codes and
transport exceptions are visible. This keeps retry classification out of
`tau_agent` while still allowing the portable agent loop to surface progress.

## What Was Added

Provider adapters can emit `ProviderRetryEvent` before retrying a failed request.
The event includes the next attempt number, total attempts, delay, a
human-readable message, and structured diagnostic data.

`run_agent_loop()` maps that provider event to `RetryEvent`, a provider-neutral
agent event consumed by renderers and TUI adapters.

## Behavior

OpenAI-compatible, Anthropic, and OpenAI Codex subscription providers retry
transient status codes such as `408`, `409`, `429`, and `5xx` responses before
surfacing a final provider error. The default is two retries, for three total
request attempts.

The Anthropic and OpenAI Codex adapters also retry transient *in-stream*
failures. Both APIs can return HTTP 200 and then send an SSE error event. For
Anthropic, retryable error types are `api_error`, `overloaded_error`, and
`rate_limit_error`. Codex classifies `error` and `response.failed` events against
transient markers such as overloaded, service unavailable, rate limit,
internal/server errors, and timeouts.

When an in-stream error arrives before content or thinking deltas, the adapter
emits `ProviderRetryEvent` and reissues the request under the same `max_retries`
budget. Errors after partial content, and non-transient errors such as
`authentication_error` or `invalid_api_key`, stay terminal to avoid replaying
visible output or tool calls.

A stream can also just stop: the connection closes and no event says the reply
is complete. The adapters treat that as a failure, except that chat completions
keep text that arrived with neither marker, since some servers send neither.
Before any output the request is sent again, under the same budget. After some
output the reply ends as an error that says whether it was cut in its text or in
a tool call, and no tool call from it runs. Mistral's stream is complete at its
`finish_reason` or `[DONE]`, and Codex's at `response.completed`,
`response.incomplete` or another terminal event.

Backoff is short, exponential, and capped by `max_retry_delay_seconds`.
Cancellation is checked during the backoff delay so Escape/TUI cancellation does
not wait for the entire retry sleep to finish.

A server can also be silent in the middle of a request, and an adapter that
waits for its next line sees no cancellation. So the agent loop watches the
cancellation token itself while it waits for a provider's next event. A
cancelled reply ends at once as aborted, with the text that had arrived, and the
stream is closed.

## Rendering

Transcript and TUI renderers show retry progress as subtle status output. Final
text mode ignores retry progress and only prints the final assistant response or
final error.

## Boundary

`tau_agent` does not decide whether an HTTP response is retryable. It only
forwards `RetryEvent` as portable progress. Provider-specific details stay in
the adapter's `data` payload for diagnostics.

An adapter should report a failure as an error event. One that raises instead,
through a bug or a reply nobody planned for, does not end the run with an
exception: the loop turns it into an error reply, `Provider stream failed: ...`,
which is saved in the transcript like any other. The traceback goes to the
agent-calls log.

A server's JSON can be broken in ways that are not a `JSONDecodeError`: a number
of thousands of digits is a `ValueError`, and deep nesting a `RecursionError`.
Code that reads JSON from outside catches both.

To test:
`uv run pytest tests/test_loop_provider_stream.py tests/test_cut_provider_streams.py tests/test_unreadable_json.py`.
