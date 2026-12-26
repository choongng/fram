# Stall timer ramp and visible retries

A request sent after a long idle can reach a model server that is still loading
its weights. The server sends nothing, neither an error nor a first token, for
as long as the load takes. With a fixed stall window every attempt fails the
same way, and the session sits silent with no explanation. Two changes address
this: the stall timer ramps per attempt, and each retry is shown to the user.

## Stall timer ramp (`src/tau_ai/stall.py`)

The no-event wait doubles per attempt: 60, 120, 240, 480, then 600 s (the cap).
The first attempt still ends a stuck server quickly; the last retries outlast a
long cold load. `DEFAULT_OPENAI_COMPATIBLE_MAX_RETRIES` is 4, so a request gets
five attempts, enough to reach the cap.

`stream_stall_seconds(attempt)` computes the wait, and the retry loop in
`openai_compatible.py` reads it per attempt. `TAU_STREAM_STALL_SECONDS` replaces
the ramp with one fixed value for every attempt; `0` or `off` turns the timer
off.

## Retry status (`tau_agent` events)

`canonicalize_provider_stream` converts each `ProviderRetryEvent` a provider
adapter emits (`tau_ai`) to an `AssistantRetryEvent`
(`tau_agent.provider_events`), and the agent loop (`tau_agent/loop.py`) emits
that as the `ProviderRetryEvent` agent event in `tau_agent.events`. The event is
transient: it carries no assistant content and is not persisted. Consumers:

- The TUI adapter (`tau_coding/tui/adapter.py`) shows `… {message}` as a status
  line, like the auto-retry and compaction statuses.
- Print mode (`tau_coding/rendering/plain.py`) writes `… {message}` to stderr.
- JSON mode dumps it like every other event. Extensions can subscribe to the
  `provider_retry` event type (`tau_coding/extensions/api.py`).

Pi treats transport retries as internal to the provider; Tau forwards them as a
status event so a frontend can say why the agent is quiet.

## Retries after thinking, and cut-short streams

The transport retry in `openai_compatible.py` retries a dropped or stalled
stream only while the parser has emitted no content. Thinking used to count as
content, so a server that streamed reasoning and then went quiet ended the turn
as an error, though nothing had been said or done. Now the parsers keep two
flags: `emitted_content` (text or tool arguments) and `emitted_thinking`. A drop
after only thinking is retried once per request (`thought_drops`), and that
retry comes out of the same `max_retries` budget, so a hosted model is not
billed for its reasoning on every retry. The status reads `after thinking, then
<reason>`, so a log or a frontend can tell the case apart.

The retried attempt's partial thinking must not survive into the next one.
`canonicalize_provider_stream` ends and drops the open thinking block on a
retry, so the next attempt's content starts again at index 0; a client that
joins deltas by content index sees the block begin again, as the
`AssistantRetryEvent` docstring says. `cut_looping_reasoning`
(`tau_coding/reasoning_guard.py`) resets its loop detector and character count
on an `AssistantRetryEvent`, so the second attempt's thinking is neither added
to the first's budget nor taken for a repeat of it. The agent loop takes the
reply's time to first output from the attempt that was kept.

A chat completions stream can also close cleanly with neither `[DONE]` nor a
`finish_reason` (an empty one counts as none), as a server does when it drops a
request. `_ChatStreamParser.cut_short`, on the `_StreamParser` protocol, says
whether that happened before anything usable. (A Responses stream ends on its
own terminal event, so there `cut_short` is true whenever that event is missing,
and an answer under way ends as an error that keeps it.) With nothing but
thinking, the envelope raises `StreamCutShortError`, a
`httpx2.RemoteProtocolError`, and it takes the retry path of a dropped
connection with its own reason, `the stream ended before the model finished`.
With a tool call still being written, the reply ends as an error and the partial
call never runs. Text that arrived with neither marker is kept as the answer, as
before, since some servers send neither.

A finish reason can also say that the server gave up: DeepSeek's
`insufficient_system_resource` and `aborted`, and the `error` OpenRouter gives
for an upstream that failed (`INTERRUPTED_FINISH_REASONS`). Where an `error`
object comes with it, that is reported instead, as below. `cut_short` is then
true whatever arrived, text included, so the request is retried if nothing was
said and is an error that keeps the text if something was. `content_filter` with
no tool call is marked `length`, as it is on a Responses stream. Both carry a
`CONTENT_FILTERED` diagnostic, so an answer the filter stopped does not get the
output-limit follow-up: it had room left, and would be filtered again.

Some servers leave out a tool call's `index`, send null, or number every call of
a reply 0. A piece with a new id and a tool's name, after complete arguments,
then begins a call of its own (`_tool_call_for`). A new id alone does not, since
some servers send one with every piece.

Two server answers that used to look like a cut are errors in their own right. A
top-level `error` in a chat stream chunk becomes a `ProviderErrorEvent` with the
server's text, so `is_context_overflow_error` can match it; a 200 response with
a JSON content type (a server that ignored `stream: true`) is reported with the
body's error detail. Neither is retried.

Related, in the session rather than the transport: a reply that stops normally
with no text, no tool call and no reasoning (`guards.is_empty_reply`) is
followed up once a run with `EMPTY_REPLY_NUDGE`, the way a tool call written as
text is. Redacted or signed reasoning counts as reasoning. The follow-up is
saved with `follow_up` delivery, is not queued on a cancel or on the run's last
turn, and is withdrawn if the run ends before sending it.

## Testing

`tests/test_stream_stall.py` covers the ramp, the override and the attempt
count; `tests/test_provider_retry_surface.py` covers the conversion, the loop,
the renderer and the adapter. The exact-sequence retry tests in
`tests/test_tau_ai.py` include the `assistant_retry` entries, and cover the
retry after thinking. `tests/test_openai_stream_cut_short.py` covers cut-short
streams and `tests/test_session_empty_reply.py` the empty-reply follow-up.

To see it, point a provider at a model server that is still loading weights.
Each attempt reports
`… Retrying provider request 2/5 after the server sent nothing for 60 s in 0.25s.`
while it waits.
