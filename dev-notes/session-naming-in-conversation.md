# Naming a session from inside its conversation

## What changed

A new session used to be named by a standalone request: its own system prompt,
no tools, and the first message, sent alongside the first reply. Now the name is
asked for after the first run has settled, as the conversation's next request
plus one question (`SESSION_NAME_REQUEST`). The reply is used only for its text
and is never added to the conversation or the session file.

## Why

On a local server with one slot, the standalone request went first. It took the
slot, so the first reply waited behind it, and it replaced the conversation's
cached prompt. A stalled server could hold the reply for minutes over a title.

Asked inside the conversation, the request starts from the prefix the server has
just cached, so it costs the question plus a few output tokens. Afterwards the
cache holds the conversation plus that short tail, and the next real turn reuses
everything up to the end of the conversation. Hosted providers with prompt
caching read the same cached prefix.

## How it works

- `CodingSession.prompt` starts `_start_auto_naming` once the session's first
  run, the one that began with no user message in the conversation, has settled
  and completed. Follow-up and steering messages it delivered do not stop it. A
  first run that is closed or raises before it completes sends no request and
  writes the local fallback name.
- `_generate_session_name` builds the request the way `_continuation_summary`
  does: the harness's system prompt, tools, `provider_context` messages and
  session id. Tools stay in so the prefix matches. A reply that calls a tool, or
  a request that does not fit the window, gives no name.
- The next prompt, continue, compaction, reload, session adoption and close call
  `_stop_auto_naming`, which writes the local fallback name and then cancels the
  request. The name is written there, not in the task, because a task cancelled
  before its first step runs none of its code.
- `wait_for_session_name` lets print mode wait before closing, for at most
  `PRINT_MODE_SESSION_NAME_TIMEOUT_SECONDS`, then stop the request. The local
  session client uses it to publish the snapshot again when the name lands,
  since nothing else would.

## Limits

The request has to keep the conversation's own model settings to match its
prefix, so thinking cannot be switched off for it: a reasoning model may think
before it answers. A later option could name sessions with a dedicated small
model in a standalone request instead.

The request is cheap only with a prompt cache: without one, the whole
conversation is sent again. Its usage is not recorded in the session stats.

## How to test it

- `uv run pytest tests/test_coding_session.py -k nam`
- `uv run pytest tests/test_session_client.py -k name_asked`
