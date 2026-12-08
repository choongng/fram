# Messages kept out of the model's context

## What was added

An extension can add a custom message that the person sees and the session
saves, but that the model never reads. It passes `exclude_from_context=True` to
`send_custom_message`. On an idle session, a message sent with
`trigger_turn=False` joins the conversation at once, through
`CodingSession.append_custom_message`, without starting a run.

## Why

A prompt handler often answers the person itself: it runs a command and shows
the output. Some of that output belongs in the conversation, so that the model
can use it later. Some of it is only for the person, such as a long listing or a
note to self. Before this, every custom message was sent to the model.

## How it works

- `CustomMessage.exclude_from_context` is `True` or `None`, never `False`, so
  the saved entry carries the field only when it is set. `CustomMessageEntry`
  has the same field, and loading a session restores it.
- `provider_context` in `tau_agent/loop.py` drops these messages, so no turn
  sends them. Everything else that hands the conversation to a model leaves them
  out too: the compaction summary request, the `/tree` branch summary (with a
  model or the fallback without one), the `history` tool's search, and the
  context-size estimate.
- `append_custom_message` adds the message to the conversation at once and saves
  it in the background, in the order such messages were added. The next action
  that writes the session, and closing it, wait for that save. The message is
  shown with the events of the next prompt. A message added before `/new`,
  `/resume` or a `/tree` move is not shown in the conversation that replaces it.
- While a run is going on, `append_custom_message` refuses, and the extension
  runtime queues the message for the run instead.

## How it maps to Pi

Pi's `sendMessage` with `triggerTurn: false` adds a message without starting a
turn. Pi has no flag that keeps a message from the model; Tau adds one, and
keeps the filter in the one function that builds what a turn sends.

## How to test it

`uv run pytest tests/test_prompt_cells.py` covers the filter, saving and
reloading, compaction, the branch summary, the estimate, and a new session.
