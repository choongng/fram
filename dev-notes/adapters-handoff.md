# Adapters: hand-offs and workspaces

Build notes for the step after the adapters host (`adapters-host.md`), from the
designs in `dev-notes/design/adapters-handoff.md` and
`dev-notes/design/adapters-workspace.md`. Private to Fram for now.

## What was added

- **Event ids.** Each event in an envelope has an `id`, `<wake>.<n>`, and a
  steered envelope continues its wake's numbering. A run keeps what it delivered
  by id (`_Run.delivered`), so a host tool can name an event the model saw.
- **`PrivateScopes`** in `tau_exec.adapters`: an optional protocol for an
  adapter that can reach one of its users alone (`private_scope(user)`) and post
  the host's text there literally (`send(ref, text)`).
- **Hand-offs** in `tau_coding.adapters.handoff` and the host:
  - `SessionPlan.hand_off` names the event kinds whose requests may be handed
    off; the run then gets the host tool `hand_off(message, task)`;
  - the host maps the event's sender through the correlation table, opens the
    adapter's private scope for them and checks it is theirs alone, saves a
    `handoff.json` there with a fresh four-character code, and sends the
    question;
  - only that user's `yes <code>`, as a message or mention in that scope,
    records a `handoff` event and wakes the scope engaged with the reply,
    whatever its policy would route. Into a live run, both are steered as one
    envelope.
- **Workspaces** in `tau_coding.adapters.workspace`:
  - `workspace = "..."` on a principal in `principals.toml`;
  - `SessionPlan.workspace` asks for the tools `ws_read`, `ws_write`, `ws_edit`
    and `ws_list`, offered only when the scope's audience is one principal who
    has a workspace;
  - `ConfinedWorkspace` is the one place a path is checked.

## Why it is shaped this way

A shared thread is planned as its channel, so a request needing the sender's own
reach or files cannot be done there (`adapters.md` section 9). Handing it off
keeps that rule and still serves the request: the work runs where only the
sender sees it, and only after they confirm it there.

The confirmation is the host's, not a model's. No model can make a `handoff`
event, and neither can an adapter: the host drops one an adapter reports. The
code binds the reply to the question the person read, so a bare "yes" to
something else, or to an older question, does nothing. A "yes" with a wrong or
expired code is answered and not routed, so the private robot never acts on the
thread robot's reading unconfirmed.

Every refusal reads the same to the thread's model, an adapter's own errors
included, so the channel does not learn why one failed. It can still tell
success from refusal.

A workspace must be a dedicated clone, because writing a file is running code
later (a test, a build file, a hook, an agent's instructions). The tools refuse
any path through `.git`, and any write that could assemble a bare repository (a
`HEAD`, or a file beside one), and the host refuses a workspace that overlaps
its own state, Fram's home, Fram's source or the Python it runs on. There is no
shell. The person reviews the clone by reading its diff, never by running,
testing or committing in it (`adapters-workspace.md` section 2).

## How it maps to Pi

Pi has neither; both sit in the coding-agent layer, beside the adapter host. The
harness is unchanged: a hand-off is a host tool and a backlog event, and a
workspace is four more `AgentTool`s.

## Crash safety

- The `handoff` event is appended before `handoff.json` is deleted. A reply read
  again after a crash finds the event in the backlog or, once a resumed run
  delivered it, in the transcript, and adds no second one.
- A question that cannot be sent deletes its pending hand-off, but only if it is
  still that one.
- A confirmation for a run still waiting for a slot makes that run engaged.

## How to test it

```sh
uv run pytest -q tests/test_coding_adapters_handoff.py \
  tests/test_coding_adapters_workspace.py
```

They run against the fake chat of `tests/test_coding_adapters_host.py`, with a
`DmChat` that adds a direct message per user, and a correlation table.
