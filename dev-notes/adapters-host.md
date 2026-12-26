# Adapters: the registry and the host

Build notes for phases 3 to 5 of the adapters design
(`dev-notes/design/adapters.md`). Private to Fram for now.

## What was added

- `tau_exec.adapters` holds what runs beside a resource:
  - the plain data an adapter reports: `ScopeRef`, `Sender`, `InboundEvent`,
    `Grant`, `Audience`;
  - the `Adapter` and `ScopeHost` protocols;
  - `AdapterRegistry`, which refuses a credentialed adapter unless it was built
    with `allow_credentialed=True`;
  - `ScopeTools`, a scope host built from async functions, for adapter authors.
- `tau_coding.adapters` holds what runs beside the model:
  - `Policy`, with `route(event, scope) -> Record | Wake | Drop` and
    `plan(scope, mode) -> SessionPlan`;
  - `ScopeStore`, the scopes' state under `<tau home>/adapters/`;
  - escaped envelopes, as `CustomMessage(custom_type="adapter_event")`;
  - `AdapterHost`, which polls, routes and runs scope sessions.

## How a wake runs

1. `poll_once` asks each adapter for its events after the saved cursor.
2. `dispatch` asks the scope's policy where each event goes. `Record` appends it
   to the scope's backlog. `Wake` appends it and starts a run, or steers it into
   the scope's run if one is going.
3. The run asks the policy for a `SessionPlan`, asks the adapter for a scope
   host with the plan's grant, and builds a plain `AgentHarness`. Its tools are
   the scope host's and the decision tools (`engage`, `decline`, `close`), and
   nothing else.
4. The run prompts with one envelope holding the backlog. Each message of the
   run is appended to the scope's transcript as it ends. The backlog is cleared
   once the envelope is saved.
5. When the run ends, the scope host is closed. A triage run that made no
   decision leaves the scope `declined`.

`scope.json` marks a run `unfinished`, with its mode, from the moment it is
started (before the adapter's cursor is saved), and `resume_unfinished` wakes
such scopes again in that mode when the host starts. A run that ends on a model
or provider error stays unfinished and is recorded in `AdapterHost.failures`.

## Choices worth knowing

- Scope sessions are `CodingSession`s from the host's `InstanceFactory`
  (`adapters/instances.py`), made with `discover_resources=False`, so they load
  no user extensions, skills or settings, and have only the tools the host gives
  them. The session keeps the transcript and compacts it as it grows; nothing
  trims it. (Until the launch-config work, scope sessions were plain
  `AgentHarness`es and a run was given only the last 20 wakes.)
- A steered event stays in the backlog until its envelope is in the transcript,
  so a crash cannot lose it. One the run never reads is still there, and the
  scope is woken again. Delivered events are removed from the backlog by
  content, so events recorded meanwhile stay.
- The host saves an adapter's cursor only after its events are recorded. An
  adapter may report the same state twice, so policies must be idempotent. The
  save waits for the disk, which can take many seconds on a busy machine, so it
  runs in a thread, and an unchanged cursor is not saved at all. `poll_once`
  returns once the saves are done. A cancel does not stop a save that has begun.

## Principals, memory and the audience rule

Phase 5 adds three small modules.

- `principals.py` reads `<tau home>/adapters/principals.toml`, the hand-kept
  correlation table. The host reads it afresh for every run, so an edit takes
  effect at once. Adapters report only their own users' ids, and the host maps a
  scope's audience to principals by pairing each id with the adapter's name. An
  identity listed under two principals matches neither, and is logged. The
  policy is not shown who sent what: a scope is planned as itself.
- `reach.py` checks the audience rule after the adapter returns a scope host,
  before the run. A refused run is recorded in `AdapterHost.failures` and marked
  finished, since running it again would be refused again.
- `memory.py` gives a plan that asks for `memory=True` two tools, `recall` and
  `remember`, on the store of the scope host's audience. The store is a capped
  Markdown file named by a hash of the adapter's name and the audience key. The
  adapter names `memory` and `principals.toml` are refused, being the host's own
  paths.

## How to test it

```sh
uv run pytest tests/test_exec_adapters.py tests/test_coding_adapters_host.py \
  tests/test_coding_adapters_principals.py
```

The host tests use a fake chat adapter and `tau_ai.fake.FakeProvider`. They
cover triage and engagement, recording while declined, re-triage on a mention,
escaping, steering, resuming an unfinished run (in its mode, and one cut while
it waited for a slot), a run ending on a model error, a refused scope, trimming,
reserved adapter names, and two scopes kept apart. With a correlation table they
also cover the cases of the design's section 11: a direct message read for its
one member, with memory a shared channel never sees, and `requester` reach
refused in a shared channel and for an identity listed under two principals.
