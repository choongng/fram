# Agents other extensions run, in the agent strip

## What was added

tau-subagents now lists agents it did not start. Another extension that runs an
agent in a process of its own emits `subagents:external_start` on `tau.events`
when the agent starts and `subagents:external_end` when it ends, each with its
own name as `source` and the agent's `id`. The start names the agent's session
transcript. The run then shows in the agent strip and in `/agents` like a
spawned one, and its conversation viewer follows the transcript as the other
process writes it.

## Why

An extension that runs its agents as separate `tau -p` processes (to isolate
them, or to give each its own model and tools) had no way to show them. They
never pass through tau-subagents' manager, so the strip, the one place a person
watches agents work, stayed empty while they ran. Announcing them over the
shared event bus means the other extension does not import tau-subagents, and
nothing breaks when tau-subagents is not loaded: nobody listens on the channel.

## How it works

- `external.py` names the two channels and their fields, parses announcements
  (`source`, `id` and `transcript` are required; only `ok is True` is success; a
  relative transcript path is resolved when the start arrives), and holds
  `ExternalTranscript`, which reads a session JSONL file incrementally. It reads
  only whole lines past its last offset, since the writer's last line may be
  half-written, skips a line that does not parse or an entry that does not fit
  the session tree, and starts over when the file is replaced or truncated.
- A run is listed as `source:id`. Spawned agents are `agent-N`, so an external
  id can never shadow one, and two extensions cannot collide.
- `SubagentManager` keeps external runs in `_external`, apart from `_runs`. The
  agent tools, the stall notices and shutdown only ever see `_runs`, so nothing
  here can act on a process this extension does not own. `viewable_runs()`
  returns both, and the strip, `/agents` and the menu read that.
- While any external run is live, one task polls the transcripts every half
  second, reading each in a worker thread (`asyncio.to_thread`), and updates
  each run's turns, tool calls, current tool and last text. Turns and tool calls
  are counted over every entry in the file, so a compaction does not lower them.
- The end event marks the run finished, and the next poll gives it one last read
  for lines written just before the end. A start for a listed id ends the old
  run first, so a viewer open on it sees it end.
- A run whose end never comes would stay live and keep the poll going, so
  `/agents` offers Dismiss for external runs, and at most 16 are live at once: a
  start past that ends the oldest. The last 30 finished ones are kept.
- Live external runs stay listed across `/new`, `/resume` and branching, since
  the other process goes on running; quit and reload drop them.
- The menu and the viewer offer no steer or stop for an external run.

## How it maps to Pi

Pi's `pi.events` is the same shared bus; `tau.events` is its port. pi-subagents
has no notion of agents run elsewhere: this is an addition of the fork.

## How to test it

```bash
uv run python scripts/test_vendored_subagents.py tests/test_external.py
```

`tests/test_external.py` covers the announcements, the reader (half-written and
bad lines, compaction), the manager from start to end, replacement, the caps,
Dismiss, the menu, strip and viewer, and the events going through Tau's real
extension runtime to `/agents`, including a session switch.
