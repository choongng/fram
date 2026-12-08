# tau-subagents

Claude Code-style autonomous subagents for [Tau](https://github.com/huggingface/tau),
ported from [pi-subagents](https://github.com/tintinweb/pi-subagents).

> **This copy runs only with the Tau it ships in.** It is a fork of
> tau-subagents that left its upstream at commit `e327c586`, and it is written
> against this repository's Tau: the workspace and its jobs, the loop and
> frontend entry points, project trust. It keeps no guards for other Tau
> releases and does not load on upstream Tau. Upstream's releases are at
> <https://github.com/rian-dolphin/tau-subagents>.

Gives the model an `agent` tool that delegates a task to a **subagent** — a
second, scoped Tau coding session running in-process with its own system
prompt, its own tool allow-list, and an in-memory transcript. Foreground
subagents block and return their final report as the tool result. Background
subagents return an id immediately and inject a `<task-notification>` into the
parent conversation when they finish, which starts a new turn automatically.

Also registers:

- `get_subagent_result` — poll a background agent, or `wait=true` to block for it
- `steer_subagent` — inject a message into a running (or queued) agent
- `stop_subagent` — end a running (or queued) agent, killing the tool it is in
- `/agents` — interactive menu over agent types, runs, and scheduled jobs
- `/subagents [on|off]` — switch the spawn tools off or on for the model
- an **agents strip** under the prompt (TUI mode): live subagent list with an
  embedded conversation viewer (see "The agents strip")

## Install

Nothing to install: Fram bundles this copy and loads it by default
(`FRAM_NO_SUBAGENTS=1` leaves it out). The implementation lives in
`src/tau_subagents/`; `pyproject.toml` declares the entry point via Tau's
extension manifest (`[tool.tau]
extensions = ["src/tau_subagents/extension.py"]`), so this directory is also
loadable from a checkout of the repository it ships in:

```bash
tau -e /path/to/checkout/vendor/tau-subagents
```

A checkout of upstream tau-subagents is a different program and does not load
on this Tau.

Beyond Tau, the extension takes a direct dependency on `textual`: the agents
strip and conversation viewer are extension-owned Textual widgets (see "The
agents strip").

## Use

Ask the model to delegate:

> Use a subagent to summarize this repository's architecture.

> Spawn an explore subagent to find where slash commands are registered,
> run it in the background.

`/agents` manages agents. In the TUI it opens an interactive menu (ported
from pi's showAgentsMenu): selecting a run opens its conversation viewer (see
"The agents strip"), falling back to a dialog submenu (view result / steer /
stop) on hosts without mounted components. pi's create wizard and settings
menu are not ported yet. Headless (print mode) it prints the plain-text list
instead.

`/subagents off` takes `agent` and the three tools that manage runs out of the
model's tool list and the system prompt, so it works alone. While agents are
still running or queued, only `agent` goes: those agents carry on, and the model
can still read, steer and stop them. `/subagents on` gives the tools back, and a
bare `/subagents` flips them. The switch stays across `/reload`, `/new` and
`/resume` for as long as the process runs, and can be made only between runs.

## The agents strip

The whole agent UI is owned by the extension as real Textual widgets
(`src/tau_subagents/ui/`), mounted through Tau's generic *component seam*
(`context.ui.components`: `set_slot_widget` / `open_main_view` /
`register_key_interceptor`). Tau core stays agent-agnostic — it only hosts
widgets.

In the TUI, spawning a subagent shows a strip under the
prompt (`AgentStripWidget`) listing `main` plus every queued/running agent (the
Claude Code pattern). Rows are deliberately quiet: a status glyph (a hollow
circle while running — the spinner/timer/token stats live on the agent
tool-call row in the main chat, not here) plus the agent type and description,
and for a running agent its phase (see "Live activity").

Navigation is focus-free (pi's fleet-list model): the strip never takes
keyboard focus — the prompt keeps it throughout, and a pre-dispatch key
interceptor drives the strip. `←` or `↓` at an empty prompt activates nav;
`↑`/`↓` then move the selection, `Enter` opens the selected agent's
conversation viewer, and `Esc` (or `↑` past the top, or typing any other key)
deactivates nav and returns the keys to the prompt. Clicking a row opens it
directly.

`Enter` opens the conversation viewer (`ConversationViewer`) in the main area
as a display-toggled view — the strip stays visible for peripheral fleet
awareness, and nav stays reachable while viewing: `←` re-enters the strip
(`↓` scrolls the viewer), so you can switch straight to another agent with
`↑`/`↓` + `Enter`, or select the `main` row and press `Enter` (or click it) to
close the viewer and return to the main transcript. The viewer renders the
run's live conversation (reusing Tau's own transcript rendering), carries a
header with label/status/detail, and embeds a steer composer: `Enter` opens
it, type + `Enter` sends a steering message, `Esc` cancels the composer. `x`
twice stops the run (a two-press guard), and `Esc`/`q` closes the viewer. Live
updates are push-based — the viewer subscribes to the run's change listeners
rather than polling. Finished agents leave the strip after a short linger;
`/agents` still reaches their transcripts. The agent tool-call row in the main
transcript shows a braille spinner and a live elapsed timer while the run
executes (Tau core behavior, driven by this extension's `render_call` lines),
plus a cumulative stats ticker (`2 turns · 5 tool uses · 41.2k tokens`)
streamed through Tau's tool-progress seam. When a foreground run finishes, the
row renders a completion card via the tool's `render_result` hook — status
glyph, stats line, and a `⎿` result preview (full result and transcript path
under Ctrl+O) — the same card family as background completion notifications,
so foreground and background finishes read alike. Background spawns confirm in
one line (`⎿ Running in background (agent-1)`).

Esc follows pi's parent-abort semantics: interrupting the main loop while a
foreground subagent runs cancels the child too (the run settles as
`∅ cancelled` — neutral, not failure-red — and stays reachable via `/agents`
and `get_subagent_result`). Background runs are untouched by Esc; they stop
only via the viewer's `x x`, the `/agents` menu, or session shutdown.

The UI installs defensively on every `session_start` (any stale controller is
torn down and fresh widgets mounted), so `/new`, `/resume`, and session
rebinds always land exactly one strip.

### Agents other extensions run

An extension that runs agents in processes of its own (a `tau -p` child, say)
can list them in the strip and `/agents` too, without importing this package. It
says on `tau.events` when each agent starts and ends:

```python
def setup_loop(tau):
    ...
    tau.events.emit(
        "subagents:external_start",
        {
            "source": "my-ext",  # the emitting extension's name
            "id": "build-1",  # unique among my-ext's runs
            "transcript": "/abs/path/to/the/agent/session.jsonl",
            "task": "Fix the failing build",  # optional: the run's description
            "role": "builder",  # optional: shown as its agent type
            "model": "some-model",  # optional
        },
    )
    ...
    tau.events.emit(
        "subagents:external_end",
        {"source": "my-ext", "id": "build-1", "ok": False, "problem": "ran out of turns"},
    )
```

`source`, `id` and `transcript` are required, as non-empty strings. The run is
listed as `my-ext:build-1`, so two extensions cannot reuse each other's ids and
none can take the id of an agent this extension spawned. `transcript` is the
agent's Tau session file and need not exist yet; give an absolute path, since a
relative one is resolved against the current directory when the start arrives.
The run is listed under its `role` (or `external`) and `task` (or `id`), and its
viewer follows the transcript as the other process appends to it, read in a
worker thread a few times a second.

Send the end once the agent is done, with `ok` set to `True` for success
(anything else is a failure) and an optional `problem`. An end for a run not
listed, or already ended, is ignored. A start for a `source` and `id` already
listed ends the old run and replaces it, as when an agent is resumed. Emit both
from the event loop's thread, as `setup_loop` handlers and tasks do.

These runs cannot be steered or stopped from here, since their process belongs
to the extension that started it, and no tool of this extension sees them. In
`/agents` a run offers its conversation, its result and Dismiss, which drops it
from the list (for a run whose end never came). At most 16 are listed as live at
once: a start past that ends the oldest live one. The last 30 finished ones stay
in `/agents`. They stay listed across `/new`, `/resume` and branching, since the
other process goes on running, and are dropped on quit and reload.
`src/tau_subagents/external.py` defines the channels (`EXTERNAL_START`,
`EXTERNAL_END`), the fields and the limits.

## Agent types

Three built-in types ship with the extension:

- `general` — full coding toolset, for research and multi-step tasks; does the
  work itself
- `explore` — read-only (`read` + `bash`), for searching and summarizing
- `fork` — a fork of the current conversation (see "Forking the conversation")

(Every `~/.tau` path in this README follows `TAU_HOME`, and every project
`.tau/` follows `TAU_PROJECT_DIRNAME`, as Tau's own do. Fram sets them to
`~/.fram` and `.fram`. Agent types, memory and settings are read there.
Preloaded skills and a child's credentials, extensions and user skills follow
the calling session's home instead, which differs only when a host gives the
session one of its own.)

Add your own as markdown files at `.tau/agents/<name>.md` (project) or
`~/.tau/agents/<name>.md` (user). The filename is the type name, the body is
the subagent's system prompt, and frontmatter supports the keys below.

The user's types are files of the machine Tau runs on. The project's are read
through the session's workspace, so they are found wherever the project is.
The `agent` tool's description is written when the extension loads, before
there is a project to read, so it lists the built-in and the user's types; a
"Project agent types" section of the system prompt lists the project's, and is
rewritten at each session start.

```markdown
---
description: Reviews code for security issues.
tools: read, bash
model: gpt-5.2
---
You are a security reviewer. Investigate the code you are pointed at and
report vulnerabilities with file references.
```

Project definitions win over user definitions with the same name. The name
`fork` is reserved — a `fork.md` file is ignored (fork behavior overrides
tools, model, and prompt assembly, so nothing in a definition file could
apply).

Agent-type frontmatter also supports:

- `max_turns` — non-negative integer soft turn limit (`0` = unlimited)
- `skills` — comma-separated skill names to preload (see below)
- `prompt_mode` — `replace` (default) or `append` (see below)
- `memory` — `user`, `project`, or `local` persistent memory (see below)
- `isolation` — `worktree` to run in an isolated git worktree (see below)

## Forking the conversation (`fork`)

`subagent_type: fork` spawns a child that **inherits the entire
conversation** (Claude Code's fork subagent, ADR 0005):

- the parent's system prompt, byte-identical;
- the parent's provider, model, and thinking level (`provider`/`model`/
  `thinking`/`isolated` params are rejected with an explanation, never
  silently dropped — the parent must not believe it spawned a cheaper
  model);
- the full toolset — children discover the same extensions as the parent,
  so the serialized tool pool matches and the prompt cache prefix is
  shared;
- the real message history, seeded into the child session as actual
  entries, not the text digest `inherit_context` builds.

The task prompt becomes the next user turn, wrapped in a `<fork_task>`
block.

> Fork the conversation to draft unit tests for the parser changes so far,
> in the background.

Notes:

- The in-flight `agent` call that spawned the fork is closed in the fork's
  copy with a neutral `(forked here …)` tool result.
- `resume` works on a fork like any other agent (its session stays live,
  with the seeded history and its own turns). `schedule` is rejected: a
  job fires later with no parent conversation to snapshot. Worktree
  isolation and foreground/background both work (foreground and resumable
  forks are deliberate divergences from Claude Code's one-shot,
  background-only forks).
- `inherit_context` is redundant for forks and ignored.
- Token figures are not comparable to other agent types: the inherited
  prefix bills as input on the fork's first turn.
- Provider, model, and thinking level are snapshotted at the tool call, so
  a queued fork runs what the parent had when it forked even if the parent
  switches `/model` or thinking level before the fork starts.
- The fork's output file records only its own messages
  (`inheritedMessages: N` marks the seeded prefix).

### Fork or `inherit_context`?

Both give a subagent the parent conversation. They are different tools.

| | `general` + `inherit_context` | `fork` |
|---|---|---|
| History | A text digest of the user and assistant turns. Tool calls and tool results are not included. | The real messages, complete. |
| System prompt | The prompt of the agent type. | The prompt of the parent. The bytes are identical. |
| Model, thinking | Free choice. | The parent's. Overrides are rejected. |
| Tools | The allow-list of the agent type. | The exact tool pool of the parent. |
| Prompt cache | Its own cache, cold at the start. | The cache of the parent, shared. |
| Resume | Works. | Works. |
| Schedule | Works. | Rejected: a job fires later with no conversation to fork. |

Use a fork when the task needs the full context on the same model. The
digest does not contain the file contents, the command output, or the
diffs that tool calls produced; a fork saw all of them. Use `general`
with `inherit_context` when a summary is sufficient, or when you want a
different or cheaper model — a fork cannot change the model.

## Worktree isolation

Pass `isolation: "worktree"` to the `agent` tool (or set it in agent-type
frontmatter, which wins) and the subagent runs inside a detached git worktree
of the current repo instead of your working tree. When the run finishes, any
changes are committed (`tau-agent: <description>`) and preserved on a
`tau-agent-<id>` branch in the base repo — the result tells you to
`git merge tau-agent-<id>`. Clean worktrees are removed without a trace.
Isolation is strict: if the cwd is not a committed git repo, the spawn fails
rather than silently running unisolated. Worktree agents cannot be resumed —
their working directory is removed when the run finishes.

## Output files

Every run streams its child transcript as JSONL to a durable directory
under the Tau home:

    ~/.tau/subagents/<cwd-slug>-<hash>/<session>/tasks/<agent-id>.jsonl

(first entry is the prompt; new messages are flushed when a tool starts and
after each turn, so the call a long tool is running is on disk while it runs,
and resumed runs append to the same file). Each entry's `timestamp` is when
its message was created, not when it was flushed. The
project directory name matches Tau's own `~/.tau/sessions/` naming, but the
files live outside `sessions/` so Tau's session index never sees them. The
path is shown in background spawn results (`Output file: ...`), in completion
notifications (`<output-file>` tag), and in `get_subagent_result` output, so
you can `tail` a long-running agent from outside the conversation.

Transcripts are retained indefinitely by default. Set
`transcriptRetentionDays` to a positive number to run a retention sweep on
session start and delete older transcripts. Set it to `0` to opt out of durable
storage entirely — transcripts then go to the old per-uid location in the
system temp directory. `TAU_SUBAGENTS_DIR` overrides the durable root
(useful for tests or a relocated Tau home).

## Per-agent memory (`memory:` frontmatter)

Set `memory: user|project|local` on an agent type to give it a persistent
memory directory:

    user      ~/.tau/agent-memory/<name>/         on the machine Tau runs on
    project   .tau/agent-memory/<name>/           in the project's workspace
    local     .tau/agent-memory-local/<name>/     in the project's workspace

At spawn, a memory block is injected into the child's system prompt (before
any preloaded skills) showing the first 200 lines of `MEMORY.md` and
instructions to keep it as an index linking to detail files. Agents whose
toolset can write (has `write` or `edit`) get read-write memory — the
read/write/edit tools are ensured; read-only toolsets get a read-only memory
block. A user-scope directory is created for an agent that can write. A
project or local one is not: it is read through the workspace, which makes the
folders above a file when the agent first writes one there. A memory
directory that is a symbolic link is refused in every scope.

## Run records

Every terminal transition (completed, turn_limit, aborted, error, cancelled —
including resumes) appends a compact `subagents:record` entry to the parent
session log (id, type, description, status, result, error, turns, tool
calls), so subagent history survives session resume. Persistence is
best-effort and never fails a run. Records and notification cards written
before the `turn_limit` rename carry `steered`; the renderers still read it as
a turn-limit finish.

## Skills (`skills:` frontmatter)

Children always inherit Tau's native skill discovery: every subagent session
discovers skills on its own (`~/.tau/skills/`, `~/.agents/`, and the child
cwd's `.tau/skills/`) and gets an `<available_skills>` index in its prompt
plus on-demand skill expansion. The `skills:` frontmatter layers on top of
that:

- `skills: foo, bar` — preloads the named skills' full bodies into the child's
  system prompt as `# Preloaded Skill: <name>` sections (a missing name becomes
  a `(Skill "<name>" not found)` placeholder), so the child doesn't have to read
  them on demand. The skills are the ones the calling session finds
  (`tau.context.skills`, under its project trust), the same ones `/skill:<name>`
  finds there. Native discovery is turned off for such agents (matching pi,
  which sets `noSkills` for named preloads so the same skill isn't both
  preloaded and indexed) — the child gets exactly the named skills. A child with
  discovery off still finds the skills, so an agent it spawns can preload them
  too.
- `skills: true` (or `*` / `all`) — pins the child's resource discovery
  (skills **and** project context files such as AGENTS.md) to the **parent**
  working directory. This only makes a difference under
  `isolation: worktree`, where default discovery would otherwise resolve
  against the worktree copy — e.g. uncommitted project skills would be
  invisible to the isolated child.
- `skills: none` / `false` — disables the child's skill discovery entirely
  (no `<available_skills>` index, no `/skill:` expansion).

In `prompt_mode: append` the parent prompt prefix already carries the
parent's skill index verbatim.

## Provider, model, and thinking overrides

The `agent` tool accepts exact `provider` and `model` IDs for the subagent. If
`provider` is omitted, the calling session's active provider is used; if `model`
is also omitted (and the agent type's frontmatter doesn't pin one), the calling
session's active model is used — so subagents naturally match the parent. This
also allows a child to use a different provider from its parent, provided that
provider is configured and authenticated in Tau. A different provider without a
`model` runs that provider's default model, not the parent's:

```json
{
  "provider": "openai-codex",
  "model": "gpt-5.6-sol"
}
```

The `agent` tool checks the provider, the model, and the credentials before it
reports the spawn, through the calling session (`tau.context.resolve_model`), so
it sees that session's provider settings and the providers extensions
registered. An unknown provider, a model that is not configured for the
provider, or a provider without credentials fails the call itself; the error
names the providers the session can use (configured ones with credentials, and
ones extensions registered, which Tau checks no credentials for) and, for a bad
model, the configured models. No run starts. The parent's own provider skips the
credential check, because the parent is using it. The same check runs when a
`schedule` is created. The tool schema tells the model to omit `provider` and
`model` unless the user named one, and never to guess.

The check needs the calling session's provider settings. A host that embeds Tau
and makes a session with a provider name but no settings (the CLI always has
them) can spawn only on the session's own model: an agent type's `model:` on
that provider fails with "Provider is not available", because there are no
settings to check it against.

A failure that the check cannot see (for example, an OAuth token that is
rejected at request time) still ends the run as `error`. When the run fails
before its transcript starts, the output file gets a stub: the prompt and an
`error` entry.

The tool also accepts `thinking` (one of `off`, `minimal`, `low`, `medium`,
`high`, `xhigh`; default `medium`). Agent-type frontmatter `model:` and
`thinking:` win over the corresponding tool params, matching pi's precedence.
Note: a typo'd frontmatter `thinking:` value is silently ignored (falls back to
the param/default), unlike the tool param, which errors.

None of these apply to `fork`, which always runs the parent's provider,
model, and thinking level (see "Forking the conversation").

## `prompt_mode: append`

By default (`replace`) the agent body becomes the child's base system prompt.
With `prompt_mode: append` the child instead keeps the parent session's full
system prompt as a byte-identical prefix, followed by a sub-agent bridge block
(tool-usage etiquette), an `<active_agent name="..."/>` tag, an environment
block (cwd, git branch, platform), the agent body wrapped in
`<agent_instructions>`, and any preloaded skill sections. This makes the child
behave like the parent with extra instructions layered on. If the parent
prompt is unavailable, append mode falls back to replace-mode assembly.

## Join modes (background notification batching)

`defaultJoinMode` in settings controls how background completion notifications
are delivered:

- `smart` (default) / `group` — background agents spawned within a 100ms
  window form a group; their completion notices are consolidated into one
  "Background agent group completed" message. If some members are still
  running 30s after the first finishes, a partial notification is sent
  (`(partial — others still running)`) and the stragglers re-group on a 15s
  cadence until everyone reports.
- `async` — never batched; every agent notifies individually (one
  `<task-notification>` follow-up each).

Foreground agents never join groups. Members whose results were already read
via `get_subagent_result` are skipped at delivery time. Groups need at least
two members — a lone background agent always notifies individually.

All completion notifications (individual and group) are held for 200ms before
delivery; reading the result with `get_subagent_result` inside that window
cancels the now-redundant notification.

After the hold the user gets a toast at once. What the model gets depends on
whether the parent is working:

- **Idle** — the notice is sent straight away and starts a parent turn.
- **Mid-run** — the notice waits for the parent's next `turn_end` and goes in
  as *steering*, which Tau drains at that same boundary. The parent sees the
  result before its current run ends, rather than after it (which is what a
  follow-up would mean: a parent looping on tool calls could otherwise work
  for many turns without learning that an agent had failed). A notice that
  arrives after the parent's last `turn_end` goes out when the run settles.

Each notice is checked again at the moment it is sent: if `get_subagent_result`
(or `stop_subagent`) has already returned that run's final status to the
parent, the notice is dropped rather than repeated. Tau has no API to take back
a message once it is queued, so a notice already handed to Tau is not
suppressed by a later read; holding it in the extension until the turn
boundary keeps that window as short as possible. Stall notices are not
terminal, so they stay ordinary follow-ups.

## Usage reporting

Results include usage stats: tool uses, tokens, an estimated context size,
and run duration. They appear in the foreground completion line
(`Agent completed in <X>s (<N> tool uses, <K> tokens).`), the
`get_subagent_result` header (`Usage:`), and the `steer_subagent`
confirmation's `Current state:` line. Task notifications deliberately omit
usage — they stay minimal (id, description, status, turns, result) since
`get_subagent_result` repeats the stats and the TUI card renders them from
`details` outside the model's context. Turns are included as
`<turns>used/max</turns>` (just `used` without a limit) because they tell a
run that hit its limit from one that finished. The notification's `<result>` is
**fit-or-fetch**: included whole when it fits the cap (500 chars individual,
300 in group notices), otherwise replaced by a `<result-pending>` pointer to
`get_subagent_result` — never truncated, so the parent is never tempted to
act on partial output.

Token figures come in two flavors:

- **Real billed tokens** (`<K> tokens`) — from the usage
  fields on `AssistantMessage`, populated by Tau's provider adapters.
  Following pi's semantics, the lifetime total sums
  `input + output + cache_write` per assistant response; cache *reads* are
  excluded because each turn re-reads the whole cached prefix, so summing
  them would count the prefix once per turn (pi issue #38).
- **Context estimate** (`~<K> context tokens`) — Tau's
  deterministic chars/4 estimate of the child's current context size.

## Live activity

While an agent runs, its tool-call row in the transcript animates: a braille
spinner in place of the `▸` marker plus a live elapsed timer (Tau core's
pending-tool rendering). For richer live detail, open the agent's view from
the strip or `/agents` — per-event textual progress lines were deliberately
removed as transcript noise.

Each live run has a **phase**, set from the child's agent events:

| Phase | Meaning |
|-------|---------|
| `queued` | Waiting for a concurrency slot. |
| `awaiting_model` | A request is out and no response has started (time to first token). |
| `streaming` | The model is sending its response; tokens are estimated at 4 characters each until the billed usage arrives. |
| `in_tool` | A tool call is executing; with parallel tools, the most recently started one is shown. |

The phase and how long the run has been in it appear on the agent's strip row
(`survey · in bash 12s`), in the viewer header (ticking once a second), and on
the `/agents` running list.

## Notification rendering

Background completion notifications render as pi-style cards (status icon,
bold description, dim stats line with turns/tools/tokens/duration, collapsed
result preview, transcript path) instead of raw `<task-notification>` XML
bubbles — the raw XML still enters the model's context unchanged. Group
notifications stack one card per run.

## Concurrency and the background queue

Only **background** agents count toward a concurrency limit (`maxConcurrent`,
default 4). Foreground agents always start immediately. When the limit is
reached, further background spawns are **queued** FIFO — the tool reports the
agent as `queued`, and the run starts automatically as soon as a slot frees up.
Queued runs show up in `/agents` with status `queued`.

## Steering a running agent

`steer_subagent` sends a message to a running agent; it is delivered after the
agent's current tool execution and appears as a user message in the agent's
conversation. Messages sent to a **queued** agent (one with no live session
yet) are held and flushed the moment its session initializes. Typing inside
an agent's in-place view (see "The agents strip") and the `/agents` steer
dialog use the same path.

## Spotting and stopping a wedged agent

A tool that never returns (a shell command that hangs, a probe that never
converges) emits no events and ends no turn, so turn limits never fire and a
steering message never arrives. For a running agent, `get_subagent_result`
prints how long it has run, its phase and how long it has been in it (inside a
tool, streaming a response, or awaiting the model), how long since its last
event, and its tokens so far; after five quiet minutes it says the agent may be
wedged. The same facts come back as structured `details` on the tool result:
`agent_id`, `status`, `phase`, `phase_elapsed_s`, `current_tool`, `running_s`,
`last_event_s`, `tokens_so_far`, `turns`, `max_turns`, `tool_uses` and
`output_file`.

Pass `tools: N` (up to 20) to also list the agent's last N tool calls, oldest
first: the tool, its main argument (the command, path or pattern, cut at 80
characters), and whether it is running, finished (`ok in 2s`), failed, or was
cut off by a stop. The calls also come back as `details.recent_tools`. It works
on finished agents too.

The parent does not have to ask. When a **background** agent sends no events
for `stallNoticeSeconds` (default 900, fifteen minutes), the parent gets a
`subagent-stall` message, which starts a turn if it is idle, plus a warning
toast. The message names the agent, how long it has been quiet and what it
is inside, and points at `get_subagent_result`, `steer_subagent` and
`stop_subagent`. It fires once per quiet stretch: again only after the agent
has sent an event and gone quiet anew. The notice is on by default because a
wedged agent otherwise sits unnoticed until someone asks; fifteen minutes is
long enough that most builds and test suites finish first. Set
`stallNoticeSeconds` higher for slow tools, or `0` to turn it off. Foreground
agents get no notice: the parent is blocked on them and could not act on it.

`stop_subagent` ends it: it cancels the child session, which kills the tool in
flight (bash takes down its whole process group), and reports the aborted run
with a partial result. It waits up to five seconds for the run to wind down and
says so if the tool ignores cancellation. Stopping a queued agent cancels it
before it starts. Files the agent already wrote stay where they are. The
`/agents` menu's Stop action does the same thing.

A run that ends `aborted` or `cancelled` (a stop, the hard turn limit, Esc on
a foreground run, or the session ending) keeps a **partial result** in place of
a report: its last non-empty message, its last five tool calls with their
outcomes, and its transcript path. `get_subagent_result`, the stop result, the
notification and the persisted run record all carry it.

When the session ends (`/new`, `/resume`, a branch, or quit) while agents are
still running or queued, they are cancelled with partial results and a warning
toast names them. Tau has no hook that runs before a quit is committed, so the
extension cannot ask to confirm the quit; and on quit the UI is usually gone
before the toast can show.

## Turn limits (`max_turns`)

Pass `max_turns` to the `agent` tool (or set it in agent-type frontmatter, or
`defaultMaxTurns` in settings) to cap how many turns an agent runs. When the
limit is hit, the agent is steered with a wrap-up message. The message states
how many turns remain before the hard stop and tells the agent to start no new
work, commit or stage what is done, and then give its final report. If it keeps
going past that grace period (`graceTurns`, default 5), it is hard-cancelled.
An agent that wraps up within grace finishes with status `turn_limit`
(treated as success; it was called `steered` before); one that
has to be cancelled ends `aborted`. The completion notification carries
`<turns>used/max</turns>`, so the parent can see that the limit cut the run
short.

Precedence: agent-type frontmatter wins over the tool `max_turns` param, which
wins over `defaultMaxTurns` from settings.

## Empty final reports (`completed_no_report`)

The parent gets an agent's last message as its result. When that message is
empty (no text and no tool calls, e.g. only thinking), the agent is steered
once with a request for its final report and gets one more turn. If that
reply is empty too, the run ends with status `completed_no_report` (treated as
success) and its result is its last non-empty message, which may be a
mid-task remark rather than an answer. The notification then carries a
`<note>` saying so, with the transcript path, and the card shows
`completed (no report)`.

## Long final reports

Tau cuts a tool result that is too large for the parent's context, and a
report with a piece cut out misleads the agent that asked for it. Two things
keep a report whole:

- `agent` and `get_subagent_result` declare `output_window="whole"`, so a Tau
  that has that setting shows their results uncut up to its ceiling (1/8 of
  the parent's context window). On a Tau without the setting they load as
  before and Tau cuts as before.
- A completed agent whose final report is over 12,000 characters gets one
  more turn, with the message "Condense your report to under 8,000
  characters; keep every finding, drop narration. Reply with the condensed
  report itself; do not call tools." Its answer becomes the result, under a
  line giving both lengths and the path of the original, saved as plain text
  beside the output file (`<id>.report.md`). The result is the original
  report if that turn fails, if the agent calls a tool or goes on to another
  turn, or if its answer is under 300 characters or not under 12,000. The
  turn is not counted in the agent's turns, and the agent cannot be steered
  while it lasts. Agents that were stopped, failed or ran out of turns are
  not asked.

## Resuming a finished agent

Call the `agent` tool with `resume=<id>` and a new `prompt` to continue a
finished agent's session — its full conversation history is kept alive. Resume
always runs in the foreground and returns the new final answer inline. (Turn
limits are not re-enforced on resume.)

## Scheduling agents (`schedule`)

Pass `schedule` on the `agent` tool to run it later or repeatedly, ported
from pi's scheduler. Formats: 5-field cron (`0 9 * * 1` — numeric fields
only; `*`, lists, ranges, `*/n`; minimum granularity one minute), intervals
(`5m`, `1h`; minimum 5s), and one-shots (`+10m` relative or an ISO
timestamp). Scheduled spawns are always background, bypass the concurrency
queue, and deliver the normal completion notification; `schedule` is
incompatible with `resume`, `inherit_context`, and `run_in_background:
false`, matching pi. Jobs persist per session in
`~/.tau/subagent-schedules/<session_id>.json` (PID-locked, atomic);
missed fires are skipped, past one-shots are disabled. Manage jobs via
`/agents → Scheduled jobs` (list + cancel). Times are naive local time —
across a DST transition a fire can land up to an hour off.

The store is in the Tau home and not in the project, unlike pi's: a schedule
is a prompt the session runs later, so it is kept where nothing running in the
project can write one. It used to be at
`<cwd>/.tau/subagent-schedules/<session_id>.json`. A session that still has a
store there gets its schedules carried over the first time it starts, as long
as it has no store in the Tau home yet and its workspace is the Tau process
itself. The old file is left where it is and is never read again; delete it
when you like.

## Inheriting the parent conversation (`inherit_context`)

By default a subagent starts with fresh context. Pass `inherit_context: true`
on the `agent` tool (or set it in agent frontmatter; the param wins) to
prepend a digest of the parent conversation to the child's prompt, following
pi's design: user and assistant text turns as `[User]:` / `[Assistant]:`
lines (tool results are dropped as too verbose), wrapped in pi's verbatim
`# Parent Conversation Context` framing. The digest is captured at spawn
time, so queued background runs see the conversation as of the tool call.
Compaction summaries appear as `[User]` turns (Tau folds them into user
messages during replay) rather than pi's `[Summary]:` framing.

## Background jobs

The `jobs` tool starts a command that is not tied to the turn that started
it (`action: "spawn"`), and `list`, `log`, `wait` and `kill` follow it.
`/jobs` prints the same list, and `/jobs <id>` a job's state and the end of
its log. From a shell, `tau-job` reads and writes the same registry, which
is under the Tau home (`~/.tau/jobs/`, or `TAU_JOBS_DIR`).

A job outlives the session that started it. The tool asks the workspace to
keep each job (`Job.persist()`) and writes the token it gets back into the
session, so any later session can reach the job again: every action takes
the id of any job in the list, whichever session or shell started it. The
list marks the rows this session started. A finished job's record is kept
for `jobsRetentionDays` and then forgotten at a session start; a job that is
still running is never forgotten. Give a long job a time cap: nothing else
stops one that nobody is following.

## Settings

Settings are read from two JSON files and shallow-merged, project overriding
user (missing or malformed files are ignored):

    ~/.tau/subagents.json          user defaults, on the machine Tau runs on
    .tau/subagents.json            project overrides, read through the workspace

| key | type | default | meaning |
|---|---|---|---|
| `maxConcurrent` | int 1–1024 | 4 | max concurrent background agents |
| `defaultMaxTurns` | int 0–10000 | unlimited | default turn limit (`0` = unlimited) |
| `graceTurns` | int 1–1000 | 5 | extra turns allowed after the soft limit |
| `defaultJoinMode` | `async`\|`group`\|`smart` | `smart` | background notification batching (see Join modes) |
| `transcriptRetentionDays` | int 0–3650 | unlimited | days to keep durable transcripts (`0` = temp-dir storage, no sweep) |
| `stallNoticeSeconds` | int 0–86400 | 900 | seconds a background agent may go without an event before the parent is told it may be stalled (`0` = off) |
| `jobsRetentionDays` | int 0–3650 | 30 | days a finished background job's directory is kept, swept at session start (`0` = never sweep; a running job is never swept) |
| `jobsLogMaxBytes` | int 0–1099511627776 | 0 | bytes a job's log may reach before its process group is killed (`0` = no cap) |
| `maxDepth` | int 1–64 | 3 | levels of sub-agents allowed below the session you started; a sub-agent at this depth cannot spawn another |

Out-of-range or wrong-typed values are silently dropped and the field keeps its
default.

## Notes and limits

- Children load extensions natively (pi parity), so subagents can spawn
  subagents — including this extension's own tools. Nesting stops at `maxDepth`
  levels (default 3): a child at that depth is given no `agent`,
  `get_subagent_result`, `steer_subagent`, or `stop_subagent` tool. A fork at
  that depth keeps the tools, since its tool pool must match the parent's, and
  its `agent` calls are refused with a message telling it to do the task itself.
  The limit is a backstop against a model that passes its task on instead of
  doing it; ordinary use does not reach it. Pass `isolated: true` on the `agent`
  tool to spawn a child without extensions (core tools only, no further
  spawning), pi's `isolated` param. Forks reject `isolated`. Child sessions
  never fire `session_start`, so a child's extension instance registers tools
  but starts no scheduler, UI, or retention sweep.
- Live activity while a subagent works is the spinner + elapsed timer on its
  tool row and the in-place view (see "Live activity").
- `/reload` rebuilds extension state; background runs in flight at reload
  time are orphaned.

## Tests

The tests need Tau's packages importable. The repo's own environment resolves
`tau-ai` from PyPI:

```bash
uv run pytest
```

Borrowing a Tau checkout's environment also still works:

```bash
uv run --project /path/to/tau pytest /path/to/tau-subagents/tests
```
