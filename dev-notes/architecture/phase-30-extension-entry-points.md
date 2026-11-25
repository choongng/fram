---
title: "Phase 30: three extension entry points"
---

Phase 30 replaces the one function an extension used to define, `setup(tau)`,
with three: `setup_loop`, `setup_executor` and `setup_frontend`. Each is called
with its own, smaller API object. This is step P0e of the disaggregation design
([design doc](../design/disaggregation.md), decisions D9, D10, D12, D19 and
section 8). The [phase 21 note](phase-21-extensions.md) describes the extension
system this changes; where the two disagree about entry points, this note is the
current one.

## Why it exists

The design splits a Tau session into three places that may one day be three
processes: the loop that talks to the model, the executor that owns the files
and runs the commands, and the frontend that draws. `setup(tau)` assumed they
were one. It handed an extension a single object, and with it a closure in which
a tool, a hook and a widget could share local variables.

An extension written that way cannot be taken apart later without rewriting it.
So the split is made now, while everything still runs in one process, and each
part of an extension is told only about its own place.

```text
setup_executor(api)   where the workspace is      tools that act on files
setup_loop(api)       beside the model's loop     hooks, prompt, providers,
                                                  commands, session tools
setup_frontend(api)   where the session is drawn  renderers, sidebar, widgets
```

## What was added

- **The loader** (`tau_coding/extensions/loader.py`) reads the three names from
  a module. A `LoadedExtension` carries whichever it found. A module with none
  is not loaded.
- **Three API classes** (`tau_coding/extensions/api.py`): `LoopAPI`,
  `ExecutorAPI` and `FrontendAPI`. `ExecutorAPI` has `register_tool` and nothing
  else. `FrontendAPI` has `ui`, `events.on`, `register_message_renderer` and
  `register_tool_renderer`. `LoopAPI` has the rest of what `ExtensionAPI` had.
- **Errors that say where to go.** Asking an API for something another one
  offers raises `WrongEntryPointError`, whose message names the entry point to
  use. It is also an `AttributeError`, so `getattr(api, name, None)` and
  `hasattr` behave as they do for any missing attribute.
- **Executor-placed tools.** `ExecutorAPI.register_tool(spec, execute)` takes a
  `tau_exec.ToolSpec` and an `execute(arguments, ctx)` function. The runtime
  registers it on a `LocalExecutor` and gives the loop a proxy `AgentTool`
  (`tau_coding/tool_proxy.py`) that calls it by name.
- **Tool renderers keyed by name.**
  `FrontendAPI.register_tool_renderer(name, render_call=..., render_result=...)`.
  A tool no longer carries the functions that draw it, because the tool and its
  row may not be in one process.
- **`ToolReportedError`** in `tau_agent`. A proxy tool raises it to report a
  failed result whole, with its images and `details`, where a plain exception
  would leave the loop only a message.
- **`WorkspaceClosedError`** in `tau_exec`, raised by `exec` on a workspace that
  has been closed, as an extension's workspace is on reload.

The proxy also relies on two things already in `tau_agent` and `tau_exec`: the
loop awaits an awaitable `prepare_arguments` (D19), and
`LocalExecutor.unregister_tool` rolls back a failed extension's tools.

The runtime calls the entry points in the order executor, loop, frontend. The
loop then sees the executor's tools, and the frontend sees everything it may
draw. An extension loads whole or not at all: when one entry point raises, what
the earlier ones registered is removed, and the diagnostic names the entry point
that failed.

## Project extensions

An extension under `<project>/.tau/extensions/` is code from the workspace. The
design (D10, section 8.3) treats it as sandbox code: it runs where the workspace
is and nowhere else. The runtime therefore calls its `setup_executor` only. A
`setup_loop` or `setup_frontend` in a project extension is never called, and a
diagnostic names it: a warning when the extension's tools loaded, an error when
it defines nothing else.

This is a change in behaviour for anyone who kept hooks, commands or prompt text
in a project extension. Those belong in a user extension now. A project
extension can still reach the system prompt through its tools' `prompt_snippet`
and `prompt_guidelines`.

While the executor runs in Tau's own process, a project extension's
`setup_executor` still runs on the host with the user's permissions. Project
trust and `--project-extensions` remain the gate, as before.

Two edges of the classification. A file inside the project extensions directory
that is also named with `-e` loads as an explicit extension, with all three
entry points: a session loads the `-e` paths before the project's trust is
settled, and the later project load skips the file as a duplicate. Naming a file
is taken as the user's choice to run it. And when Tau runs in the home
directory, the project extensions directory is the user's own
`~/.tau/extensions/`; the loader skips the project entry then, so those
extensions stay user extensions.

## `setup()` is gone

There is no compatibility path. A module that defines only `setup()` is not
loaded; the diagnostic says that `setup()` is no longer an entry point and gives
the URL of the guide's porting section. A module that fails on
`from tau_coding.extensions import ExtensionAPI` gets the same pointer appended
to its import error. A package entry point must name the module,
`name = "package.module"`. One that names a function is refused, and the
diagnostic gives the value to declare.

The one `def setup(` left in the tree is in the vendored tau-subagents, which
keeps it for upstream Tau (D12). This Tau never reads it.

The removal is a breaking change. The next release needs a "Breaking" entry for
it in `src/tau_coding/data/release-notes/releases.json`. None is added in this
phase because the version is not bumped here.

## How it maps to Pi

Pi's extension is one factory function that receives `pi`, and Pi runs the loop,
the tools and the TUI in one process. Tau followed that through phase 21. The
API names are still Pi's (`register_tool`, `on`, `events`, `ui`), and the loop
API is close to what `pi` offers. The three-way split has no counterpart in Pi.
It is where Tau departs, for the sake of running the executor elsewhere.

## Choices the design left open

These are the simplest options consistent with the design. Each is a place to
look again in P0b.

- **A proxy turns an error outcome into an exception that carries the whole
  result.** When an executor tool returns `ToolOutcome(is_error=True)`, the
  proxy raises `tau_agent.tools.ToolReportedError` holding the `AgentToolResult`
  built from the outcome. The loop records that result as the failure, so the
  images, `details`, `terminate` and `added_tool_names` reach the session log,
  the result hooks and `render_result`. An exception was chosen over a new field
  on `AgentToolResult` so the serialised events do not change.
- **`kept_at` is not carried yet.** A proxy drops the outcome's `kept_at` on
  both the success and the error path. Commit 22 of the design's plan wires it.
- **Model hints are a placeholder.** `ctx.hints` is always
  `DEFAULT_MODEL_HINTS`. Deciding them from the active model is later work.
- **Cancellation is relayed by polling.** The proxy looks at the loop's token
  every 0.05 seconds and sets `ctx.cancel`. A tool that has not returned
  `CANCEL_GRACE_SECONDS` later has its task cancelled (design 6.3), and the call
  ends as "Operation aborted". A task that swallows the cancellation is
  abandoned after the same time again; an error it ends with later is logged.
- **The runtime owns the executor.** Each runtime generation makes an in-process
  `LocalExecutor` over the session's cwd for extension tools. An executor
  supplied by configuration comes with P0b. A reload closes the workspaces of
  the generation it replaces, and a closed `LocalWorkspace` refuses to start a
  command. Each proxy call still opens a workspace of its own; the one workspace
  handle per session comes with commit 16.
- **The `ExecutorAPI` restriction is advisory in-process.** The API objects
  refuse what belongs to another entry point, but an extension that wants to get
  round them can: `api._runtime` is reachable, and the three parts of one
  extension share a module and its globals. P2, which moves the executor out of
  the process, is what enforces the boundary.
- **An extension draws the rows of its own tools only.** Before this phase a
  renderer was a field of the tool, so only a tool's owner could draw its row.
  `register_tool_renderer` keeps that. Renderers are stored as registered and
  the owner is looked up when a row is drawn, so a renderer may come before its
  tool, and a renderer for another extension's tool loses whatever the load
  order, with a diagnostic the first time the row is drawn.
- **The frontend has no lifecycle hooks.** `FrontendAPI` has no `on`. A frontend
  part learns that a session started or ended from its own loop part, over the
  event bus.
- **A loop tool's renderer fields are dropped, with a diagnostic.** An
  `AgentTool` registered from `setup_loop` with `render_call` or `render_result`
  set has them removed, and the diagnostic points at `register_tool_renderer`.
- **Child sessions run all three entry points.** Section 8.5 has a child re-run
  `setup_loop` only. That waits for P0b; a child still builds a full runtime.
- **The no-entry-point diagnostic always mentions `setup()`.** The loader does
  not look for the name `setup` at all, not even to word a diagnostic, so a
  module with no entry point gets the same message whether or not it defines
  `setup()`.
- **tau-subagents shares objects across its two parts.** Its `setup_loop` sends
  the sub-agent manager to its `setup_frontend` over the bus, and gets the UI
  controller back the same way. That works only in one process. A split that
  sends plain data is P0b work. `_UiLink` is the only bus crossing, but more
  than it is shared: the frontend writes `manager.sources_changed`, `/agents`
  calls `controller.open_conversation(run)` with a live run, and
  `ui/controller.py`, `ui/strip.py` and `ui/viewer.py` read the manager and
  steer live sessions. P3 therefore needs a feed of run snapshots from the loop
  to the frontend, and steer, stop and open requests going back. The seam
  otherwise held: `setup()` stays in the file for upstream, one vendored test
  was changed to ask the runtime, not the tool, for a renderer, and one calls
  `setup()` on a recorder with a single entry point to keep the upstream path
  tested.

## How to use it

The [extensions guide](../../website/content/guides/extensions.md) documents the
entry points and has a section on porting from `setup()`. The shortest working
extension is `examples/extensions/hello_tool.py`;
`examples/extensions/sidebar_status.py` shows a loop part and a frontend part
talking over the bus.

## How to test it

```bash
uv run pytest tests/test_extension_entry_points.py tests/test_extensions.py
uv run pytest tests/test_prompt_snapshot.py
uv run --with pytest-xdist python scripts/test_vendored_subagents.py -q -n auto
```

`tests/test_extension_entry_points.py` covers the call order, rollback, the
wrong-entry-point messages, executor tools and their proxies, tool renderers,
project extensions, the `setup()` diagnostic and the package entry point
refusal. `tests/test_prompt_snapshot.py` holds the system prompt and the tool
section the model sees to what they were before this phase, byte for byte.
