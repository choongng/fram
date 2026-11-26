# The environment of tool calls

## What was added

`LoopAPI.set_tool_env(name, value)` lets an extension set an environment
variable for the commands the session's tools run. Each tool call carries the
set to the executor in `ToolCallContext.env`, and `bash` adds it to the
`ExecSpec` of the command it starts. A `!` command typed by the user runs
through its own instance of the same `bash` tool, over the session's workspace,
and gets the same set. An executor tool of an extension finds it in `ctx.env`
and decides itself whether its commands get it.

## Why it exists

The executor runs in a process of its own by default, and it is started before
most extension handlers run. A variable an extension put in `os.environ` at
`setup_loop` reached `bash` only because the daemon happened to start after it.
One set at `session_start`, such as the session's id, never did. After a restart
the daemon took whatever `os.environ` held at that moment. Sending the set with
each call makes it independent of when, where and how often the executor process
starts, and leaves the loop's own environment untouched.

## How it is built

- `tau_exec`: `ToolCallContext.env`, carried by the wire `call_tool`; `bash`
  passes it to `ExecSpec.env`.
- `tau_coding.tool_proxy`: `executor_tool_proxy(..., env=)` reads a callable at
  each call, as it already did for the model hints.
- `ExtensionRuntime` stores each variable with the source that set it last.
  Failed setup drops that source's variables, and reload and retirement drop
  them all; the reloaded runtime's `setup_loop` sets them again.
- `CodingSession.tool_env` reads the live runtime. The session's tools are built
  before the session exists, so they reach it through `LateSession`, which the
  session binds itself to (it replaced `LateModelHints`, which did the same for
  the hints alone).

## Limits

- A child session built with `CodingSession.load` builds its own runtime and
  does not inherit the parent's set. One `LoopAPI.start_child` starts does: see
  `child-sessions-api.md`.
- A variable belongs to the extension that set it last. If that extension then
  fails setup, the variable is dropped, not restored to an earlier value.
- `None` removes an addition; it cannot unset a variable the executor inherited.
- A loop-side `register_tool(AgentTool)` tool gets nothing; it runs in the
  loop's process.

## Pi

Pi's extensions run in the agent's own process, so `process.env` reaches every
command. The per-call set is what keeps that true once the executor is a
separate process.

## Testing

- `tests/test_exec_daemon.py`: `bash` over the wire sees the call's env.
- `tests/test_extensions.py`: failed setup and retirement drop variables.
- `tests/test_session_in_both_placements.py`: in both placements, a variable set
  at `setup_loop` and one set at `session_start` reach the model's `bash`, a `!`
  command, and an extension's executor tool, without touching `os.environ`.
