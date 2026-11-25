---
title: "Phase 33: tau-subagents on the workspace"
---

Working notes for step P0b of the disaggregation design ([design
doc](../design/disaggregation.md)). The full note is written when the phase
ends. Until then this file holds the list a release needs and the decisions made
on the way.

## Breaking changes for the next release

- `tau_exec.Workspace` has a new method, `fork`. A class that implements the
  interface outside this repository must add it; one that cannot fork raises
  `ForkUnavailableError`.
- `tau_subagents.worktree` is gone. Its code is `tau_exec.local_worktree`, and
  an extension reaches it through `ctx.workspace.fork`.

- `tau_subagents.prompts`: `detect_environment`, `resolve_skill_blocks` and
  `load_available_skills` take a workspace where they took a directory, and the
  last two are now coroutines. `inherited_resource_paths(cwd)` is replaced by
  `user_resource_paths()`. `tau_subagents.fork.build_fork_entries` takes the
  label as a string.
- A class that stands in for a session towards the extension runtime
  (`BoundSession`) needs an `executor` property.
- `tau_exec.Workspace` has a further method, `watch_jobs`, to be added in the
  same way.
- `tau_exec.Workspace` has two more methods, `start_job` and `list_jobs`. A
  class that implements the interface elsewhere must add them; one that runs no
  jobs raises `JobsUnavailableError`.
- The job registry and the process behind a job are in `tau_exec`
  (`local_job_store`, `local_jobs`). `tau_subagents.jobs` and the functions of
  `tau_subagents.job_run` are re-exports for now. `tau_subagents.jobs.Job` is
  `tau_exec.local_job_store.JobRecord`, and the registry's `list` is `recent`.
- `tau_subagents.jobs_watch.JobWatcher` takes a workspace where it took a
  registry and an interval. `start` and `stop` are coroutines, `poll_once` and
  `stop_async` are gone, and a subscriber is handed `JobInfo`. The extension's
  `JOBS_POLL_SECONDS` is gone: how often a local registry is read is the
  workspace's `jobs_watch_seconds`. `format_job_notice` takes a `JobInfo`.
- `tau_subagents.jobs_tool.JobActions` takes a function that returns the
  session's workspace where it took a registry and a `cwd` function, and `/jobs`
  is `JobActions.command`, a coroutine: `jobs_command_text` is gone.
  `format_job_row`, `format_job_list` and `unknown_job_message` take `JobInfo`,
  and `format_job_log` takes a `JobInfo` and a `FileChunk`.
- The `jobs` tool and `/jobs` no longer print a job's log path, and `log`,
  `wait`, `kill` and `/jobs <id>` reach only the jobs the session itself
  started. Other jobs are still listed.
- `tau-job --env NAME=VALUE` adds to the environment the job inherits. It used
  to replace the whole environment, so a job given one variable had no `PATH`.

## New public names

- `CodingSessionConfig.resources_workspace`, `CodingSession.executor` and
  `ExtensionContext.executor`.
- `tau_exec`: `Job`, `JobSpec`, `JobInfo`, `JobStatus`, `JobsUnavailableError`;
  `LocalWorkspace(jobs_dir=...)`; `tau_exec.testing.FakeJob` and
  `FakeWorkspace.jobs`.
- `TauPaths.jobs_dir`, which follows `TAU_JOBS_DIR`.

## Decisions made on the way

- **The vendored copy diverges (9.4).** The design allows older-Tau behaviour in
  two places: the kept `setup()` and one helper that returns `ctx.workspace` or
  a local shim. The conversion needs it in more. The extension must import
  `tau_exec` for the types it passes (`ForkUnavailableError` here, `JobSpec` and
  `ExecSpec` later), and an older Tau has no such package. The child session is
  given a workspace handle, which an older `CodingSessionConfig` does not take.
  And the shim would have to be a second implementation of `fork`, the job
  registry and its supervisor, which is the code this phase moves out. So the
  extension is written against this Tau alone from here on. The design doc
  records the decision, and the guards go, in the phase's tenth commit.

- **`ForkUnavailableError`.** The design gives `fork` no way to fail. It needs
  one: the root may not be a git repository, or the repository may have no
  commit. `fork` raises this error, and `WorkspaceInfo.features` lists
  `"fork:worktree"` where the kind is offered at all.
- **Ending a fork closes it.** `conclude` and `discard` stop the commands still
  running in the fork, and closing a fork that was never concluded discards it.
  Both may be repeated; the first call decides the result.
- **A failed save is still silent.** `conclude` on a worktree where git fails
  part way removes the worktree and reports no changes, as `cleanup_worktree`
  did. It was moved as it was.
- **A child reuses the built-in specs, not yet an extension's (8.5).** A
  sub-agent's session is given the parent's executor and a workspace handle, so
  `read`, `write`, `edit` and `bash` are published once and bound to each
  session's handle. Tools an extension registers from `setup_executor` are still
  registered again by the child's own extension runtime, on that runtime's
  executor. Parent and child lists are the same either way. Making the child run
  only `setup_loop` needs the two executors to be one, which is P1's work: there
  `setup_executor` runs in the executor process, once.
- **A session reaches its executor.** The design does not say how an extension
  gets the executor to hand to a child. `CodingSession.executor` and
  `ExtensionContext.executor` were added for it. Both are `None` for a session
  whose tools were passed in.
- **A child's `cwd` is still a host directory (row 31, P2a).**
  `CodingSessionConfig.cwd` must name a directory of this machine until P2a. A
  child in a fork is labelled with the fork's root where that is such a
  directory, and with its parent's `cwd` otherwise. Its tools act on the handle
  in both cases.
- **`skills: true` pins the parent again.** Tau 0.4 rebinds a supplied resource
  plan to the child's directory, so the pin had stopped working and its test was
  marked as an expected failure. `resources_workspace` restores it, and the mark
  is gone.
- **The tool filter stays a reach-in (9.2).** `allowed_tool_names` is an
  allow-list, and the depth limit removes tools by name, so replacing the
  filtering on `session._harness.config.tools` would not have been one atomic
  change. It is left as it was.
- **Row 16 lands with the rows its reads feed.** The remaining `context.cwd`
  reads feed the agent definitions and settings (rows 11 and 12), the schedule
  store (row 14) and the jobs tool (row 8), and are converted with them. The two
  in `spawn` name the transcript's folder under the Tau home, which is loop
  state (row 31).
- **The supervisor is moved, not redesigned.** A local job is still a detached
  process watched by a supervisor that outlives the one that started it, and
  still three files in a directory of the registry. `LocalJob` holds the
  registry and an id and nothing else, so the seventh commit's `reclaim_job` is
  a second `LocalJob` for the same id.
- **A job still outlives its workspace in part 1.** The design ends a job that
  was not persisted when its workspace closes. That rule needs `persist` to be
  of any use, so both land together in the seventh commit. Until then a job runs
  on as it did, and the tool's text ("survives the session") stays true.
- **`JobInfo` has no pid and no path (13).** Neither means anything to a caller
  on another machine. A caller reads the log with `tail`.
- **One registry for a Tau home.** `LocalWorkspace` takes `jobs_dir`, and a fork
  uses its parent's. A session passes `TauPaths.jobs_dir`, so every session
  lists the same jobs, and so does `tau-job` from a shell. The layout on disk is
  unchanged, and a registry written by an earlier release still reads. Left out,
  `jobs_dir` is `jobs` under the workspace's state directory.
- **`list_jobs` lists the whole registry**, the jobs of other projects and other
  sessions included, as the tool always has. `JobSpec.owner` is recorded and not
  yet used to narrow anything.
- **A `"jobs"` feature.** `WorkspaceInfo.features` lists it where jobs can run,
  which for a local workspace is POSIX. Elsewhere `start_job` raises
  `JobsUnavailableError`.
- **`JobSpec.env` adds to the executor's environment**, as `ExecSpec.env` does.
- **A command that cannot start raises in the caller.** The supervisor reports
  the error number down its pipe and `start_job` raises the matching `OSError`,
  for example `FileNotFoundError`. No directory is left in the registry.
- **`kill` signals only a job that is running.** A finished job's pid may belong
  to another process by now. `kill` returns False for it.
- **`wait` ends on `done`, or on `lost` or `unreadable` seen twice.** A job
  reads `lost` for the instant between its exit and the supervisor's marker. A
  job that is gone from the registry reads `unreadable`.
- **The listing sorts within a second.** Job ids carry the start time to the
  second and then a random suffix, so two jobs started in one second were listed
  in either order. The manifest's `started_at` now breaks the tie.
- **A done job always says how it ended.** Reading a record and asking for its
  status were two looks at the directory, and a marker written between them gave
  a job that was `done` with no exit code. Both `info` and `wait` read again in
  that case. Moving the read off the event loop exposed it.
- **What `watch_jobs` reports.** A job when it is first seen, and again each
  time its status changes. Jobs already there when the call returns are not
  reported until they change, so the extension seeds itself from `list_jobs` and
  keeps the diffing the design leaves with it. `LocalWorkspace` reads the
  registry every two seconds (`jobs_watch_seconds`), as the extension's poller
  did, and at once after a `start_job` of its own. A `lost` reading counts on
  its second sight, as it does in `wait`. A watch keeps the fifty newest jobs in
  view, which is the listing the poller read.
- **A watch is a `Process` with nothing to signal.** `kill` stops it whatever
  `how` says, and `wait` reports `killed`. A sink that raises ends the watch
  with the error and an exit code of 1. `tau_exec.job_watch.JobWatch` is the one
  class behind both implementations.
- **The extension keeps the start and the finish, the workspace the change.**
  `watch_jobs` reports a status. The extension's `JobWatcher` still turns that
  into "started" and "finished", because which changes are news is a decision of
  the notice and not of the executor. It seeds from `list_jobs` before it
  subscribes, so a job that was running when the session opened is a finish
  later and never a start. It remembers 200 jobs and forgets the oldest that are
  over.
- **The sweep of old jobs still reads the directory.** `start_watcher` calls
  `JobStore().sweep`, as before. It moves in design commit 7, with the rule for
  how long a job lives.
- **A command may answer with a coroutine.** The slash-command path is
  synchronous, and `/jobs` now asks the workspace what the jobs are, which is a
  call that has to be awaited. Answering from the watcher's last report was the
  other choice, and it shows a running job's log at the size it had when it
  started. So an extension's command handler may be `async def`: the runtime
  puts the unawaited answer in `CommandResult.pending_message`, and the TUI and
  print mode await it with `resolve_command_message` before they show it.
  Built-in commands are unchanged. Phase 21 ruled handlers sync-only because an
  async command path would ripple through the TUI; this does not make the path
  async, it lets the result carry one awaitable. A handler still must not wait
  for a dialog, since the prompt is held until it answers. This is outside the
  design's rows; every later phase that puts a command's data behind the
  workspace needs it.
- **The jobs tool keeps the handles it was given (rows 8, 9).** The interface
  gives a `Job` to the caller of `start_job` and to nobody else, and `list_jobs`
  returns descriptions. So the tool holds the jobs its session started, and
  `log`, `wait`, `kill` and the log tail of `/jobs <id>` reach those. Any other
  job in the list gets its row and a sentence saying whose it is. That is less
  than before, when any job in the registry could be read and killed by id. The
  seventh commit (part 2 of this phase) restores it through `reclaim_job`, whose
  token in a local workspace is the job's id.
- **No log path in the tool's text.** No path crosses the interface, so the tool
  and `/jobs` print none, and the tool's description no longer promises one. A
  log that is missing reads as an empty log. `tau-job` still prints the path,
  since it runs on the machine that holds it.
- **The workspace anchors a job's directory.** The tool passes `cwd` as the
  model wrote it, and where a relative one starts is the workspace's rule. The
  tool's own reading of `context.cwd` is gone (row 16).
- **`/jobs` is a coroutine handler.** The registry is read through the
  workspace, which cannot be done from a synchronous handler on the event loop.
  The command runtime was given the means first, in its own commit.
- **`tau-job` stays a local client.** It runs a job in the foreground of a shell
  and supervises it there, which the interface has no call for. It uses
  `tau_exec.local_jobs` directly, as does the `tau_subagents.jobs` re-export
  that the sweep at session start and `tau-job` still read. The sweep moves with
  the seventh commit.
