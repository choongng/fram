---
title: "Phase 33: tau-subagents on the workspace"
---

The record of step P0b of the disaggregation design ([design
doc](../design/disaggregation.md)): the bundled tau-subagents extension, moved
onto the workspace interface.

## What was added

Before this phase the extension reached the machine by itself. It ran `git` to
make worktrees, forked and supervised background jobs, polled a directory for
their state, and read the project's agent types, settings and memory from
`<cwd>/.tau/`. After it, every one of those goes through `ctx.workspace`:

- **Forks.** `Workspace.fork(kind="worktree")` gives a second workspace on a
  copy of the tree, ended with `conclude` or `discard`. The extension's
  `worktree.py` became `tau_exec.local_worktree`.
- **Jobs.** `start_job`, `list_jobs`, `watch_jobs`, and a `Job` with `info`,
  `tail`, `wait` and `kill`. The registry and the supervisor moved from the
  extension into `tau_exec` (`local_job_store`, `local_jobs`).
- **Persistent jobs.** A job ends when the workspace that started it closes,
  unless `Job.persist()` was called. `persist` returns a token,
  `Workspace.reclaim_job(token)` gives a `Job` for the same job in any later
  session, and `sweep_jobs(older_than=...)` forgets the ones long over.
- **Child sessions on a handle.** A sub-agent's session is given a workspace
  (its parent's, or a fork) and its parent's executor, where it was given a
  directory.
- **Project files through the workspace.** Agent types, settings and the project
  and local memory scopes are read with `read_files` and `list_dir`.
- **Schedules in the Tau home.** A session's scheduled sub-agents moved from the
  project directory to `<Tau home>/subagent-schedules/`, with a carry-over of
  the old file.
- **Three things the extension API lacked:** a command handler may answer with a
  coroutine, an extension can read back its own session entries
  (`tau.context.entries`), and a session exposes its executor.
- **The vendored copy is a fork now.** It runs only with the Tau it ships in.

## Why

The design puts the loop and the machine it acts on in different processes, and
later on different hosts. An extension that calls `subprocess` or builds a
`Path` from a cwd acts on the loop's machine, which stops being the right one.
The core tools were converted in P0a, but they need no detached processes, no
copies of the tree and no child sessions, so they would have left the interface
under-specified. tau-subagents needs all three, which is why it is converted
before anything is put on a wire (decision D3).

Two parts of the phase are about trust and not about placement. The schedule
store moved because a schedule is a prompt the loop will run later, and a file
the sandbox can write would let anything in the sandbox plant one (D14). And a
job now ends with its workspace by default, so that a session that closes leaves
nothing running that nobody asked to keep. That holds for a close, not for a
crash: a loop that dies without closing its workspace leaves the jobs it had not
persisted running. The design doc lists this as a known gap (section 14).

## How it maps to Pi

Pi keeps the loop, the tools and the extensions in one process, and
pi-subagents, which this extension ports, reaches the machine by itself as the
extension did. Nothing in this phase has a counterpart in Pi's interfaces; it is
the part of the design that leaves Pi's shape.

What is kept from Pi is behaviour. The `agent` tool, its agent types, memory
scopes, schedules and notifications are pi-subagents' and work as they did. The
entries reader is Pi's `ctx.sessionManager.getEntries()` narrowed to one
extension's namespace. Where behaviour changed, it is listed below; the largest
departures from Pi parity are the schedule store's location and the project's
agent types moving from the tool description to a prompt section.

## How to test and use it

```bash
uv run pytest tests/test_exec_workspace_conformance.py   # both implementations
uv run pytest tests/test_exec_local_jobs.py tests/test_exec_local_job_store.py
uv run --with pytest-xdist python scripts/test_vendored_subagents.py -q -n auto
```

The conformance suite runs each case against `LocalWorkspace` and
`tau_exec.testing.FakeWorkspace`, so a test of an extension may use the fake and
trust it. `vendor/tau-subagents/tests/test_project_files.py` is a sub-agent run
whose project files exist only in a `FakeWorkspace`.

By hand, in a session with the bundled extension:

- Ask for a background job (`jobs` tool, `action: "spawn"`), quit, start a new
  session and run `/jobs`. The job is listed, and `/jobs <id>` shows its log.
  `/jobs` reads the registry, so it also lists a job that `tau-job` started from
  a shell.
- Put an agent type in `.tau/agents/<name>.md`. The next session's system prompt
  has it under "Project agent types".
- Schedule a sub-agent, then look in `~/.tau/subagent-schedules/`.

In an extension:

```python
job = await ctx.workspace.start_job(JobSpec(label="build", argv=["make"]))
token = await job.persist()                      # or it ends with the session
await tau.append_entry("my-ext:job", {"token": token.hex()})
...
for entry in tau.context.entries("my-ext:job"):  # a later session
    job = await tau.context.workspace.reclaim_job(bytes.fromhex(entry["token"]))
```

## Breaking changes for the next release

Part 2:

- **A job ends with the workspace that started it.** Closing a workspace sends
  `TERM` and then `KILL` to each job it started, unless `Job.persist()` was
  called. A job used to run on whatever happened to its starter. The bundled
  `jobs` tool persists every job it starts, so its jobs behave as before; an
  extension that calls `start_job` itself must call `persist` to keep that.
- `tau_exec.Job` has a new method, `persist`, and `tau_exec.Workspace` has two,
  `reclaim_job` and `sweep_jobs`. A class that implements either interface
  outside this repository must add them.
- `tau_exec.local_job_store.JobStore.sweep` takes `older_than`, in seconds, as a
  keyword. It took a number of days.
- The `jobs` tool and `/jobs` reach any job in the list. The restriction to the
  session's own jobs, which part 1 brought in, is gone, and with it the handles
  kept in `sys.modules`. `kill` therefore stops a job another session started,
  as it did before this phase.
- `tau_subagents.jobs_tool.JobActions` takes `recorded` and `record`, the
  functions that read and write the session's `subagents:job` entries, and
  `session_id`. `JobActions.started` maps a job's id to its token; it was a set
  of ids. `session_jobs` and `not_this_sessions` are gone, and `is_own` says
  whether a listed job is this session's. `unknown_job_message` is given the
  session's jobs that are still listed.
- The `jobs` tool's `list` and `/jobs` no longer end with a line of the
  session's job ids. A job of the session is marked "(this session)" in its row,
  and the mark is read from the job's recorded owner.
- `Workspace.sweep_jobs(older_than=0)` and `JobStore.sweep(older_than=0)` remove
  every job that has ended. Zero used to mean keep everything. The extension's
  `jobsRetentionDays: 0` still keeps everything: the extension does not call the
  sweep for it.
- A sweep removes only directories named like a job id, and never a symbolic
  link. A job with no end recorded is kept for at least an hour after it was
  last written to, whatever `older_than` says.
- `/agents` is answered by a coroutine. A command handler may return one since
  this phase; a host that calls an extension's command handler itself must await
  the result.
- Until the session has started, only the user's `subagents.json` applies. The
  project's is read at session start or at the first tool call.
- In a split placement a session's old schedules are not carried over. The same
  goes for a project that is not trusted, in any placement.
  `schedule_store.carry_over_legacy_store` takes `trusted`.
- The schedule store's lock is `fcntl.flock` on `<session>.json.lock`. The lock
  file no longer holds a pid and is left in place when the lock is released.
  `schedule_store`'s pid-lock helpers are gone.
- `tau_subagents.paths.project_tau_dir` is gone; `project_tau_dirname` gives the
  folder's name, to be joined to a workspace's root.
- A `MEMORY.md` longer than was read is given to the child cut short, with a
  line saying so. It used to be dropped when the cut fell inside a character.
- `tau_subagents.agents.load_agent_definitions`,
  `tau_subagents.settings.load_subagent_settings` and
  `tau_subagents.memory.prepare_memory` take a workspace where they took a
  directory, and are coroutines. `memory.resolve_memory_dir` is gone;
  `user_memory_dir` and `project_memory_path` replace it.
  `SubagentManager.definitions` is a coroutine.
- The `agent` tool's description no longer lists the project's agent types. They
  are in a "Project agent types" section of the system prompt, written at each
  session start.
- A project or local memory directory is not created before the child runs. The
  child's first write creates it.
- A project agent file, the project's `subagents.json` and a `MEMORY.md` larger
  than 1 MB are ignored.
- A session's schedules are in `<Tau home>/subagent-schedules/<session>.json`.
  `<cwd>/.tau/subagent-schedules/` is read once, to carry them over, and never
  written. `schedule_store.resolve_store_path` takes a session id and an
  optional home where it took a directory.
- The vendored extension has no `setup()` and no `report_tool_options`, and does
  not load on upstream Tau or on a Tau older than this one.

Part 1:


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
  (`BoundSession`) may have an `executor` property. Without one,
  `ExtensionContext.executor` is `None`.
- `fork` raises `ValueError` for a label that cannot name a fork (see
  `check_fork_label`), and `ForkedWorkspace.conclude` raises `ForkNotSavedError`
  where it used to report no changes for work it could not save.
- `tau_exec.local_job_store.JobRecord.status` checks a live pid against `/proc`
  when it is given no readers. It used to check the pid alone, so a caller that
  built a record for a process of its own, under another command line and an old
  start time, now reads `lost`.
- A callback of `tau_subagents.jobs_watch.JobWatcher` is given a job it has not
  heard of and that is already over as both started and finished. It used to be
  given it as started alone.
- `tau_subagents.jobs_tool.unknown_job_message` takes the ids the session
  started where it took the listing.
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
- The `jobs` tool and `/jobs` no longer print a job's log path. (Part 1 also
  limited `log`, `wait`, `kill` and `/jobs <id>` to the session's own jobs; part
  2 lifted that.)
- `tau-job --env NAME=VALUE` adds to the environment the job inherits. It used
  to replace the whole environment, so a job given one variable had no `PATH`.

## New public names

- `CodingSessionConfig.resources_workspace`, `CodingSession.executor` and
  `ExtensionContext.executor`.
- `tau_exec`: `Job`, `JobSpec`, `JobInfo`, `JobStatus`, `JobsUnavailableError`;
  `LocalWorkspace(jobs_dir=...)`; `tau_exec.testing.FakeJob` and
  `FakeWorkspace.jobs`.
- `TauPaths.jobs_dir`, which follows `TAU_JOBS_DIR`.
- `tau_exec.ForkNotSavedError` (with `kept_at`), `tau_exec.ForkDiscardedError`,
  `tau_exec.workspace.check_fork_label` and
  `tau_exec.local_worktree.git_environment`.
- `JobInfo.reason`; `tau_exec.local_job_store.read_process_start` and
  `read_process_ticks`, `JobRecord.pid_ticks` and the manifest key `pid_ticks`.
- `tau_subagents.jobs_tool.OWN_MARK`;
  `tau_subagents.jobs_watch.JobWatcher.error` and `EVERY_JOB`.
- Part 2. `tau_exec`: `Job.persist`, `Workspace.reclaim_job`,
  `Workspace.sweep_jobs`, `JobNotFoundError`,
  `LocalWorkspace(jobs_close_grace=...)`, `FakeJob.persisted`, `JobInfo.owner`
  and `JobInfo.persisted`, `JobRecord.persisted`, `JobStore.mark_persisted` and
  `local_job_store.SWEEP_UNFINISHED_SECONDS`.
- `ExtensionContext.entries(namespace)`.
- `tau_subagents`: `jobs_tool.JOB_ENTRY`; `paths.project_tau_dirname`;
  `agents.load_user_agent_definitions`, `load_project_agent_definitions` and
  `parse_agent_definition`; `settings.load_user_settings`;
  `memory.user_memory_dir`, `project_memory_path` and `cap_memory_text`;
  `schedule_store.legacy_store_path`, `parse_store`, `adopt_legacy_store`,
  `start_empty_store` and `carry_over_legacy_store`; `memory.MEMORY_CUT_SUFFIX`;
  `jobs_tool.JobActions.is_own`; `extension.project_types_section` and
  `SPAWNER_SOURCE_ID`.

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
  records the verdict and what was removed (9.4), and the packaging note records
  the fork point, upstream commit `e327c586`.

- **`ForkUnavailableError`.** The design gives `fork` no way to fail. It needs
  one: the root may not be a git repository, or the repository may have no
  commit. `fork` raises this error, and `WorkspaceInfo.features` lists
  `"fork:worktree"` where the kind is offered at all.
- **Ending a fork closes it.** `conclude` and `discard` stop the commands from
  `exec` still running in the fork, and closing a fork that was never concluded
  discards it. A job started in the fork is not stopped, and runs on after its
  directory has been removed. Both calls may be repeated; the first call decides
  the result.
- **A failed save keeps the work.** `conclude` on a worktree where git fails
  part way used to remove the worktree and report no changes, as
  `cleanup_worktree` did. It now leaves the worktree as it is and raises
  `ForkNotSavedError`, whose `kept_at` is the worktree. The fork is closed and
  no longer its parent's to remove: `discard` after it does nothing, and so does
  closing the parent. The extension puts the place and git's reason in the
  sub-agent's result. A `prepare-commit-msg` hook that fails is one way to get
  there, since `--no-verify` does not skip that hook.
- **A fork's git does not listen to the caller's git.** Every git command of
  `local_worktree` runs without the variables that say which repository git
  works on, so a Tau started from a hook or from `git rebase -x` cannot be sent
  to another repository by `GIT_DIR`. The variables are the ones
  `git rev-parse --local-env-vars` lists, asked once and kept, with a copy of
  the list in the module for when git does not answer. Everything else is kept:
  `GIT_AUTHOR_*`, `GIT_COMMITTER_*`, `GIT_CONFIG_GLOBAL` and `GIT_SSH_COMMAND`
  say who commits and how, not where. One deviation from the list: git names
  `GIT_CONFIG_COUNT` and `GIT_CONFIG_PARAMETERS` in it, and those two are kept
  as well, since they are how an identity is configured from the environment
  (`GIT_CONFIG_KEY_n`, `git -c`). A `core.worktree` passed that way still
  reaches a fork's git; that is accepted.
- **A fork's label is checked before anything is made.** Letters, digits, `.`,
  `_` and `-`, not starting with `.` or `-`, with no `..` and no `.lock` or `.`
  at the end. That is narrower than `git check-ref-format`, and needs no git to
  decide, so the fake refuses the same labels.
- **A cancelled `fork` removes what it made.** The worktree is made in a thread
  that cannot be interrupted, so the cancellation waits for it and then removes
  the worktree. There is no branch to remove: a fork's worktree is on a detached
  HEAD until `conclude` names a branch.
- **The fake forks the tree as it is.** `FakeWorkspace` has no commits, so its
  fork is a copy of everything in the parent, and a local fork is of the last
  commit only. The fake's docstring says so. The conformance suite checks what
  both do: what the parent has not committed is still there after the fork ends.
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
- **A job outlived its workspace until part 2.** The design ends a job that was
  not persisted when its workspace closes. That rule needs `persist` to be of
  any use, so both landed together, in part 2 (below).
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
  its second sight, as it does in `wait`. A watch begins by reading every job.
  After that it reads every job it has not seen, however many began since its
  last reading, every job that was running at its last reading, so a job is
  followed to its end however many were started after it, and the fifty newest.
  The store reads every manifest to put the jobs in order, so the jobs not seen
  cost no more reading. It keeps what it has seen, so a job that comes back
  among the newest when later ones are swept is not reported as new. A job that
  goes from `lost` back to `done` outside the fifty newest is not reported. A
  reading that fails for any reason is logged and tried again.
- **A watch is a `Process` with nothing to signal.** `kill` stops it whatever
  `how` says, and `wait` reports `killed`. A sink that raises ends the watch
  with the error and an exit code of 1. `tau_exec.job_watch.JobWatch` is the one
  class behind both implementations.
- **The extension keeps the start and the finish, the workspace the change.**
  `watch_jobs` reports a status. The extension's `JobWatcher` still turns that
  into "started" and "finished", because which changes are news is a decision of
  the notice and not of the executor. It subscribes and then seeds from
  `list_jobs`, so a job that ends in between is not left showing as running. It
  asks for every job and not the fifty newest (`jobs_watch.EVERY_JOB`): a job
  that has run since before fifty others began would otherwise be unknown, and
  its end would arrive as a start, which is not news. A report that arrives
  before the listing is read against it: for a job the listing has, it is a
  finish if the job is over and nothing otherwise, and any other job is one not
  known. A job not known that is reported already over is a start and a finish
  at once, at any time, so its end is told. The listing cannot say whether such
  a job began before the watch or just after, and a finish told of a job that
  began and ended in those milliseconds is the cheaper mistake. A watch that the
  workspace ends with an error is logged and kept in `JobWatcher.error`, and
  `/jobs` ends its answer with `job watch stopped: <error>` from then on, since
  that is where someone missing a finish notice looks. It remembers 200 jobs and
  forgets the oldest that are over.
- **The sweep of old jobs read the directory until part 2.** `start_watcher` now
  asks the workspace (`sweep_jobs`, below).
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
  than before, when any job in the registry could be read and killed by id. Part
  2 restored it through `reclaim_job`, whose token in a local workspace is the
  job's id, and the tool no longer holds handles at all. The list still marks
  the session's own rows.
- **The handles outlive a `/reload`.** Tau imports an extension afresh on a
  reload, so handles kept by the extension's setup, or in a global of its
  module, were lost and the session could no longer stop its own jobs. They are
  kept by session id on the synthetic module in `sys.modules` that `nesting`
  already uses, for the life of the process. `reclaim_job` made this
  unnecessary, and part 2 removed it.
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
  that `tau-job` still reads.
- **One start does not wait for another's job.** A supervisor forked while
  another start's pipe was open inherited its write end, and that start then
  read to the end of a pipe held open for as long as the other job ran. Now the
  report is one line and the read stops at its newline, and the pipe, the fork
  and the close of this side's write end are under one lock.
- **A supervisor is not its starter's child.** The fork is done twice and the
  process in between is reaped at once, so a supervisor that ends is `init`'s to
  reap and no zombie is left in a session that runs for days.
- **A recycled pid is told by when its process began.** The supervisor writes
  the start of the job's process into the manifest as `pid_ticks`: field 22 of
  `/proc/<pid>/stat`, in clock ticks since boot. A live pid is the job's if that
  number is the same, and somebody else's if it is not. Nothing moves it: not a
  step of the wall clock, and not an `exec`. A manifest without the number, or a
  host without `/proc`, falls back to what was there before. The registry had a
  check of `/proc/<pid>/cmdline` against the recorded command that no caller
  ever turned on. Turned on by itself it calls a running job `lost` whenever the
  job is a script or has `exec`ed another program, so the fallback, a deviation
  from "the cmdline check", calls a pid somebody else's only if its command line
  differs and it also started more than ten seconds after the job did. That pair
  can call a live job `lost` when the wall clock is stepped forward, which is
  why it is only the fallback. Without `/proc` only the pid is checked.
- **A job id is checked before it is a directory name.** `JobStore.get` answers
  None for anything that is not of the shape `new_job_id` makes.
- **`JobInfo.reason`** says why a job reads `unreadable`, in the executor's
  words, and the tool's row shows it as it used to.
- **Item 7 of the review is in the commit that adds `_executor`.** The adoption
  after `resume` copies the executor in "give a child session its parent's
  executor and resources", where the field is introduced, and not in the commit
  the review named.
- **Git's warnings are dropped by a shell.** The child's environment block reads
  `git` through `sh -c 'exec git "$@" 2>/dev/null'`, since `ExecSpec` has no way
  to discard one stream. On Windows it is `cmd /c ... 2>NUL`, which no test
  runs.
- **A job is in the registry whole or not at all.** A spawn builds the job's
  directory under a hidden name and renames it into place once its manifest is
  written, and a sweep renames a directory out of the registry before removing
  it. The registry skips hidden names, and a job whose directory went while it
  was read is left out. So a watch no longer reports a job being made or removed
  as `unreadable`. A hidden directory a failed spawn or sweep left is removed by
  the next sweep once it is old enough.
- **A supervisor holds none of its starter's descriptors.** It is forked without
  an `exec`, so it inherited every descriptor the session had open: sockets,
  locks and pipes, held for as long as the job ran. Each is pointed at
  `/dev/null`, close-on-exec, rather than closed, so that a number reused later
  is never closed by a finalizer of the starter's objects.
- **The report of a start is waited for for thirty seconds.** A supervisor that
  never reports makes `start_job` raise `TimeoutError` instead of hanging.
- **A fork's root is there even when nothing in it is committed.** A fork whose
  root is a directory that holds only untracked files is given that directory
  empty, as uncommitted changes are not in the copy.
- **Ending a fork does not stop its jobs.** The docs said that it stopped the
  commands still running in the fork; that holds for `exec` and job watches, and
  a job from `start_job` runs on. Stopping it is left to the change that ends
  the jobs a session did not keep.
- **A fork ended with its parent cannot be concluded.** `conclude` on it raises
  `ForkDiscardedError`, so that the work lost with it is not reported as no
  changes. A fork discarded by its own `discard` still concludes with none.

### Part 2

- **The token is the job's id.** Nothing better was found for a local workspace:
  the registry is a directory, and whoever holds the workspace can list it and
  run commands beside it, so a secret in the token would keep nobody out.
  `reclaim_job` checks the bytes are the shape of an id before they name a
  directory. It reclaims any job of the registry, persisted or not, which is
  what lets the tool reach a job that `tau-job` started from a shell. The fake
  does the same since the review, so a test written against it holds for the
  local workspace, and a conformance case pins it for both. Reclaiming over the
  wire must be stricter (design 6.4).
- **How a close ends a job.** `TERM`, up to two seconds
  (`LocalWorkspace(jobs_close_grace=...)`), then `KILL`, all the workspace's own
  jobs at once. A job started while the workspace was closing is ended too. A
  reclaimed job is never ended by a close.
- **`KILL` goes to the group, whatever the job's status.** A job is a process
  group. When its leader dies on `TERM` the job reads as ended, but a child that
  ignores `TERM` lives on in the group. So after `TERM` the close watches the
  group and not the status, and after the grace it sends `KILL` to the recorded
  group id if anything is left in it. Groups 0 and 1 are never signalled, since
  to `killpg` they mean the caller's own group and every process. A job that
  shares the caller's group, which only a test can arrange, is sent `TERM` by
  pid alone.
- **A close that is cancelled can be repeated.** A job leaves its workspace's
  list once it has ended, not when the close begins. A second `aclose` after a
  cancelled one finds the jobs still listed and ends them, and the grace runs
  from the first `TERM`, not from the retry.
- **A crash ends nothing.** The close rule runs in `aclose`. A loop that is
  killed, or that exits without closing, leaves its unpersisted jobs running
  until their caps. A watch on a pipe from the parent would close this, and is
  not built (design section 14).
- **Persistence and the owner are in the manifest.** `persist` writes
  `persisted: true` into the job's manifest, by a temporary file and a rename,
  and takes the job off its workspace's list. The close rule reads the manifest,
  so a job persisted through another handle is spared too. The owner is the
  manifest's existing `parent_session`, which is `JobSpec.owner`; the jobs tool
  sets it to the session id. Both are in `JobInfo`. Nothing local checks them on
  reclaim. The wire must (design 6.4).
- **What a sweep may remove.** Only an entry of the registry whose name has the
  shape of a job id and which `lstat` says is a directory. A symbolic link is
  left alone at both levels: the registry directory itself is not followed if it
  is a link, and nothing inside a job's directory is followed when it is
  removed. A directory with no end recorded (no manifest yet, or a job whose
  process has gone without its marker) is kept until an hour after it was last
  written to, where the newest of the directory, the manifest and the log
  counts. `older_than` cannot shorten that, so a sweep with `older_than=0`
  cannot take a job that is between being prepared and being started, or between
  exiting and writing its marker. What is left: a job that writes nothing for
  over an hour and whose exit and marker fall either side of a sweep.
- **"(this session)" comes from the owner.** The mark used to be read from the
  session's `subagents:job` entries. Entries follow the branch, so `/tree` to a
  point before a spawn lost the mark for a job that was still running. A session
  with no id marks only the jobs its own `JobActions` started. The entries are
  still written, and still give the token to reclaim with. An unknown id is
  answered with the session's jobs that the registry still lists, not with every
  id the session ever recorded.
- **Entries are copies, of the current branch.** `tau.context.entries` returns
  deep copies, as `transcript` does. It reads the branch the session is on:
  entries on a branch the user left are not returned, and entries survive a
  compaction.
- **The sweep is a method, `sweep_jobs(older_than=seconds)`.** The design left
  it inside the executor. The retention setting is the extension's, so the
  extension has to be able to ask. `JobStore.sweep` changed from days to seconds
  to match.
- **An extension reads back its own entries.** `tau.context.entries(namespace)`
  returns what `append_entry` wrote under a namespace, oldest first. The design
  stores tokens with `append_entry` and does not say how they are read; there
  was no way. It is Pi's `ctx.sessionManager.getEntries()`, narrowed.
- **The tool persists every job, and reclaims when asked.** A job of the `jobs`
  tool has always been one that survives its session, so the tool calls
  `persist` at once and records `{"id", "token"}` (the token as hex) as a
  `subagents:job` entry. Nothing is reclaimed at session start: `log`, `wait`,
  `kill` and `/jobs <id>` reclaim the job they are asked about, by the recorded
  token where there is one and by the id otherwise. A token that reclaims
  nothing reads as an unknown id.
- **User scope on the host, project scope through the workspace (rows 10 to
  12).** The user's agent types, settings and memory are host files under the
  Tau home. The project's are the workspace's, read by a path relative to its
  root. Each file is read up to 1 MB and ignored if longer.
- **Settings are loaded once per session.** At session start or the first tool
  call, whichever is first; a caller that cannot await gets the user's settings
  alone until then. A workspace that cannot be read raises in the tool call, not
  silently into defaults. (The review changed the last point; see "Read errors"
  below.)
- **Project agent types are a prompt section.** The tool description is built
  while the extension loads, when there is no workspace yet, so it lists the
  built-in and user types. The project's are read at session start and put in
  "Project agent types", and spawning one works as before. A symbolic link named
  `<name>.md` is read like a file, since reading follows it and the workspace
  confines where it may lead.
- **A project memory directory is made by its first write.** The interface has
  no `mkdir`. The child is told the absolute path under the workspace's root. A
  memory directory that is a symbolic link is refused in every scope.
- **Where the schedule store went, and how it is carried over (row 14).**
  `<Tau home>/subagent-schedules/<session>.json`, flat, with the lock beside it
  and no new environment variable. The old file is read through the workspace,
  only in `in_process` placement and only while the session has no new store.
  The write is a temporary file, an `fsync` and a rename, under the lock, after
  a second look for the store. The old file is never touched, so a crash loses
  nothing and a repeat does nothing.
- **The old store is settled once, and only a trusted project's is taken.** The
  first start of a session leaves a store in the Tau home whatever it found: the
  old schedules, or an empty list. The old file is therefore read on one start
  and not on every start until the session first schedules something. A file in
  `.tau/subagent-schedules/` is a prompt that will be run, so it is adopted only
  when the project is trusted, as a project's `subagents.json` is. A store that
  is not adopted (untrusted project, split placement, unreadable file) is said
  once as a warning, and the empty store stops it being said again. Trusting the
  project later does not bring the old schedules in. A workspace that raises
  while it is asked settles nothing, and the next start asks again. Every
  session that starts now has a store file, where only a session that scheduled
  something used to.
- **The schedule lock is `flock`.** The lock was a file that held a pid, and an
  empty file or one with anything else in it was never judged stale. It is now
  `fcntl.flock` on the same file, which the kernel releases when the holder
  dies. The file stays where it is afterwards. Where `fcntl` is missing there is
  no lock between processes. The store's directory is made `0o700` when this
  code makes it, and an existing directory's mode is not changed.
- **A child that can spawn is told the project's agent types.** A child session
  is built in `_execute` and no `session_start` is emitted for it, so the
  section was never written for a child with its own prompt. `_execute` sets it
  on the child's runtime, under the owner `tau-subagents:spawner`, from the
  child's workspace. A fork and a child in append mode carry the parent's prompt
  and so its section; a child at the nesting limit has no `agent` tool and gets
  none.
- **`/reload` keeps a section set at session start.** This was a core bug: the
  reload published the prompt it had staged over the one a `session_start`
  handler had asked for. It is fixed in `CodingSession.reload`, which builds the
  prompt again after publication when the new runtime's sections changed.
- **Read errors.** The project's `subagents.json` is read with the same
  tolerance as the agent types: a workspace that raises `OSError` or
  `ValueError` leaves the user's settings in force. (This replaces "raises in
  the tool call" above.) A `MEMORY.md` longer than 1 MB is not dropped; the
  megabyte that was read is used, an incomplete last character is left off, and
  the text ends with a line saying it was cut.
- **What still reads `context.cwd`.** Three places, all for row 31 (P2a): one
  names a transcript's folder under the Tau home, one records the cwd in the
  transcript's header, and one is the directory a child session is given when it
  has no fork. `schedule_store.py` no longer calls `os.kill`; its lock is
  `flock`. `paths.project_tau_dir(cwd)` had no caller left and was deleted. The
  exit criterion's "no `Path` built from a cwd" is therefore not met by this
  phase: it is deferred to P2a with row 31.
- **What divergence removed, and what it found.** The list is in the design
  (9.4). One test had only ever been skipped here, for a "thinking-off twin"
  this Tau does not have, and was deleted. Removing the guards turned up that
  `/agents` raised a `NameError` wherever it opened its menu (`menu_tasks` was
  never defined, here or upstream); that is fixed in a commit of its own.
- **The verdict on persistent capabilities is "keep"** (design 6.4), with
  `sweep_jobs` added. The persistent flag and the owner are recorded now. The
  wire owes random bytes in the token, and a reclaim that requires `persisted`
  and checks the owner or those bytes.
