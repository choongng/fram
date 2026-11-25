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
- `tau_exec.ForkNotSavedError` (with `kept_at`), `tau_exec.ForkDiscardedError`,
  `tau_exec.workspace.check_fork_label` and
  `tau_exec.local_worktree.git_environment`.
- `JobInfo.reason`; `tau_exec.local_job_store.read_process_start` and
  `read_process_ticks`, `JobRecord.pid_ticks` and the manifest key `pid_ticks`.
- `tau_subagents.jobs_tool.session_jobs` and `OWN_MARK`;
  `tau_subagents.jobs_watch.JobWatcher.error` and `EVERY_JOB`.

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
  token in a local workspace is the job's id. The list marks the session's own
  rows, and an unknown id is answered with the ids the session started.
- **The handles outlive a `/reload`.** Tau imports an extension afresh on a
  reload, so handles kept by the extension's setup, or in a global of its
  module, were lost and the session could no longer stop its own jobs. They are
  kept by session id on the synthetic module in `sys.modules` that `nesting`
  already uses, for the life of the process. `reclaim_job` makes this
  unnecessary, and it goes then.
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
