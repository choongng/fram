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

## New public names

- `CodingSessionConfig.resources_workspace`, `CodingSession.executor` and
  `ExtensionContext.executor`.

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
