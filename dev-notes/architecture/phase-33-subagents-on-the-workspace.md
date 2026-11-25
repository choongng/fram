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
