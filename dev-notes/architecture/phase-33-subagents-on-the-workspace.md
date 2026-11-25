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

## Decisions made on the way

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
