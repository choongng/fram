---
title: "Phase 32: session setup and the TUI read through the workspace"
---

Phase 32 takes the reads a session makes while it starts, and two the TUI makes
while it runs, off the host's filesystem and onto the session's workspace. It is
the second half of part 3 of step P0a of the disaggregation design ([design
doc](../design/disaggregation.md)), after the [phase 31
note](phase-31-workspace-tools-on-the-executor.md), which moved the four tools.

## Why it exists

After phase 31 the model's tools acted on the workspace, and everything around
them still read the loop's own disk: the project's skills, prompts and
`AGENTS.md`, the trust check, the `@` completion list, the branch in the status
line. A session whose workspace is another machine would have run its tools
there and described the wrong project to the model.

After this phase a session started against a `FakeWorkspace`, rooted at a path
that does not exist on the host, loads its project's resources, decides trust,
completes file names and shows a branch without touching that path on the host.

## What was added

```text
tau_coding/resource_files.py   ResourceReader: HostReader, WorkspaceReader
tau_coding/resources.py        ProjectResources: a project's resource paths
tau_coding/path_map.py         PathMap, IdentityPathMap
tau_coding/tui/file_index.py   WorkspaceFileIndex, for prompt completion
tau_coding/tui/git_branch.py   WorkspaceGitBranch, for the status line
tests/test_host_access_lint.py where the source may still reach the host
```

- **One loader, two places.** A `ResourceReader` is the little a loader needs:
  list a directory, read some files, say what exists. `HostReader` reads the
  user's own resources under the Tau home, and `WorkspaceReader` reads the
  project's through `Workspace.list_dir` and `read_files`. `read_skills`,
  `read_prompt_templates`, `read_project_context` and
  `read_system_prompt_resources` are asynchronous and take both.
- **The synchronous loaders stay.** `load_skills` and its siblings run the same
  code over `HostReader`, which never waits, through `run_host`. The vendored
  tau-subagents calls them until P0b.
- **Trust.** `ProtectedResourceDetector.detect_in(cwd, reader)` lists the
  project through a reader. `ProjectTrustCoordinator.resolve_workspace` decides
  about the workspace's project; `resolve(cwd)` is the same decision about a
  host directory.
- **`PathMap`.** A skill that exists only on the loop's host is named to the
  model by `Skill.model_path`, the executor's path for it. The one map so far,
  `IdentityPathMap`, returns the path unchanged.
- **Completion.** `build_completion_state` asks a `CompletionFiles` for the
  tree. The TUI gives it a `WorkspaceFileIndex`, which walks the workspace with
  `list_dir` in the background and tells the app to rebuild an open list when it
  learns something. A keypress reads a cached tuple where it used to walk the
  disk.
- **Branch.** `WorkspaceGitBranch` runs `git branch --show-current` through
  `Workspace.exec` in the background. Drawing reads the last answer.

## Decisions the design left open

- **`TauResourcePaths` is kept.** The design splits it. The vendored extension
  still builds one with `cwd=`, so it stays as the host's view and
  `ProjectResources` carries the workspace's paths beside it.
- **Telling two directories apart.** On the host, two spellings of one directory
  are found by resolving links. A workspace in this process or in a local
  process beside it shares the host's files, so its paths are resolved on the
  host too, and its project is read from the directory its root leads to: the
  one project trust looked at. Any other workspace is not asked where its links
  lead, so its directories are compared as written, and context files read from
  it are also compared by content.
- **The trust key has no workspace ID.** A `LocalWorkspace` takes a new ID each
  time it is made, so a stored key holding it would ask on every run. A
  workspace in this process or a local process beside it shares the host's files
  and is keyed by its root as a host directory, canonical as
  `canonicalize_project_path` makes it, in the store as it was. Links are
  followed, so a workspace rooted at a link inside a trusted directory is the
  directory the link leads to and does not inherit that trust. The root is
  resolved as it was given: a `..` after a link steps back from where the link
  led, as it does when the files are read. Any other workspace, and one whose
  root the host cannot find, gets a decision for the run only. A lasting key
  waits for the workspace descriptor in P2a.
- **One name for the project folder.** `project_resources` must be told the
  folder's name, and a session gives it `TauResourcePaths.project_dirname`, the
  name the trust check used. `ProtectedResourceDetector` must be told it too,
  and the coordinator gives it the name its store's `TauPaths` holds. With a
  default the two could differ, and a folder nobody was asked about could be
  read.
- **Project extensions.** They are still imported from the host. They load only
  when the trusted project is the session's own host directory, so trusting a
  project elsewhere never imports code from the directory Tau was started in.
- **The index is walked, not globbed.** `glob("**")` cannot leave out
  `node_modules`, and stops at its limit before reaching the files that matter.
  The walk lists one directory at a time and stops at 50,000 paths or 32 levels.
  It goes level by level, nearest the root first, so that a tree past the limit
  is known from the top down and one huge directory cannot hide the ones beside
  it. It shows a link to a directory and does not go into it: what is behind a
  link may be any size, or the tree itself. The old walk on the host went
  depth-first and followed such links.
- **Staleness.** Neither the index nor the branch is told when files change. The
  index is looked at again when it is used and its last look is two seconds old.
  The branch is asked for every five seconds from its first use until the TUI
  closes, whether or not anything is drawn, and the status line is redrawn only
  when the answer differs. A redraw that comes while git is being asked may
  follow a change the answer will miss, so one more check follows that one.

## Moved to P2

Four rows of the design's inventory were not converted, because until P2 every
workspace shares the host's files and each needs something P2 brings. The design
doc lists the reasons under section 10.1.

- Rows 28 and 29, the sidebar and template editors: an origin marker on each
  resource, and a save in the workspace as careful as the host's. P2b.
- Row 30, project themes: theme loading made asynchronous. P2b.
- Row 31, `cwd` as a label: the workspace descriptor. P2a.

`tests/test_host_access_lint.py` lists each function of the TUI that still
touches the host's files, with its row. A new host read fails the test, and so
does an entry left behind after its row is converted. It also lists the modules
outside `tau_exec` that start a process: the updater and the extension
installer, and the two OAuth modules, which open the user's browser.

## Breaking changes for the next release

- A session given a `workspace` loads the project's skills, prompts, context
  files and system-prompt files from that workspace's root, not from
  `CodingSessionConfig.cwd`.
- Project trust is decided about the workspace's project. For a workspace that
  does not share the host's files, nothing is saved to `trust.json` and the
  request offers only the two run-only choices. The stored key and the file
  format are unchanged.
- `ProjectTrustStore.set`, `trust_parent` and `remove` raise `ProjectTrustError`
  for a `CanonicalProjectPath` that names a workspace, and `nearest` returns
  `None` for one.
- Project extensions load only when the trusted project is the session's host
  directory.
- `tau_coding.tui.render_compact_session_info` and
  `CompactSessionInfo.update_from_session` no longer run git. They show the
  `git_branch` they are given, `--` by default.
- `tau_coding.tui.widgets.GIT_BRANCH_RECHECK_SECONDS` moved to
  `tau_coding.tui.git_branch`.
- The status line no longer watches `.git/HEAD`. It used to show a switched
  branch at the next redraw, and never while Tau sat idle. Now git is asked
  every five seconds, so a switch shows within about five seconds, idle or not,
  and can be missing for that long after a redraw.
- Git is given 5 seconds to name the branch, where it had 0.5. A slow repository
  that used to show `--` now shows its branch.
- `CanonicalProjectPath` gains a second field, `workspace`, empty for a host
  directory. Code that builds one positionally, compares one or unpacks it by
  field is affected; `CanonicalProjectPath(path)` still names a host directory.
- `ProtectedResourceDetector` requires `project_dirname`. It no longer falls
  back to `TAU_PROJECT_DIRNAME`; `ProjectTrustCoordinator` passes the name from
  its store's paths, which still follows that variable by default.
- A session whose own workspace is rooted at a symbolic link is asked about,
  keyed by, and reads its project from the directory the link leads to. This is
  what `--cwd` through a link already did.
- In the TUI, `@` and `!` completion comes from an index, so a file made a
  moment ago can be missing for up to two seconds, and a tree past 50,000 paths
  is completed in part. `build_completion_state(cwd=...)` reads the host as
  before.
- `@` completion in the TUI no longer offers what is inside a symbolic link to a
  directory. The link itself is offered, and `!` path completion still lists
  what it leads to. Suggestions also come level by level, files nearest the root
  first, where they came depth-first.
- The skill index in the system prompt names each skill by `Skill.model_path`.
  With the identity map this is the same path as before.
- Context files read from a workspace are dropped when an earlier one has the
  same content.

## How it maps to Pi

Pi reads resources, trust inputs and the branch from the process's own disk, and
has one process. This phase keeps Pi's loaders and their precedence rules and
changes only whom they ask, which is what lets the brain and the hands later sit
in different places.

## How to test it

```bash
uv run pytest tests/test_resource_files.py tests/test_session_workspace.py
uv run pytest tests/test_project_trust_workspace.py
uv run pytest tests/test_tui_file_index.py tests/test_tui_git_branch.py
uv run pytest tests/test_host_access_lint.py
```

In the TUI, type `@` and part of a file name, create a file in another terminal
and type again a few seconds later. Switch branch in another terminal, leave Tau
alone, and watch the status line follow within about five seconds.
