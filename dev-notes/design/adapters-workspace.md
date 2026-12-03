# Adapters: a workspace for a person's own scope

A design note for the step after hand-offs (`adapters-handoff.md`). Private to
Fram for now.

## 1. What it is for

> @bot please draft a fix for this bug in my workspace

Once a request is in its sender's own scope (a direct message, or a request
handed off from a shared thread), the robot may work on files for them. Where,
and with what, is set by the owner in the correlation table.

## 2. The table entry

```toml
[[principal]]
id = "alice"
roles = ["owner"]
workspace = "~/robot/fram"
links = [{ adapter = "chat", user = "U0" }]
```

Only the owner writes the table, so listing a workspace for someone is the
owner's grant to them. The directory must exist, and must be **a dedicated
clone**, not a checkout anyone works in: the person reviews what the robot did
and pulls from it, as from a colleague.

That matters because writing files is executing code later. A test file, a build
file, a git hook or an agent's instructions run when someone runs them. In a
clone of its own, nothing the robot writes runs until the person pulls it and
looks.

**Review the clone without running anything in it.** Read the change with
`git diff` or `git log -p`, or fetch it into your own checkout and read it
there. Do not run its tests, build it, open it in an editor that runs tasks,
`cd` into it with a git-aware prompt, or commit in it: each can run something
the robot wrote, such as a `conftest.py`, an `.envrc`, `.vscode/tasks.json`,
`.husky/` hooks, `.github/workflows/`, `.gitmodules`, `AGENTS.md` or `.claude/`.
Setting `safe.bareRepository = explicit` in your git config also stops git
trusting a bare repository found inside the clone.

**The operator's grant.** Whoever starts the host may also give an adapter a
workspace (`AdapterHost(workspaces={"kanban": path})`). Then every scope of that
adapter whose plan asks for it gets the tools on that directory, whatever its
audience. It is for an adapter whose every writer the operator trusts, such as a
board only the owner's team edits: whoever can write to the adapter can then
have files written in the directory. The same refusals apply.

## 3. What the host refuses

A workspace is refused, and logged, when it:

- contains, or is inside, the adapters' state directory, the directory holding
  `principals.toml`, Fram's home (`TAU_HOME`), the agents' resources directory
  (`~/.agents`), the directory Fram's packages are installed from (and, for a
  source checkout, its project), or the Python interpreter's prefixes;
- is not an absolute path, an existing directory, or outside `.git`.

## 4. The tools

A plan may ask for `workspace=True`. The host offers the tools only when the
scope's audience is exactly one principal with a workspace; otherwise the run is
refused, like a reach its audience may not have. They are named apart from any
scope tool: `ws_read`, `ws_write`, `ws_edit` and `ws_list`.

They run on one confining `ConfinedWorkspace`, so every path any tool reaches is
checked in one place:

- every path, and the root, is resolved with `Path.resolve()`, and must stay
  within the root; the operation then uses the resolved path;
- no path component may be `.git`, in any case, before or after resolving, nor
  `.git` with trailing dots or spaces, nor `git~1`, which alias it on some
  filesystems;
- no file named `HEAD` is written, nor any file in a directory holding one: git
  takes a directory with `HEAD`, `objects` and `refs` for a repository, and runs
  the commands its `config` names;
- a write goes to a new file beside its target and is renamed over it, so it
  follows no symlink or hard link, and a failed one leaves the old file whole;
- a read opens without following a symlink, and only a regular file with one
  link; an edit keeps the file's line endings and is refused over 1 MiB;
- an error names no path outside the root;
- there is nothing else: no `exec`, no globbing beyond `ws_list`, no jobs;
- a large read is cut off, never copied to a state directory outside the root.

No `bash`: a shell cannot be confined this way. So the robot drafts; the person
runs.

**The assumption.** Resolve-then-use is sound only while nothing can make a
symlink in the workspace during a run. The robot's tools cannot. A person
working in the clone at the same time could, which is one more reason it must be
dedicated.

## 5. Not in this step

- `bash`, or any sandbox that would allow it.
- Git operations: the person commits, or the robot's draft is reviewed as a
  diff.
- A workspace for a shared scope.
- Refusing two principals' workspaces that nest or coincide, and checking that a
  workspace is a git clone.
- Removing directories a write made before it was refused, and listing a huge
  directory without reading it all first.

## 6. How to test it

- the tools appear only in a scope whose audience is one principal with a
  workspace, and a plan asking for them elsewhere is refused;
- a path out by `..`, an absolute path, a symlink, or a `.git` component or
  alias is refused, and so is a FIFO, a hard link read, or a trailing slash;
- no `HEAD`, nor anything beside one, is written;
- a failed write leaves the file whole, an edit keeps CRLF, and a tool error
  names no outside path;
- a workspace inside the adapters' home, Fram's home or Fram's source is
  refused;
- a hand-off confirmed in a direct message can write a file in the workspace.
