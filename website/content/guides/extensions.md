---
title: Extensions
description: Extend Tau with plain Python — custom tools, slash commands, hooks, dialogs, and message rendering.
---

Extensions are Python modules that customize a Tau session: they add tools,
slash commands, and process-local provider definitions; observe the agent event
stream; and intercept tool calls, tool results, and user input. The design
follows Pi's extension system, adapted to Python.

An extension is written in up to three parts, one for each place its code runs:
beside the model's loop, where the files and commands are, and where the session
is drawn. Each part is a function the module defines, and a module defines only
the ones it needs.

## Quick start

Create `~/.tau/extensions/greet.py`:

```python
from tau_exec import TextPart, ToolOutcome, ToolSpec

GREET = ToolSpec(
    name="greet",
    label="Greet",
    description="Greet someone.",
    parameters={
        "type": "object",
        "properties": {"who": {"type": "string"}},
    },
    prompt_snippet="Greet someone by name.",
)


async def run_greet(arguments, ctx):
    return ToolOutcome(content=[TextPart(f"Hello, {arguments.get('who', 'world')}!")])


def setup_executor(tau):
    tau.register_tool(GREET, run_greet)
```

Start `tau` and the model can call `greet`. `setup_executor(tau)` is one of the
three entry points; Tau calls it once at startup with an API object.

## The three entry points

| Entry point | Runs | Its API offers |
|---|---|---|
| `setup_executor(api)` | where the workspace is: the files and the commands | `register_tool` for tools that act on the workspace |
| `setup_loop(api)` | beside the model's loop | hooks and events, prompt sections, providers, commands, skills, tools that need the session, messages, dialogs |
| `setup_frontend(api)` | where the session is drawn | message and tool renderers, the sidebar, component widgets, dialogs |

Today all three run in one process. They are kept apart so that an executor can
run in a container or on another machine, and a frontend in another process,
without an extension being rewritten. Two rules follow from that:

- Each entry point gets its own API object, with only what belongs to its place.
  Asking one for something another offers raises an error that names the entry
  point to use: calling `register_message_renderer` in `setup_loop` says to
  define `setup_frontend(api)` and call it there.
- The parts of one extension do not share Python objects. `setup_loop` and
  `setup_frontend` talk over the [event bus](#extension-to-extension-events), in
  plain data: the loop part emits, the frontend part listens.

A module needs at least one entry point, and each must be a plain `def`, not an
`async def`. Tau calls them in the order `setup_executor`, `setup_loop`,
`setup_frontend`, so the loop sees the executor's tools and the frontend sees
everything it may draw. An extension loads whole or not at all: if any entry
point raises, what the earlier ones registered is removed and the failure is
reported as a diagnostic.

Coming from an extension that defines `setup(tau)`? See [Porting from
`setup()`](#porting-from-setup).

## Install an extension

Install a trusted extension from Git with the same command shape as Pi:

```bash
tau install git:github.com/owner/repository
tau install git:github.com/owner/repository@v1.2.0
tau install https://github.com/owner/repository.git
```

Tau clones the repository into `~/.tau/extensions/<repository>` and loads it on
the next Tau startup. A pinned ref may be a tag, branch, or commit. Replacing an
existing install requires an explicit opt-in:

```bash
tau install git:github.com/owner/repository@v1.3.0 --force
```

Local files and package directories work too:

```bash
tau install ./my_extension.py
tau install ./my-extension
```

A local file is copied into `~/.tau/extensions/`. A directory is copied and must
contain `extension.py` or declare `[tool.tau].extensions` in `pyproject.toml`, so
it remains discoverable without `-e`. Local virtual environments, VCS metadata,
and Python cache directories are not copied.

The installer validates discovery metadata without importing the extension.
It does not install Python dependencies, maintain a package registry, or provide
remove/update commands yet. Install dependencies into Tau's Python environment
separately when an extension requires them. Extensions execute arbitrary Python
with your user permissions, so review the source before installation.

## Where extensions live

| Location | Loaded |
|---|---|
| `~/.tau/extensions/` | by default |
| `<project>/.tau/extensions/` | only after project approval **and** `--project-extensions`; `setup_executor` only |
| any file or directory | with `tau -e PATH` (repeatable) |
| an installed Python package | by default, when it declares a `tau_coding.extensions` entry point; once switched on, for a `tau_coding.optional_extensions` one |

A file named with `-e` is loaded as you named it, with all three entry points,
even when it sits inside `<project>/.tau/extensions/`: `-e` paths load before
the project's trust is settled, and the project directory then skips the file as
a duplicate.

### Trusted built-in extensions

Tau may bundle product capabilities as `BuiltInExtension` declarations. A
built-in is not a special provider or command branch: its declaration names the
same entry points (`setup_loop`, `setup_executor`, `setup_frontend`), which
receive the normal API objects and register tools, commands, process-local
providers, hooks, or later extension capabilities through the same runtime.

Built-ins load once per staged runtime, before user, explicit, and trusted
project sources. They still load with `--no-extensions`, because that flag turns
off filesystem discovery rather than capabilities shipped in Tau itself. Their
code is trusted as installed package code and never counts as ambient project
input, so a built-in alone cannot trigger project trust.

Declarations are hidden by default. Hidden means omitted from ordinary
extension-name counts, not inactive: detailed runtime metadata retains the
`built-in` source, stable `built-in:<name>` source ID, and hidden flag. Setup
exceptions are isolated diagnostics and all partial registrations from that
source are removed. Reload, resume, new-session, and cwd replacement use fresh
generations; retiring an old generation invalidates captured APIs, removes its
registrations, and cancels generation-owned provider refresh work. Generic core
loading never checks a built-in capability's name.

Within a directory, `*.py` files are extensions, and a subdirectory
containing `extension.py` is a package-style extension — its sibling
modules are imported with relative imports (`from . import helper`).
Names starting with `_` are skipped.

Larger extensions that keep their code in a package (e.g. a `src/`
layout) can declare their entry files in `pyproject.toml` instead of
placing `extension.py` at the directory root:

```toml
[tool.tau]
extensions = ["src/my_ext/extension.py"]
```

The manifest takes precedence over an `extension.py` in the same
directory; each declared file loads as a package rooted at its parent
directory, so sibling modules stay importable with relative imports. The
extension is named after the entry's parent directory (or after the file
itself when it isn't named `extension.py`).

One caveat: `tau -e` on an entry **file** loads it standalone — no
package, so relative imports fail. Once an extension has sibling
modules, always pass a directory: the package directory itself, or the
repo root when a manifest declares the entry.

### Files your executor code reads

When `setup_executor` runs in a `tau-exec` process of its own, an extension
loaded from a file or a folder is sent there as source. A single file goes
alone; a folder goes whole, except in a sandbox, which is sent only the folder's
Python files, because whatever the sandbox is sent the model can read. Name any
other file `setup_executor` opens in `EXECUTOR_FILES`, glob patterns relative to
the extension's own directory, and it is sent too, to the same place beside the
source:

```python
from pathlib import Path

EXECUTOR_FILES = ["words.txt", "data/*.json"]


def setup_executor(api):
    words = (Path(__file__).parent / "words.txt").read_text()
    ...
```

`**` stands for any number of directories, and `*` and `?` do not match a hidden
name, so `**/*` leaves out `.env` and `.git`; name a hidden file to send it.
`__pycache__` is never sent. An extension with a pattern that is absolute,
climbs out with `..` or names nothing is not loaded. A matched link that leads
out of the directory, and a pattern that matches nothing, are left out with a
note. The source and these files together may be at most 8 MiB.

A single-file extension's directory is the one it sits in, often shared with
other extensions, so name its files exactly rather than with `*`. Keep secrets
out of these files as out of the source. An installed package extension is
imported by name, with its package's own files, and needs none of this.

### Installed package extensions

A Python distribution installed in Tau's environment can ship an extension by
declaring an entry point in the `tau_coding.extensions` group. The entry point's
name is the extension's name, and its value is the module that defines
`setup_loop`, `setup_executor` and `setup_frontend`:

```toml
[project.entry-points."tau_coding.extensions"]
my_ext = "my_ext.extension"
```

The value names a module, never a function. A declaration such as
`my_ext = "my_ext.extension:setup"` is refused with a diagnostic that says what
to declare instead.

An extension that needs setup before it can work, such as a program the user
must install, can be declared in the `tau_coding.optional_extensions` group
instead. It is installed but off until the user switches it on with
`/extensions on my_ext`.

Package extensions count as user extensions: they load by default, and
`--no-extensions` turns them off. They load after user, explicit and built-in
extensions, so a directory extension or `tau -e` path with the same name wins.
To work on an installed extension, load your working copy with `-e` under the
same name, and the installed copy is skipped with a duplicate-name diagnostic.
To skip installed extensions without uninstalling them, list their names in
`TAU_DISABLE_PACKAGE_EXTENSIONS`, separated by commas.

Fram ships one itself: `ipython`, which adds the [`ipython`
tool](/reference/tools/#ipython), a persistent Python kernel, and the `%` prompt
prefix that runs a cell in it. It is optional, so switch it on with
`/extensions on ipython`.

The module imports under its own package name, like any installed package, so
`/reload` re-runs its entry points but does not re-import its code. Their source
is `package` and their source ID `package:<module>`.

### Switching extensions off

`/extensions` lists the extensions in your extension directory and the installed
package extensions, and switches them off or on without moving files or
uninstalling anything. In the TUI it opens a checklist; **Enter** or **Space**
switches the highlighted extension, and **Escape** applies the changes.
Elsewhere, name them: `/extensions off my_ext`, or `/extensions off a on b` to
make several changes in one go. Tau reloads after a change, so it takes effect
at once.

The names switched off are saved in `extension-settings.json` in the Tau home,
as `{"disabled": [...]}`, and optional package extensions switched on as
`"enabled": [...]`, so the choice holds in every project and later launch until
it is switched back. A `tau -e` path is never skipped. An extension in your
extension directory shadows a `tau -e` path of the same name, and switching it
off lets the `-e` path load instead; a package extension that a `-e` path
shadows is not offered. Built-in and project extensions are not listed here:
built-ins always load, and project extensions follow project trust. Switching is
refused while a run is going.

### Project extensions

An extension under `<project>/.tau/extensions/` is code that lives in the
workspace, so it runs only where the workspace is. Tau calls its
`setup_executor` and nothing else: it can publish tools, and a tool's
`prompt_snippet` and `prompt_guidelines` reach the system prompt with it. Its
`setup_loop` and `setup_frontend` are never called, and a diagnostic names them,
as a warning when the extension's tools did load and as an error when it defines
nothing else. Hooks, commands, providers, prompt sections, skills and anything
drawn belong in a user extension (`~/.tau/extensions/`), a `tau -e` path or an
installed package.

Before a project decision, built-in, user-global, and explicit `-e` extensions
may handle the `project_trust` event. The event contains canonical cwd, mode,
UI availability, and bounded category counts—never protected contents. Return
`ExtensionTrustResult("approve" | "decline" | "defer", remember=...)`; the
first decisive result wins, errors safely defer, and remembered results save
only the exact cwd before project loading. Project extensions cannot approve
themselves.

After built-ins, filesystem extensions keep their existing precedence; on name
conflicts (extension names, tool names, command names) the first registration
wins. `--no-extensions` disables directory and package discovery (explicit `-e`
paths and trusted built-ins still load). `/reload` awaits
`session_shutdown(reason="reload")` on the outgoing extension generation, clears
its UI, re-imports every extension and re-runs its entry points, then awaits
`session_start(reason="reload")` on the new generation. Use those lifecycle
hooks to stop and restart background work and to remount UI.

> **Security.** Extensions execute arbitrary Python inside your session.
> Project extensions are therefore off by default. Trust approval and
> `--project-extensions` are both required. Project trust is not a process,
> filesystem, network, credential, tool, model, or prompt-injection sandbox.
> While the executor runs in Tau's own process, which is the only arrangement
> today, a project extension's `setup_executor` runs on your machine with your
> permissions, and project trust is what guards it.

## The extension API

```python
def setup_executor(tau):                     # ExecutorAPI
    tau.register_tool(spec, execute)         # tau_exec.ToolSpec + async function


def setup_loop(tau):                         # LoopAPI
    # registration
    tau.register_tool(agent_tool)            # tau_agent.tools.AgentTool
    tau.register_provider(dynamic_provider)  # process-local
    tau.register_command("name", handler, description="...")
    tau.register_prompt_prefix("%", handler, description="...")  # like `!`
    tau.add_prompt_guideline("Never commit directly to main")
    tau.add_prompt_section("Review procedure", "Read the diff, then run tests.")
    tau.register_skill_dir(Path(__file__).parent / "skills")  # load skills from disk
    tau.on("event_name", handler)            # or @tau.on("event_name")
    tau.events.on("channel", handler)        # the bus; tau.events.emit(...) sends

    # actions — valid once the session is bound, not during setup_loop
    tau.send_user_message("text", deliver_as="follow_up")  # or "steer"
    tau.send_custom_message("text", custom_type="my-ext:status", details={...})
    await tau.context.run_tool("greet", {"name": "Ada"})  # an extension tool, for the person
    await tau.append_entry("my-ext:records", {"key": "value"})
    await tau.set_label(entry_id, "checkpoint")  # None or empty clears
    tau.notify("message", "info")            # "info" | "warning" | "error"
    tau.set_inference_provider("deepinfra")   # Hugging Face route; None resets
    tau.set_tools_enabled(["agent"], False)   # switch tools off; True puts them back

    # read-only context
    tau.context.cwd, tau.context.model, tau.context.provider_name
    tau.context.workspace             # the session's Workspace: its files and commands
    tau.context.available_providers             # callable provider IDs
    tau.context.available_model_choices         # ModelChoice(provider_name, model)
    tau.context.inference_provider             # fixed route or last automatic observation
    tau.context.inference_provider_mode        # "automatic" or "fixed"
    tau.context.session_id, tau.context.session_name
    tau.context.thinking_level, tau.context.system_prompt
    tau.context.available_thinking_levels       # modes the active model supports; () if none
    tau.context.paths                 # resolved TauPaths snapshot
    tau.context.project_trusted       # bool: were this cwd's project inputs approved?
    tau.context.project_trust_resolution  # full ProjectTrustResolution, or None
    tau.context.is_running, tau.context.has_ui
    tau.context.switched_off_tools    # names set_tools_enabled switched off
    tau.context.transcript   # parent conversation, deep-copied AgentMessages
    tau.context.entries("my-ext:records")   # what append_entry wrote there, oldest first
    await tau.context.create_model_provider()  # a provider of its own; see below
    tau.context.resolve_model(provider="local")  # ModelChoice it would use; checked
    tau.context.provider_settings     # ProviderSettings, for a child session; or None
    tau.context.resource_paths        # TauResourcePaths, for a child session; or None
    tau.context.skills                # the Skills the session finds
    tau.context.model_speed("qwen3")  # measured tokens/s; see below

    # interactive UI dialogs (async; see "UI dialogs" below)
    await tau.context.ui.select("Title", ["a", "b"])   # -> str | None
    await tau.context.ui.confirm("Title", "message")   # -> bool
    await tau.context.ui.input("Title", "placeholder") # -> str | None
    await tau.context.ui.editor("Title", "prefill")    # -> str | None
    tau.context.ui.notify("message", "info")           # same as tau.notify

    # what the frontend shows (see "Status, widgets and the prompt" below)
    tau.context.ui.set_status("my-ext", "3 problems")  # None removes the entry
    tau.context.ui.set_widget("my-ext", ["line", "line"])  # None removes it
    tau.context.ui.set_title("review")
    tau.context.ui.set_editor_text("/commit ")


def setup_frontend(tau):                     # FrontendAPI
    tau.register_message_renderer("my-ext:status", render_status)
    tau.register_tool_renderer("greet", render_call=..., render_result=...)
    tau.events.on("channel", handler)        # listens; a frontend does not emit

    # host-framed sidebar sections, drawn from a bus handler once the
    # session has started (see "Sidebar sections" below)
    if tau.ui.sidebar.supported:
        tau.ui.sidebar.set_section("status", title="Status", content=["[green]ready[/green]"])
    tau.ui.components                        # see "Component widgets" below
    await tau.ui.select("Title", ["a", "b"])  # the same dialogs as the loop's
```

`context.available_providers` and `context.available_model_choices` expose the
same effective runtime inventory used by Tau's model picker. Providers without
usable credentials are omitted. Model choices include dynamic extension
providers and runtime-refreshed, account-specific catalogs when available. Each
choice is a frozen `ModelChoice(provider_name, model)`, so extensions can
filter the returned IDs without accessing provider credentials or mutable
session internals.

`set_inference_provider(route)` lets provider-specific extensions select a
Hugging Face inference-provider route for the active session. A provider name
sets `context.inference_provider_mode` to `"fixed"`; Tau sends that explicit
suffix and preserves it on resume. Passing `None` clears the fixed route and
selects `"automatic"` mode, where every request sends the bare model ID. Other
providers reject the operation.

Read `context.inference_provider` together with the mode. In fixed mode it is
the outbound route. In automatic mode it is only the last provider reported by
Hugging Face, if any; Tau records that value for diagnostics but never reuses it
as a suffix.

An entry point must be a plain `def` (not `async def`). Event handlers may be
sync or async and always receive `(event, context)`; the context is freshly
created for each dispatch. Action methods raise `ExtensionError` if called
before the session is bound — register handlers in `setup_loop` and act on
events instead.

#### Resolved filesystem paths

`tau.context.paths` is a read-only `TauPaths` snapshot for the active session.
If the host supplies `TauResourcePaths.paths`, that object is authoritative and
preserves custom `TauPaths.home` and `TauPaths.agents_home` locations. Otherwise
Tau derives one as
`TauPaths(home=resource_paths.root, agents_home=resource_paths.agents_root or ~/.agents)`.
In other words, `root`/`home` controls Tau's user data and extension directory,
while `agents_root`/`agents_home` controls `.agents` resources; the project
`cwd` remains separate. `ExtensionRuntime(paths=custom_paths)` exposes its
constructor paths immediately, before `load`; a later `load` makes its
`TauResourcePaths` snapshot authoritative.

The snapshot belongs to the extension generation. After `/reload` (and other
fresh-generation replacement flows), a context captured from the outgoing
generation is stale: even reading `context.paths` raises `ExtensionError`. Read
`context.paths` again from the new generation's context.

#### Building child sessions

An extension can construct its own `CodingSession`s in-process (for example a
subagent tool) with `CodingSession.load(CodingSessionConfig(...))`. Two config
fields are the seam for that:

- **Trust.** A headless child resolves project trust on its own and, with the
  default `trust_default="ask"` / `trust_interactive=False`, lands untrusted —
  so it silently loses the project's skills, `AGENTS.md`, and project
  extensions even when the user already approved the repo for the parent.
  Forward the parent's decision instead:

  ```python
  child = await CodingSession.load(
      CodingSessionConfig(
          ...,  # provider, model, storage, cwd, resource_paths for the child
          trust_override="approve" if tau.context.project_trusted else "decline",
      )
  )
  ```

  `tau.context.project_trust_resolution` exposes the full frozen
  `ProjectTrustResolution` (`trusted`, `source`, `saved_path`, ...) for
  diagnostics. Do not approve unconditionally: a repo the user declined would
  otherwise get its project inputs loaded into every child.

- **Tool allow-list.** `CodingSessionConfig.tools` only replaces the built-in
  tool set; every extension-registered tool is composed on top afterwards.
  `CodingSessionConfig.allowed_tool_names=frozenset({"read", "bash"})` filters
  the *final* composed list by name — on initial load and again on every
  `/reload` — so the restriction cannot be bypassed by an extension tool and
  does not need to be re-applied by the host. `None` (the default) keeps every
  tool; unknown names are ignored. Pair it with `skills_enabled=False` for a
  child that should also get no skills.

- **Removing tools.** For a child that keeps all its tools but some, call
  `child.remove_tools(names)` once it has loaded and before it runs; during a
  run it raises `RuntimeError`. It returns the names it had and took, ignores
  the rest, rebuilds the system prompt, which lists the tools, and keeps them
  removed across `/reload` and a resume of the same session. The removal belongs
  to the session object, not its file: a different session, or a fresh
  `CodingSession.load` of the same file, has every tool again.

### Child sessions

`await tau.start_child(spec)` starts a worker session of the extension's own,
and returns a `ChildHandle` on its run. Everything that crosses this API is
plain data. The spec is a `ChildSpec`:

```python
from tau_coding.extensions import ChildSpec

handle = await tau.start_child(
    ChildSpec(
        prompt="Find where the config file is parsed, and report.",
        append_system_prompt="You are a code reader. Change nothing.",
        allowed_tool_names=frozenset({"read", "bash"}),
        max_turns=6,
        data={"reader": {"focus": "config"}},
    )
)
result = await handle.wait()
print(result.final_text, result.stop_reason, result.usage.output)
```

- `provider`, `model` and `thinking` default to the parent's. `max_turns` is a
  budget the child is told about, and its last turn is a report.
  `allowed_tool_names` filters its tools.
- The child acts on the parent's workspace, unless `cwd` gives it a directory of
  its own, or `fork="worktree"` a git worktree of the parent's workspace. A
  worktree's changes are saved on a branch when the child ends, named by
  `result.fork_ref`.
- `data` is a JSON object the child's extensions read in `setup_loop` as
  `tau.launch_data`. It is one free-form object for all of them, so keep yours
  under your extension's name. It is `None` in a session that is not a child.
  `tau.context.parent_session_id` names the parent.
- The child inherits the parent's `tau.set_tool_env` values as they are when it
  starts. What its own extensions set goes over them, and `tool_env` goes over
  both.
- `bash_timeout` is the timeout of a `bash` call that names none.
  `reasoning_guard` is `"on"`, `"off"` or a budget in characters, as
  `--reasoning-guard` takes it. Both default to the parent's.
- With `session_start=True`, the child's extensions get `session_start` with
  reason `"child"` before its run, each time it starts or resumes.
- `current_child_load()`, from `tau_coding.extensions`, tells a child's
  `setup_loop` that it runs in the task loading that child: it returns
  `ChildLoad(parent_session_id, child_id)` there and `None` anywhere else, the
  tasks that task starts included. The task ends with the load, so a context
  variable set in it reaches what the load starts and nothing after.

The handle:

- `handle.events` iterates over the child's events in order, ending with the
  run. They are kept until read, up to 1000. After that the oldest are dropped
  and counted in `handle.dropped_events`, so a reader that is slow, or absent,
  never holds the child up.
- `handle.steer(text)` queues a message for the child's next turn.
- `handle.cancel()` asks it to stop, and `wait()` then reports `"aborted"`. A
  running `bash` command is killed. `write` and `edit` are left to finish.
- `handle.wait()` returns a `ChildResult`: `final_text`, `stop_reason`, `usage`,
  `session_path`, `error`, `fork_ref` and `dropped_events`. A child that fails
  ends with `stop_reason="error"`, and the parent carries on.

A child's session is a JSONL file under the project's session directory, in
`children/<id>.jsonl`, and the parent records it as a `tau:child` entry.
`await tau.resume_child(handle.id, "Now check the tests too.")` loads it again
from that file, with its history, and returns a new handle. That works after the
handle was dropped, after `/reload`, and after a restart, as long as the parent
is still on the branch where it started the child. A child runs once at a time:
resuming one that is still loading or running raises `RuntimeError`. A worktree
child cannot be resumed, because its worktree is gone. Children do not show in
`/resume`.

Children do not outlive their parent. Quitting, `/reload`, `/new` and `/resume`
cancel the children still loading or running, and wait for them to close, before
`session_shutdown`. Until that is done, `start_child` raises `RuntimeError`,
from a `session_shutdown` handler too. A child that a `session_start` handler
starts on `/new` or `/resume` belongs to the session moved to. A `/new` or
`/resume` that fails after `session_shutdown` leaves the parent where it was,
with its children closed; they can be resumed by id. Several children can run at
once, in Tau's process. `data` and `tool_env` are written to the parent's
session file, so do not put secrets in them.

### Local-backend registrations

An extension can pair a provider layer with a provider-neutral local backend:

```python
def setup_loop(tau):
    tau.register_provider(provider)
    tau.register_local_backend(backend)
```

A backend declares structured text, secret, and choice fields plus asynchronous
configuration, refresh, status, and optional doctor/reset/model-management
operations. The host renders the values and owns confirmation, cancellation, and
idle checks; backend code never receives Textual widgets. Configuration is one
transaction, so validation or safe-state failure does not replace the prior
configuration. Secrets stay out of representations and host diagnostics.

The backend and provider must be registered by the same source and generation.
If another source shadows the provider, the backend can remain inspectable but
cannot use, reset, or manage models through the shadowed layer. Retired or
reloaded generations cancel their backend work and ignore late results. See the
[local backends guide](/guides/local-inference/).

### Dynamic providers

`register_provider` installs a complete `DynamicProvider` layer owned by the
calling extension source and current runtime generation. A provider may start
dormant with no models, and supplies exactly one runtime mechanism: an
`OpenAICompatibleTransport` descriptor or a custom runtime factory. Use
`ProviderModel` values for known metadata; leave unknown fields as `None`.

Authentication is explicit: `RequiredApiKey`, `OptionalApiKey`, or `NoAuth`.
Stored credentials win over the configured environment variable. Optional or
absent keys omit `Authorization`; Tau never synthesizes a local key. Static
transport/model headers cannot provide `Authorization`; custom schemes must be
resolved by an auth strategy at runtime. Resolved keys, headers, and arbitrary
auth provenance stay out of provider representations and diagnostics. Runtime
creation replaces custom auth exceptions with a categorical host error; Tau's exact
required-key strategy still reports its actionable missing-credential guidance.
Nested JSON compatibility metadata is deeply frozen while registered and copied to ordinary
JSON containers only when a runtime transport is created.

Discovery is snapshot-oriented. A `refresh_models` callback returns a complete
`ProviderModelSnapshot`; the registry validates and publishes it atomically.
Concurrent callers share work only when their layer and `allow_network` policy
match, and each caller keeps its own timeout. Opposite network policies never
alias. The last timeout and explicit cancellation leave the coalescing table before
returning, so an immediate retry invokes fresh discovery. Tau requests task
cancellation once, then waits up to 0.25 seconds from that request without
re-cancelling a callback's `finally` cleanup. Reload, session replacement, and final
close await this cooperative drain. Once reload/replacement publishes its new state,
caller cancellation is contained until outgoing cleanup finishes and the operation
returns the adopted result; it never reports cancellation as though publication
rolled back. Before publication, the replacement remains the explicit owner of its
candidate providers. Cancellation or failure during outgoing shutdown or incoming
start closes those candidates exactly once without closing the active provider;
success transfers ownership once. Final close uses one durable close task and
propagates cancellation only after the extension registry and every session-owned
runtime provider have each been closed once. A callback still running at the bound is reported as contained—not
drained—and a process-owned supervisor keeps its task and generation registry
reachable until it actually finishes; it cannot publish after source replacement or
retirement. Timeout, malformed output, and other failures retain the current
snapshot.

A server that loads models on demand cannot describe one it has not loaded. Set
`learns_from_use=True` on the provider if `refresh_models` can say more once a
model has answered: a session then refreshes the provider after the first answer
of a model whose window, inputs or thinking levels are not all known. A model
whose `thinking_levels` include `default` starts there, and is sent no thinking
field at that level.

Dynamic definitions are runtime overlays—not durable configuration. Tau never
copies them into `catalog.toml`, `providers.json`, sessions, or generic extension
storage. Provider source ownership comes from the canonical entry path assigned by
the host, not the display name. The loader freezes all discovered source IDs before
importing any extension, so import/setup code cannot change ownership by retargeting
an entry or parent symlink. The stored ID is used for duplicate checks, every API
registration, and complete failed-setup cleanup. Separately loaded same-name
extensions therefore form independent provider layers; repeating the exact entry
source in one runtime is ignored with first-loaded precedence. Tools and commands
still use their first-registration-wins name registries. Removing a source reveals
the preceding complete layer, including the exact durable provider baseline. The contracts are
frontend-free and callbacks must not return Rich/Textual values.

Phase 6 validates these contracts with a permanent second fake backend and a
small test-only Ollama adapter. The trusted built-in `llama.cpp` provider uses
the same seams; no production Ollama backend is shipped. Provider discovery and
backend status may use different protocol endpoints, and `NoAuth` is a first-
class option. Its connection, cache, and troubleshooting behavior are covered
in the [local inference guide](/guides/local-inference/). Router
management and Hugging Face model mutations remain outside this phase.

### Tools

A tool is registered in one of two places, by what it needs.

**A tool that acts on the workspace** (reads or writes files, runs commands) is
registered from `setup_executor`. `register_tool(spec, execute)` takes a
`tau_exec.ToolSpec`: a name, label, description and a hand-written JSON-schema
`parameters` mapping. `execute(arguments, ctx)` is an async function that
returns a `tau_exec.ToolOutcome`. `ctx` is a `ToolCallContext`:

- `ctx.workspace` is the calling session's workspace. Read files and run
  commands through it (`read_file`, `write_file`, `edit_file`, `remove_file`,
  `list_dir`, `glob`, `exec`) and not through `open` or `subprocess`, so the
  tool keeps working when the workspace is not on the machine the loop runs on.
  `remove_file(path, missing_ok=False)` removes a file or a link, never a
  directory, and raises `FileNotFoundError` when nothing is there unless
  `missing_ok` is set. `exec(ExecSpec(...), output, stderr=None)` starts a
  command and streams its output, standard error merged in, to the `output`
  sink; give `stderr` a sink to have standard error apart.
  `run(workspace, spec)` returns `(output, status)` and
  `run_split(workspace, spec)` returns `(stdout, stderr, status)`. Each keeps at
  most 64 MiB of a stream: past that the command is killed and the call raises
  `OutputStreamError`, as `run_kept` below does too. An `ExecSpec` has a
  `command` for the shell or an `argv`, and may set `cwd`, `env` (variables
  added), `unset` (names removed first; one in both is set), `stdin`, a
  `timeout`, `contained=True` (kill what the command left in its process group
  when it exits) and `scratch=True` (a fresh `TMPDIR`, removed when the command
  ends). These names, with `ListSink`, `Process`, `Sink` and `ExecStatus`,
  import from `tau_coding.extensions`, as does `Workspace`, the type of
  `tau.context.workspace`. `fork(kind="worktree", label=...)` gives a private
  copy of the workspace, a git worktree, for work that should not touch the
  original. End the copy with `conclude(description=...)`, which saves what
  changed on a `tau-agent-<label>` branch, or with `discard()`. `fork` raises
  `tau_exec.ForkUnavailableError` where the workspace is not a git repository
  with a commit, and `ValueError` for a label that is not letters, digits, `.`,
  `_` and `-`. `conclude` raises `tau_exec.ForkNotSavedError` when the changes
  could not be saved; the copy is then kept, at the error's `kept_at`. It raises
  `tau_exec.ForkDiscardedError` for a fork that went when the workspace it was
  made from was closed or ended.
  `start_job(tau_exec.JobSpec(label=..., argv=[...]))` starts a command that is
  not tied to the call that started it, and returns a `Job`. Ask the job for its
  `info()`, read its log with `tail(start=..., max_bytes=...)`, `wait` for it
  and `kill` it; `list_jobs()` gives the jobs of the registry, newest first, and
  `watch_jobs(sink)` puts a `JobInfo` in a sink each time a job appears in the
  registry or its status changes. A spec may set a working directory, variables
  added to the environment, a time cap and a limit on the log's size. A
  workspace that runs jobs lists `"jobs"` in the `features` of its `info()`. A
  job ends with the workspace that started it: when the session closes, a job
  still running is sent `TERM` and, two seconds later, `KILL`. Call
  `await job.persist()` for a job that should run on. It returns a token, as
  bytes; keep `token.hex()` with `tau.append_entry`, since an entry is JSON, and
  in a later session `reclaim_job(bytes.fromhex(...))` gives a `Job` for the
  same job, or raises `tau_exec.JobNotFoundError` when the job's record is gone.
  A reclaimed job is never ended by a close. Give a persisted job a time cap,
  since nothing else stops one whose token is lost.
  `sweep_jobs(older_than=seconds)` forgets the jobs that ended longer ago than
  that, and returns how many; a job with no end recorded is kept for at least an
  hour after it last wrote anything. A `JobInfo` has the job's `owner`, which is
  what its `JobSpec` named, and `persisted`. If the loop is killed and never
  closes the session, a job that was not persisted keeps running until its time
  cap.
- `ctx.tool_call_id` identifies the call.
- `ctx.cancel` is set when the user interrupts; a long tool should stop and
  return what it has.
- `ctx.updates` is `None`, or a sink for progress:
  `await ctx.updates.put(ToolOutcome(...))` becomes a `tool_execution_update`
  event and drives the TUI's live progress line.

An extension can also run a command for a model to read:
`run_kept(workspace, spec, name=...)` runs a command to its end and returns a
`KeptRun`, the record the bash tool's results get on their way to the
transcript: `exit_code`, `timed_out`, `killed`, `duration_seconds` and `passed`,
the whole `output` (standard error merged in), `kept_at`, the copy saved as
`run-<name>.txt` in the workspace's kept-output directory, and `view`, the
output as a bash result shows it, with `(no output)` for none, a closing line
for a command that did not exit 0, and long output cut in the middle with a
marker naming `kept_at`. Pass `limits=BufferLimits(...)` to cut it elsewhere.
Use it for a command the extension runs on its own behalf, a check say, whose
result a model will read. It is not a tool call: it is not in the transcript and
no `tool_result` hook sees it. `run_kept`, `KeptRun` and `BufferLimits` import
from `tau_coding.extensions`.

To report a failure to the model, return `ToolOutcome(..., is_error=True)` with
the explanation as its text, or raise. Raise `tau_exec.ToolInputError` for
arguments the tool cannot accept.

**A tool that needs the session** (it starts child sessions, reads the
transcript, opens a dialog, sends a message) is registered from `setup_loop`.
There `register_tool` takes a plain `tau_agent.tools.AgentTool` with an async
`execute_fn(tool_call_id, arguments, signal=None, on_update=None)` that returns
an `AgentToolResult`. An `execute_fn` that accepts `on_update` receives a
callback taking an `AgentToolResult` for progress.

A tool that starts a child session gives it a workspace handle and the parent's
executor:
`CodingSessionConfig(workspace=handle, executor=api.context.executor, ...)`,
where `handle` is `api.context.workspace` or a fork of it. The child then offers
the same workspace tools as its parent, each acting on the child's handle. A
child that works in a fork reads its project's skills, context files and prompt
templates from the fork. Pass `resources_workspace=` the parent's handle to have
it read them from the parent's workspace instead.

Either way, give the tool a `prompt_snippet` to list it in the system prompt's
"Available tools" section, and `prompt_guidelines` for usage guidance tied to
the tool. Registering a tool with a built-in's name (`read`, `write`, `edit`,
`bash`) replaces the built-in. Between extensions, the first registration of a
name wins.

`set_tools_enabled(names, enabled)` switches registered tools off, or back on,
for a person choosing what the model may use. It returns the names it changed. A
tool switched off leaves the model's tool list and the system prompt, and stays
off across `/reload` and across `/new` and `/resume`, until it is switched on
again. It raises `RuntimeError` during a run, which keeps the tools it started
with. `tau.context.switched_off_tools` lists the names that are off.

Before a tool runs, the agent loop checks the call's arguments against
`parameters`. A call that does not fit is not run: the model gets one error
listing every problem (missing required keys, wrong types, values outside an
`enum`, keys not declared when `additionalProperties` is `false`), with the path
of each. The check covers `type`, `required`, `properties`,
`additionalProperties`, `enum` and `items`, and ignores other keywords. An empty
`parameters` mapping is not checked, and an optional argument sent as `null`
counts as not sent. Nothing is coerced. To accept other shapes, pass
`prepare_arguments` (a keyword of the executor's `register_tool`, a field of
`AgentTool`): a function that rewrites the arguments into the declared shape.
The loop checks its result and passes that to the tool. It may be async.

By default the TUI shows an unrecognized tool call as `name {arguments}`
(truncated). How a tool's row is drawn is the frontend's business, so it is
registered from `setup_frontend`, by the tool's name:

```python
def setup_frontend(tau):
    tau.register_tool_renderer(
        "greet",
        render_call=lambda arguments: f"▸ greet {arguments.get('who', 'world')}",
    )
```

`render_call(arguments) -> str | None` renders a friendly one-line invocation
(Pi's `renderCall`): for example a subagent tool showing its `description`
argument rather than the raw JSON. `render_result(result, expanded=...)` returns
the Rich markup shown for the result. Either may return `None` to fall back to
the generic formatting. The tool may come from the extension's own
`setup_executor` or `setup_loop`, or be registered later, for example from a
`session_start` handler: who draws a row is decided when the row is drawn. An
extension draws the rows of its own tools only, so a renderer for a tool that
another extension registered is ignored, with a diagnostic the first time that
row is drawn. A project extension has no `setup_frontend`, so its tools are
always drawn with the generic formatting. Renderer errors are swallowed
(diagnosed once per tool) and never crash the UI. An `AgentTool` that sets
`render_call` or `render_result` itself has them dropped, with a diagnostic that
points here.

A result too large to show whole is saved to a file and cut to a window (see
[Large tool results](context.md#large-tool-results)). Set `output_window` to say
which part is worth keeping: `"ends"` (the default) keeps the start and the end
around a marker, `"head"` the start, `"tail"` the end, and `"whole"` all of it.
Use `"whole"` for a result that is useless with a piece missing, such as a
sub-agent's final report. Tau still cuts a `"whole"` result larger than 1/8 of
the context window, so keep such results short. `ToolSpec` and `AgentTool` both
have the field.

While a tool is executing, the TUI animates its row: a braille spinner
stands in for the line's leading marker (`→ ` / `▸ `) and, after the first
second, a live elapsed time is appended (`… (1m 23s)`). Keep `render_call`
output to a single line starting with a marker like `▸ ` so the spinner has
something to replace.

For behavioral guidance not tied to any tool, `add_prompt_guideline(text)`
adds a line to the system prompt's Guidelines section (de-duplicated at
build time; `/reload` rebuilds the prompt when guidelines change).

For structured, always-on context, `add_prompt_section(title, body)` appends a
free-form section after cumulative user and project `APPEND_SYSTEM.md` files and
`--append-system-prompt` content. The title may be `None`; a title is rendered
as a level-two Markdown heading. Bodies may contain paragraphs, lists, and code
blocks without being forced into a guideline bullet:

````python
def setup_loop(tau):
    tau.add_prompt_section(
        "Review procedure",
        """Read the complete diff before editing.

```bash
uv run pytest
```
""",
    )
````

Sections compose in extension load and registration order. Empty bodies and
multi-line titles are ignored with a resource diagnostic. Registrations are
source-owned, so failed setup, `/reload`, and generation retirement remove them
along with the extension's other contributions.

#### Final submissions and terminating tools

A custom tool can submit the final answer and skip the automatic follow-up model
response by returning `terminate=True`:

```python
return ToolOutcome(
    content=[TextPart("Results submitted.")],
    details={"summary": "All checks passed", "actionItems": ["Ship it"]},
    terminate=True,
)
```

A loop tool's `AgentToolResult` takes the same `details` and `terminate`.

Validate and accept the submission before returning this flag. If submission
fails, raise a tool error instead so the model can correct it. The caller can
consume structured values from the result's `details` rather than parsing another
assistant response. This avoids an unnecessary model call just to say "submitted."

This follows Pi's **batch** rule: every final tool result in the assistant's batch
must explicitly set `terminate=True`. All sibling tools still finish; mixed
terminating/non-terminating batches continue normally. Only final results after
tool-result hooks count, not progress updates. Queued steering or follow-up
messages can still trigger another response. Normal result/message/turn/run events
are emitted, with no synthetic cancellation. `terminate` is runtime-only metadata;
it is not stored on the transcript's `ToolResultMessage`.

There is no dedicated built-in `terminate` or `finish_turn` tool. Name your tool
for its purpose, such as `submit_results`. See
[`structured_output.py`](https://github.com/huggingface/tau/blob/main/examples/extensions/structured_output.py)
for a complete example:

```bash
tau -e examples/extensions/structured_output.py
```

Ask Tau to "Summarize this repository and submit a structured output." The example
returns `headline`, `summary`, and `actionItems` in `details` and renders them as
ordinary tool-result text; it does not write an external file. Call it alone as
the final action to avoid the mixed-batch continuation rule.

For stricter host-controlled stopping, the portable harness also accepts a
[`finish_turn` callback](/internals/agent-loop/#host-controlled-turn-finalization).
That callback is a harness configuration API, not an extension registration API.

### Skill directories

`register_skill_dir(path)` tells Tau to read Agent Skills from another directory
on disk, in place. `path` must be a skills directory: a directory whose
subdirectories each contain a `SKILL.md` file, such as a plugin's `skills/`
tree. This is how a plugin that ships skills (for example a Claude Code
marketplace plugin) is reused without editing its layout.

```python
from pathlib import Path


def setup_loop(tau):
    tau.register_skill_dir(Path(__file__).parent / "skills")
```

Contributed skills load at the lowest precedence, so a skill in `~/.tau/skills/`
or the project's `.tau/skills/` overrides a same-named skill from a plugin. The
path must exist when `setup_loop` runs; a missing or non-directory path is
ignored with a diagnostic. Contributions are de-duplicated by resolved path and
owned by the registering extension, so failed setup, `/reload`, and generation
retirement drop them. Skills become available to `/skill:<name>` and the
`<available_skills>` index on the next load or `/reload`.

### Commands

`register_command(name, handler, *, description, usage, aliases)` adds a slash
command. Handlers receive `(args: str, context)`, and may return a `str` shown
to the user. A handler that has to wait for its answer, to read a file through
the workspace for example, is written `async def`: Tau awaits it and then shows
the text. The prompt takes no further input until the handler has answered, so
keep it short. Built-in commands cannot be overridden. Extension commands appear
in the TUI autocomplete automatically.

### Prompt prefixes

`register_prompt_prefix(prefix, handler, *, description, runs_during_run=False, complete=None)`
adds a character that, typed at the start of the prompt, sends the prompt to the
extension instead of the model, as `!` sends it to the shell. The TUI highlights
it while you type, shows a row while it runs, and `-p` runs it too. Typed twice,
it marks the prompt private.

The handler is `async def handler(prompt, context)`. `prompt` is a
`PrefixedPrompt`: `prompt.text` is what follows the prefix, and `prompt.private`
is True when the prefix was doubled. The handler adds what it wants to the
conversation with `send_custom_message(..., trigger_turn=False)`, and returns a
notice for the person, or `None`. An exception becomes a notice.

The prefix is one of `$ % & : ; = ? ^`. These start no Markdown, so a prompt
that begins with a heading, a list, a quote or code is never taken for one. `!`
is the session's own, and the first extension to register a prefix keeps it; the
others get a diagnostic. With `runs_during_run=False` the prompt waits for the
agent to be idle, since the messages it adds would join the run.

With `complete`, the prefix completes the prompt when the person presses Tab. It
is `def complete(text, cursor, context)`, sync or async: `text` is what follows
the prefix and `cursor` the caret's offset in it. It returns a
`PromptCompletion(start, end, matches)`, the span of `text` to replace and a
tuple of `PromptCompletionMatch(text, kind)`, or `None` for nothing. Both types
come from `tau_coding.extensions`. An exception completes nothing and is
reported once.

### UI dialogs

`tau.context.ui` gives the loop part of an extension host-provided interactive
dialogs (Pi's `ctx.ui`); the frontend part has the same four on `tau.ui`. All
four dialog methods are `async`:

```python
choice = await tau.context.ui.select("Deploy to", ["staging", "prod"])
ok     = await tau.context.ui.confirm("Deploy?", "This ships to production.")
name   = await tau.context.ui.input("Release name", "e.g. v1.2.0")
notes  = await tau.context.ui.editor("Release notes", "## Changes\n")
```

- `select(title, options, *, timeout=None) -> str | None` — a picker;
  returns the chosen option, or `None` if cancelled.
- `confirm(title, message, *, timeout=None, confirm_label=None, destructive=False) -> bool` —
  a question with Cancel and a confirming button; returns `True` only if
  confirmed. `confirm_label` names the confirming button for what it does
  (`"Delete"`, `"Deploy"`); without it the button reads `OK`. `destructive=True`
  says confirming removes or overwrites something: the TUI draws the button in
  the error colour and starts on Cancel, so Enter does not confirm by accident.
- `input(title, placeholder="", *, timeout=None) -> str | None` — a text
  prompt; returns the text (empty string on an empty submit), or `None` if
  cancelled.
- `editor(title, prefill="", *, timeout=None) -> str | None` — an editor for
  several lines, opened on `prefill`; returns the text, or `None` if cancelled.
  In the TUI Ctrl+S submits and Escape cancels.
- `timeout` is in **seconds**; when it elapses the dialog auto-dismisses and
  returns the cancel default (`None`/`False`/`None`/`None`).

Without an interactive frontend (print mode, `-p`, tests) every dialog
returns its cancel default immediately, so extensions can call them
unconditionally. Check `tau.context.ui.has_ui` (or `tau.context.has_ui`) if
you want to branch on whether a real UI is attached.

In RPC mode the client is the frontend: `has_ui` is `True`, and each dialog is
sent to the client as a request and waits for its answer. See [Extension
dialogs](/reference/rpc/#extension-dialogs) in the RPC reference.

### Status, widgets and the prompt

Four more calls on `tau.context.ui` change what the frontend shows. They return
nothing and wait for nothing, and without an interactive frontend they do
nothing:

- `set_status(key, text)` — one entry of a status line; the TUI shows the
  entries under the prompt, in the order of their keys. A later call with the
  same key replaces the entry, and `None` removes it.
- `set_widget(key, lines, *, placement="above_prompt")` — lines of text above or
  below the prompt (`"below_prompt"`); `None` removes the widget. For a widget
  that is more than text, mount a Textual widget from `setup_frontend` with
  `tau.ui.components.set_slot_widget`.
- `set_title(title)` — the name of the terminal tab. The TUI shows it where it
  shows the session's title, and an empty string returns to that.
- `set_editor_text(text)` — replaces the text of the prompt editor.

They are Pi's `setStatus`, `setWidget` (its string form), `setTitle` and
`setEditorText`. A `/reload`, a new session and a resumed session clear the
statuses, the widgets and the title, as they clear every extension widget. In
RPC mode each call is sent to the client as a request; see [Extension
dialogs](/reference/rpc/#extension-dialogs).

**Driving a dialog from a slash command.** A command handler holds up the prompt
until it has answered, whether it is `async def` or not, so it cannot wait for a
dialog. Instead, spawn a task on the running event loop and return immediately:

```python
import asyncio

def _handler(args, context):
    async def _menu():
        choice = await context.api.context.ui.select("Action", ["deploy", "cancel"])
        if choice and choice != "cancel":
            context.api.send_user_message(f"run {choice}")
    asyncio.get_running_loop().create_task(_menu())
    return None  # any returned text opens a modal the user must dismiss first

def setup_loop(tau):
    tau.register_command("menu", _handler)
```

The task runs on the same event loop as the session, so awaiting the dialog
there is safe. (A loop tool's `execute_fn`, which is already `async`, can
`await tau.context.ui...` directly. An executor tool has no dialogs.)

### Sidebar sections

`tau.ui.sidebar`, in `setup_frontend`, lets an extension contribute a section to
Tau's interactive session sidebar without querying private widget IDs or
importing `TauTuiApp`. The frontend part draws; what it draws usually comes from
the loop part, over the event bus:

```python
TURNS = "my-ext:turns"


def setup_loop(tau):
    turn_count = 0

    @tau.on("session_start")
    def started(event, context):
        tau.events.emit(TURNS, turn_count)

    @tau.on("turn_end")
    def finished(event, context):
        nonlocal turn_count
        turn_count += 1
        tau.events.emit(TURNS, turn_count)

    @tau.on("session_shutdown")
    def stopped(event, context):
        tau.events.emit(TURNS, None)


def setup_frontend(tau):
    def show(turn_count):
        sidebar = tau.ui.sidebar
        if turn_count is None:
            sidebar.remove_section("turns")
        elif sidebar.supported:
            sidebar.set_section(
                "turns",
                title="extension status",
                content=[f"[green]{turn_count}[/green] completed turns"],
            )  # replacing the same key updates it in place

    tau.events.on(TURNS, show)
```

- A frontend has no lifecycle hooks of its own. `session_start` fires in the
  loop once the frontend is attached, so emitting from it, as above, is how the
  frontend part learns that it can draw.
- `sidebar.supported` is `False` in print/headless mode and when
  `sidebar_position` is `"off"`; calls are safe no-ops without a visible
  sidebar.
- `set_section(key, *, title, content)` adds or replaces this extension's key.
  Keys are isolated by extension, so two extensions may both use `"status"`.
  Updating a key preserves its position; removing and re-adding it places it
  after existing extension sections.
- `content` is either a sequence of Rich-markup display lines or a
  `factory(theme) -> textual.widget.Widget`. Prefer lines when possible: they
  need no Textual import and the host owns wrapping, width, scrolling, heading,
  separator, and left/right placement. Factories are rebuilt with the live
  theme and use the same crash isolation as other extension widgets.
- `remove_section(key)` removes the section. The host also clears every
  extension section on reload, session replacement, and shutdown. Responsive
  hiding preserves sections so they return when the terminal grows.

See `examples/extensions/sidebar_status.py` for a complete example.

### Component widgets

> This seam lets an extension mount its own **Textual widgets** into the TUI
> instead of publishing string data. It deliberately makes Textual part of the
> public extension contract (the "component" type *is*
> `textual.widget.Widget`): extensions build against the Textual version tau
> pins, and a Textual major bump is a coordinated break for core and
> extensions together. An extension that runs its own conversations (e.g.
> subagents) builds its own agents strip and in-place conversation view with
> this seam. Prefer strings/data (message renderers, tool renderers, string
> slot widgets) when they are enough — they work in every frontend, including
> print mode; reach for widgets when the extension needs live, interactive UI.

`tau.ui.components` (a `ComponentBridge`), in `setup_frontend`, hosts extension
widgets. Always gate on `supports_components` first — it is `False` in print
mode and on any host without this seam, where every call below is a safe no-op.
The example mounts from a bus handler because the frontend bridge is attached by
the time the loop's `session_start` fires, not when `setup_frontend` runs:

```python
def setup_frontend(tau):
    tau.events.on("my-ext:started", lambda _data: mount(tau.ui.components))


def mount(components):
    if not components.supports_components:
        return  # print mode: stay widget-less but functional

    # A persistent widget above or below the prompt. The factory runs on the UI
    # thread and receives the live theme.
    def build_strip(theme):
        return MyStripWidget(theme)          # a textual.widget.Widget

    components.set_slot_widget("my-widget", build_strip, placement="below_prompt")
    # set_slot_widget("my-widget", None) removes it again.

    # For plain text you can skip the factory (and the Textual import) entirely
    # by passing a list of display lines — the host renders them as Rich markup:
    #   components.set_slot_widget("status", ["[b]ready[/b]", "2 tasks queued"])

    # A pre-dispatch key hook (ports Pi's onTerminalInput): it is consulted
    # before the host's app-level priority bindings AND before the focused
    # widget, so returning True for "escape" preempts the turn-cancel and
    # returning True for "down" preempts completion nav. It fires for EVERY
    # main-screen key regardless of which widget has focus (never while a
    # modal dialog/picker is on top), so it MUST self-gate — e.g. on the
    # prompt text — and return True only for keys it actually consumes.
    def on_key(event, prompt_text):
        if prompt_text == "" and event.key == "down":
            ...            # activate your widget
            return True     # consume the key
        return False        # let it through
    unsubscribe = components.register_key_interceptor(on_key)
```

- `set_slot_widget(key, content, *, placement="above_prompt")` mounts an
  extension widget into a prompt-adjacent slot (`"above_prompt"` — the default —
  or `"below_prompt"`). `content` is either a `factory(theme)` callable or a
  plain list of display lines the host renders as Rich markup (so a text-only
  widget needs no Textual import); passing `content=None` removes that key.
  Multiple keys per placement mount in call order.
- `open_main_view(factory) -> handle` mounts `factory(handle, theme)` as a
  full main-area view *in place of* the transcript (a display-toggled sibling,
  **not** a modal screen), so your slot widgets stay visible and the prompt
  keeps focus — embed your own composer if you want one. `handle.close()`
  restores the transcript; `handle.is_open` reports its state.
- `register_key_interceptor(handler) -> unsubscribe` — `handler(event,
  prompt_text)`; return `True` to consume a key. Pre-dispatch: consulted ahead
  of the host's priority bindings and the focused widget, for every main-screen
  key (never while a modal is on top) — self-gate accordingly. A raising
  interceptor is treated as "not consumed".
- `theme` is the live `TuiTheme`; `get_prompt_text()` reads the prompt editor
  (interceptors already receive it as their second argument);
  `request_render()` re-renders your mounted widgets. Push live updates by
  calling your widget's own `refresh()` (Textual) — the seam does not poll.

The host is defensive: a factory that raises, a widget that crashes in
`render`/`on_mount`, or a throwing interceptor is isolated (quarantined and
diagnosed) so a broken component never takes the TUI down. All mounted widgets
are force-cleared on session rebind (`/resume`, `/new`) and teardown; also clear
your own when the loop part reports `session_shutdown` over the bus.

### Events

Observation events mirror the canonical agent/session stream. Handlers receive
`(event, context)`, run on the session event loop, and may subscribe to one
`type` or use `agent_event` for the complete stream.

| Event | Important payload |
|---|---|
| `agent_start` | — |
| `agent_end` | `messages`, `will_retry` on the session form |
| `agent_settled` | —; the started run has finished teardown and has no automatic retry, compaction, or continuation remaining; dispatched to extensions after interruption even if the cancelling frontend can no longer consume the streamed event |
| `turn_start` | `turn_index`, Unix-millisecond `timestamp` |
| `turn_end` | matching `turn_index`, `message`, `tool_results`, `run_continues`, `run_ends` |
| `message_start` / `message_end` | `message`; assistant usage is at `message.usage` |
| `message_update` | `message`, nested `assistant_message_event` |
| `tool_execution_start` | `tool_call_id`, `tool_name`, `args` |
| `tool_execution_update` | the call fields plus `partial_result` |
| `tool_execution_end` | the call fields plus `result`, `is_error` |
| `queue_update` | `steering`, `follow_up` |
| `compaction_start` | `reason` (`manual`, `threshold`, or `overflow`) |
| `compaction_end` | `reason`, `result`, `aborted`, `will_retry`, `error_message` |
| `entry_appended` | persisted session `entry` |
| `session_info_changed` | session `name`; emitted after automatic naming or `await session.set_session_name(...)` |
| `thinking_level_changed` | `level`; emitted after an explicit thinking-mode change |
| `auto_retry_start` | `attempt`, `max_attempts`, `delay_ms`, `error_message` |
| `auto_retry_end` | `success`, `attempt`, `final_error` |
| `provider_retry` | `attempt`, `max_attempts`, `delay_seconds`, `message`; a provider's own transport retry, transient and not persisted |
| `prompt_cache_miss` | `provider`, `model`, `prompt_tokens`; a large prompt was fully reprocessed by a provider and model that reported a cache hit earlier in the session |
| `workspace_restarted` | `ended`, `pid`, `restarts`, `reload_problems`; the workspace's `tau-exec` died and a new one was started in its place. `pid` is the new process's ID, or null for an executor that is not a process of this host's. Never sent for an in-process workspace |

`message_update.assistant_message_event` is the provider-neutral incremental
stream. Its nested `type` is one of `text_start`, `text_delta`, `text_end`,
`thinking_start`, `thinking_delta`, `thinking_end`, `toolcall_start`,
`toolcall_delta`, or `toolcall_end`. Terminal provider events become
`message_end`, rather than another `message_update`.

`context.session_name` and `context.thinking_level` provide the current values
when an extension attaches or a replacement session starts. Their matching
change events carry snapshots of later updates; no-op assignments do not emit.
Model changes, `/model` and `/local` selections, scoped-model toggles,
provider reloads, and branch/resume can coerce the active thinking level to
what the selected model supports without an explicit `thinking_level_changed`
event, so read the live context when handling other events instead of treating
change events as a complete cache feed.

Extension turn events are session-enriched like Pi's. `turn_start` and its
matching `turn_end` carry the same zero-based `turn_index`; `turn_start` also
carries a Unix-millisecond `timestamp`. The runtime increments the index after
`turn_end` and resets it on the next `agent_start`:

```python
from tau_coding.extensions import TurnEndEvent, TurnStartEvent


def setup_loop(tau):
    @tau.on("turn_start")
    def on_turn_start(event: TurnStartEvent, context):
        context.api.notify(
            f"turn {event.turn_index} started at {event.timestamp}", "info"
        )

    @tau.on("turn_end")
    def on_turn_end(event: TurnEndEvent, context):
        assert event.turn_index >= 0
```

`turn_end` also carries two fields Pi's does not. `run_continues` says whether
the run sends another request after this turn. It is true when the loop goes on,
with tools to answer, or a message is queued, and that includes the follow-up
Tau itself queues after a reply cut off at the output limit. `run_ends` says the
run sends no more requests whatever is queued: at an error, a cancel, the turn
cap, the final report or a `finish_turn` end. A message queued then waits for
the next run. When both are false, the model stopped with nothing queued. Both
are taken before any extension handler runs, so a message a handler queues is
not in them, and queues behind Tau's own. A handler that asks the model to go on
when it stops returns early when either is true, and bounds how often it asks:

```python
def setup_loop(tau):
    asked = 0

    @tau.on("agent_start")
    def on_agent_start(event, context):
        nonlocal asked
        asked = 0

    @tau.on("turn_end")
    def on_turn_end(event: TurnEndEvent, context):
        nonlocal asked
        if event.run_continues or event.run_ends or asked >= 2:
            return
        asked += 1
        tau.send_user_message("Check the tests pass before you stop.")
```

These enriched payloads are defined in `tau_coding.extensions`. The portable
`tau_agent.events.TurnStartEvent` and `TurnEndEvent` intentionally omit session
metadata, so reusable agent code stays independent of session policy.

Lifecycle and intercepting hooks:

| Event | Payload | Handler may return |
|---|---|---|
| `session_start` | `SessionStartEvent(reason)` | — |
| `session_shutdown` | `SessionShutdownEvent(reason)` | — |
| `input` | `InputEvent(text)` | `InputHookResult(action, text, message)` |
| `tool_call` | `ToolCallHookEvent(tool_name, arguments)` | `ToolCallHookResult(block, reason, arguments)` |
| `tool_result` | `ToolResultHookEvent(tool_name, arguments, result)` | `ToolResultHookResult(content, details)` |

- `session_start` fires once the host frontend is attached (Pi's ordering:
  the UI starts before extensions initialize), so handlers can call
  `tau.notify(...)` or open dialogs and they will actually be seen. `reason` is
  `startup`, `reload`, `new`, `resume` or `branch`, or `child` in a child
  session that asked for it (`ChildSpec.session_start`).
- `input` runs on the raw prompt text before skill/template expansion.
  `action="transform"` rewrites it (transforms chain), `action="handled"`
  consumes it without an agent run and shows `message` as a notification.
- `tool_call` runs before a tool executes. `block=True` prevents execution and
  reports `reason` to the model; returning `arguments` rewrites the call. A
  crashing `tool_call` handler blocks the tool (fail-safe). It runs after the
  arguments were checked against the tool's schema, so it never sees a call that
  check refused, and arguments it returns are not checked again.
- `tool_result` can rewrite a result's text `content` or `details`; execution
  error state belongs to the host's tool lifecycle rather than the result payload.

All other handler failures are contained: they are recorded as diagnostics
(visible in `/session`) and never crash the session.

### Extension-to-extension events

`tau.events` is a bus shared by every loaded extension (Pi's `pi.events`), for
one extension to tell another something without importing it, and for the loop
part of an extension to tell its own frontend part what to show:

```python
def setup_loop(tau):
    unsubscribe = tau.events.on("my-ext:job_done", lambda data: tau.notify(str(data)))
    ...
    tau.events.emit("my-ext:job_done", {"id": "job-1"})
```

In `setup_loop`, `tau.events` has `on` and `emit`. In `setup_frontend` it has
`on` only: a frontend listens. Send plain data (strings, numbers, lists, dicts),
not live objects, so that the two parts keep working when they are no longer in
one process.

Channels are plain strings, prefixed by convention with the emitting extension's
name. `emit` is synchronous and fire-and-forget: handlers run in subscription
order, an async handler is scheduled on the running loop, and a failing handler
is recorded as a diagnostic without stopping the rest. `on` returns a call that
unsubscribes; every subscription also ends when its extension is reloaded or
retired.

### Messages and persistence

`send_user_message` delivers a user message into the conversation. During a run
it queues as steering or a follow-up; when the session is idle the TUI starts a
new turn with it — this is how background work reports back. A run that has
emitted `agent_end`, or was cancelled, takes no more messages. In the TUI a
message sent from an `agent_end` or `agent_settled` handler therefore starts a
new turn once that run has finished. Print and RPC modes start no turn for an
extension: there the message joins the follow-up queue and is delivered with the
next prompt. `append_entry(namespace, data)` persists extension-owned data as a
durable session entry replayed on resume, and `tau.context.entries(namespace)`
returns the data of the entries under a namespace, oldest first, so an extension
that keeps state in the session reads it back after a resume or a `/reload`.
Only the entries on the session's active branch are returned: after `/tree`
moves the session to an earlier point, an entry appended past that point is not
read, and it is read again if the session returns to that branch. Compaction
keeps entries, so one appended before a compaction is still returned after it.
What is returned are copies, and changing one does not change the session.
`set_label(entry_id, label)` creates, changes, or clears (`None`/empty) a
bookmark on an existing session entry using the same validation and append-only
storage as the `/tree` label editor. It raises for an unknown entry ID.

### Asking the model outside the conversation

`await tau.context.create_model_provider(provider=None, model=None, thinking_level=None)`
gives an extension a model provider of its own, made as a model switch makes
one: from the session's providers, those an extension registers included, and
its credentials. A request on it is not part of the conversation: the session's
context and prompt cache are left as they were. Use it for a side question, such
as classifying a short text, or to start a child session on a model of the
extension's choosing.

`provider` defaults to the session's provider. `model` defaults to the session's
model on that provider, and to the provider's default model on another.
`thinking_level` defaults to the session's, and a level the model does not offer
is moved to one it does, as a model switch moves it. A provider an extension
registers is made without a level and thinks as its factory set it up. The
result, a `CreatedModelProvider`, names the provider and model the defaults
resolved to; pass its `model` to `stream_response`, and close it when done. An
unknown provider or model raises `ProviderConfigError`, and an unknown thinking
level `ValueError`. A model the provider lists only once it has been reached,
such as a live-only `openai-codex` model, can be named only for the session's
own provider and model.

```python
from tau_agent import UserMessage
from tau_ai import AssistantDoneEvent, AssistantErrorEvent


async def ask(tau, system: str, prompt: str) -> str:
    created = await tau.context.create_model_provider(thinking_level="off")
    try:
        async for event in created.provider.stream_response(
            model=created.model,
            system=system,
            messages=[UserMessage(content=prompt)],
            tools=[],
        ):
            if isinstance(event, AssistantDoneEvent):
                return event.message.text
            if isinstance(event, AssistantErrorEvent):
                raise RuntimeError(event.error.error_message or event.reason)
    finally:
        await created.aclose()
    return ""
```

`tau.context.resolve_model(provider=None, model=None)` returns the `ModelChoice`
(`provider_name`, `model`) that `create_model_provider` would use, and makes no
provider. It takes the same defaults and does not wait, so a tool can refuse a
choice before it reports anything. It raises `ProviderConfigError` for an
unknown provider or model, and for a provider other than the session's that has
no credentials, that is, one not in `tau.context.available_providers`. Name
those providers in the error the model sees, so that it can choose again. The
session's own provider and model always pass, since the session is using them.

`tau.context.provider_settings` is the `ProviderSettings` the session runs with,
or `None` for a session made without them. They are read from the session's own
home, with any model catalog a provider reported while the session ran, so they
hold every model `resolve_model` accepts. Pass them as
`CodingSessionConfig(provider_settings=...)` to a child session the extension
builds, with a provider from `create_model_provider`, so the child sizes its
context and remakes its provider as the session would.

`tau.context.resource_paths` is where the session finds its home: its
credentials, settings, extensions and user skills. Pass them as
`CodingSessionConfig(resource_paths=...)` to the same child, so that it reads
the session's home rather than `TAU_HOME`, and checks the providers it may start
its own children on against the session's credentials. The child gives them its
own `cwd` and decides its own project trust. Given a `root` and no `paths`, the
home is that root, for credentials and provider settings as for extensions and
skills. `resource_paths` is None, with no error, when the session the extension
is bound to does not say where its home is, as a stand-in session in a test may
not; a child given None reads `TAU_HOME`.

Pass `CodingSessionConfig(persist_provider_settings=False)` to that child as
well. The settings it is given hold models only the running session knows, and a
model or thinking choice the child makes would otherwise save them to the home's
`providers.json`. With the flag off the child's choices last for its own run,
and it refuses to change the scoped model list. Children that `start_child`
loads have it off already.

### How fast a model runs

`tau.context.model_speed(model, provider=None, context_tokens=0)` reads what Tau
measured of a model across sessions, the profile `tau profile show` prints, as a
`ModelSpeed`: `decode_tokens_per_second` at a prompt of `context_tokens` tokens,
else at the nearest size measured, and `prefill_tokens_per_second`, the rate an
uncached prompt is read at. Each is `None` until it rests on enough tokens to
trust. `provider=None` (or `""`) takes the model on any provider, and the
measurement with the most evidence answers. Use it to size a timeout before your
own requests have measured anything; it reads a file, so call it off the event
loop when that matters.

### Skills and front matter

To send a turn the way `/skill:<name>` does, so the TUI shows "Using skill"
instead of the whole text, pass
`tau.context.skill_invocation(name, path, content, args)` to
`send_user_message`. `path` is the skill file on the host, `content` its text
with the front matter off, and `args` follows the skill as the user's
instructions. The model is told the path the session's executor reads the file
under, which can differ when the executor does not see the host's files.

`tau.context.skills` holds the skills the session finds in its skill folders
under its project trust, each a `Skill` with its `name`, `path`, `content` and
`description`. They are the ones `/skill:<name>` finds, and a session made with
skills off, which lists none to the model and expands no `/skill:<name>`, still
has them here. `format_skill_invocation(skill)` gives the text `/skill:<name>`
would send for one, naming it by the path the session's executor reads it under;
a second argument follows the skill as the user's instructions. Use it to put a
skill in a prompt of the extension's own, such as a child session's system
prompt. `Skill` and `format_skill_invocation` import from
`tau_coding.extensions`.

`parse_markdown_resource(text)` reads the front matter of a skill, prompt or
agent file the way Tau does, and returns it and the body after it. Front matter
is `key: value` lines; each value is a string with its quotes stripped, and
lists or values over several lines are not read. Parse a file you share with
another extension with it, so both read it alike.

### The environment of tool calls

`tau.set_tool_env(name, value)` sets an environment variable for the commands
`bash` runs, for the model and for a `!` command alike, from the next call on.
An executor tool of an extension finds the set in its call's `ctx.env` and
passes it on to the commands it runs itself; a `register_tool` tool on the loop
side gets nothing. `None` removes the variable again, but cannot unset one the
executor already had. Call it from `setup_loop`, or later from a handler through
the `tau` it closed over, for a value known only then, such as the session's id
at `session_start`. Setting `os.environ` instead reaches only this process: the
executor runs in a process of its own by default, started before most handlers
run, and keeps the environment it started with. A variable is dropped when the
extension that set it last is reloaded or fails to load. A child that
`tau.start_child` starts inherits it (see [Child sessions](#child-sessions)); a
session an extension builds itself with `CodingSession.load` does not. The value
replaces the executor's own, so a variable such as `PATH` is best left alone:
the loop's `os.environ` is not the executor's, which may run elsewhere. The set
is one per session, and any extension may change or remove a variable another
set.

### Custom message rendering

To format an injected message instead of showing it as raw text, register a
renderer in `setup_frontend` and send with `send_custom_message` from the loop
part:

```python
from tau_coding.extensions import CustomMessageView, MessageRenderOptions

def render_status(view: CustomMessageView, options: MessageRenderOptions) -> str:
    icon = "[green]✓[/green]" if view.details and view.details.get("ok") else "[red]✗[/red]"
    line = f"{icon} [bold]{view.content}[/bold]"
    if options.expanded and view.details:
        line += f"\n[dim]{view.details}[/dim]"
    return line  # a Rich-markup string, never a widget

def setup_frontend(tau):
    tau.register_message_renderer("my-ext:status", render_status)

# in the loop part, once the session is running:
tau.send_custom_message(
    "build finished",
    custom_type="my-ext:status",
    details={"ok": True, "duration_ms": 1200},
)
```

- The renderer receives a `CustomMessageView(custom_type, content, details)`
  and `MessageRenderOptions(expanded)`, and returns a **Rich-markup string**
  (e.g. `"[bold]text[/bold]"`). Returning a Textual widget is not supported —
  this keeps extensions free of any TUI toolkit.
- `send_custom_message(content, *, custom_type, details=None,
  deliver_as="follow_up", trigger_turn=True, exclude_from_context=False)`
  behaves like `send_user_message` (the `content` still enters the model's
  context), but the transcript renders it through the matching renderer.
  OpenAI Responses and Codex receive the content as user input, without
  `custom_type` or `details`. During a run it is queued, as `deliver_as` says. On an idle session
  `trigger_turn=True` starts a turn, and `trigger_turn=False` adds the message
  to the conversation and saves it at once, without a turn. Sent from an
  `input` handler, it is shown at once too; sent at another time, it is shown
  with the next prompt's output.
- `exclude_from_context=True` makes the message the person's alone: it is
  shown and kept in the session, and survives `/resume`, but it is never sent
  to the model, and neither compaction nor the `history` tool sees it. Such a
  message starts no turn.
- `context.run_tool(name, arguments)` runs a tool an extension registered for
  the person, outside any turn, as `!` runs `bash`, and returns its
  `AgentToolResult`. The call takes the steps a model's call takes: the tool's
  `prepare_arguments`, the check against its parameters, and the `tool_call`
  and `tool_result` hooks, so a hook that confirms or blocks calls sees these
  too. It raises `ToolReportedError`, which carries the result, when the tool
  reports an error, a hook blocks the call or the arguments are wrong, and
  `KeyError` for a name no extension registered. Cancelling the awaiting task
  sets the call's cancel signal; a tool that does not end within a few seconds
  is abandoned. A prompt handler can be built from `run_tool` and
  `send_custom_message`.
- First registration per `custom_type` wins. If no renderer is registered, or a
  renderer raises or returns a non-string, the message falls back to its raw
  `content` — a broken renderer never crashes the UI.
- Custom rendering works in the interactive TUI and the `-p` print transcript,
  and survives `/resume`. Tau persists it as a first-class `custom_message`
  session entry whose `custom_type` and `details` can be inspected without
  parsing a generic message payload. In the TUI, a custom message appears once its user event is
  confirmed by the run (a moment after delivery), rather than instantly like a
  typed prompt's optimistic echo.

## Growing and maintaining an extension

Extensions have three natural sizes; each step is optional and none
requires packaging:

1. **A single file** (`greet.py`) — the quick start above. No config.
2. **A folder with `extension.py`** — split helpers into sibling modules
   and import them relatively (`from . import helper`). No config.
3. **A repo with a `src/` layout** — declare the entry in
   `pyproject.toml` under `[tool.tau]` (see above). Tau reads only the
   `[tool.tau]` table; whether the repo is also an installable Python
   package is entirely your business (it helps IDEs resolve imports and
   lets tests import modules directly, but Tau never installs or
   `pip`-imports your extension).

Two rules keep all three shapes loadable:

- **Use relative imports between your own modules.** The loader imports
  your extension under a synthetic package name (and never touches
  `sys.path`), so `import helper` won't resolve — `from . import helper`
  will, in every load mode.
- **Feature-detect optional Tau APIs** (`getattr`/`try: import`) if you
  want the extension to load on older Tau versions rather than fail at
  import time.

**Testing an extension.** Load it through the real runtime rather than importing
your modules directly — that exercises discovery, the synthetic package import,
and what each entry point registers exactly as a session does:

```python
from tau_coding import TauResourcePaths
from tau_coding.extensions import ExtensionRuntime

def test_loads(tmp_path):
    paths = TauResourcePaths(
        root=tmp_path / "tau", cwd=tmp_path / "project",
        agents_root=tmp_path / "agents",
    )
    runtime = ExtensionRuntime()
    runtime.load(paths, extra_paths=(EXTENSION_DIR,), include_resource_dirs=False)
    assert runtime.extension_names == ("my_ext",)
```

`extra_paths` takes your extension directory (or repo root with a
manifest); `include_resource_dirs=False` keeps the test hermetic —
nothing from `~/.tau/extensions` leaks in. To monkeypatch module globals
in tests, patch the loaded synthetic module (find it in `sys.modules` by
the `tau_extension_` prefix), not your package's import identity — the
runtime only sees the former.

## Example extensions

See [`examples/extensions/`](https://github.com/huggingface/tau/tree/main/examples/extensions):

- **`ask_user_question.py`** — lets the agent ask one multiple-choice question
  through the host UI (a loop tool, `setup_loop`).
- **`hello_tool.py`** — minimal custom tool (`setup_executor`).
- **`structured_output.py`** — validated final submission with `terminate=True`
  (`setup_executor`).
- **`permission_gate.py`** — blocks dangerous bash commands with the `tool_call`
  hook (`setup_loop`).
- **`sidebar_status.py`** — adds and updates a host-framed sidebar section
  (`setup_loop` counts, `setup_frontend` draws).
- **`prompt_section.py`** — appends a labeled multi-line system-prompt section
  (`setup_loop`).
- **`check_flips.py`** — notes when a bash command that passed earlier in the
  session now fails, from the `exit_code` in its `details`, with the
  `tool_result` hook (`setup_loop`).

A larger, real-world extension is
[rian-dolphin/tau-subagents](https://github.com/rian-dolphin/tau-subagents), a
port of [pi-subagents](https://github.com/tintinweb/pi-subagents) — an `agent`
tool that spawns autonomous subagents in-process with their own tools and system
prompts, foreground and background modes, agent types defined in
`.tau/agents/*.md`, `get_subagent_result` and `steer_subagent` tools, an
`/agents` command, and a custom renderer for completion notifications. This
repository carries its own fork of it in `vendor/tau-subagents/`, written
against the entry points and the workspace described here, and Fram loads that
copy by default. It is the reference for the `[tool.tau]` manifest shape above
(a `src/` layout package). The upstream repository targets upstream Tau and does
not load on this one.

```bash
tau -e ./vendor/tau-subagents     # from a checkout of this repository
# then: "Use a subagent to summarize this repository's architecture."
```

Its `jobs` tool and `/jobs` command show what persisted jobs are for. Every job
the tool starts is persisted and its token is written into the session, so a job
keeps running after the session that started it has closed, and `log`, `wait`,
`kill` and `/jobs <id>` reach any job in the list, whichever session started it.
The list marks the jobs this session started. Its scheduled sub-agents are kept
per session under the Tau home, in `subagent-schedules/`; a schedule file that
an earlier release left in the project's `.tau/subagent-schedules/` is carried
over the first time its session starts again, if the project is trusted, and the
old file is left where it was.

Another extension that runs agents in processes of its own can show them in the
agent strip and `/agents` as well, without importing tau-subagents: it emits
`subagents:external_start` on `tau.events` with its own name as `source`, the
agent's `id` and the absolute path of its session `transcript`, and
`subagents:external_end` with the same `source` and `id` and `ok` when the agent
is done. The viewer follows the transcript as it grows; such a run cannot be
steered or stopped from there, but `/agents` can dismiss one whose end never
came. The fields and limits are listed under "Agents other extensions run" in
`vendor/tau-subagents/README.md`.

## Porting from `setup()`

Earlier versions of Tau called one function, `setup(tau)`, and handed it one
object that could do everything. `setup()` is no longer an entry point. A module
that defines only `setup()` is not loaded, and the diagnostic says so.

To port an extension, move each line of `setup()` to the entry point that offers
it:

| In `setup(tau)` | Now |
|---|---|
| `tau.register_tool(AgentTool(...))`, for a tool that reads or writes files or runs commands | `setup_executor`: `tau.register_tool(ToolSpec(...), execute)` |
| `tau.register_tool(AgentTool(...))`, for a tool that needs the session | `setup_loop`, unchanged |
| `AgentTool(render_call=..., render_result=...)` | `setup_frontend`: `tau.register_tool_renderer(name, render_call=..., render_result=...)` |
| `tau.on`, `tau.register_command`, `tau.register_provider`, `tau.register_local_backend`, `tau.add_prompt_guideline`, `tau.add_prompt_section`, `tau.register_skill_dir`, `tau.send_*`, `tau.append_entry`, `tau.set_label`, `tau.notify`, `tau.context` | `setup_loop`, unchanged |
| `tau.context.ui.select`, `confirm`, `input` | `setup_loop`, unchanged |
| `tau.register_message_renderer(...)` | `setup_frontend`, unchanged |
| `tau.context.ui.sidebar` | `setup_frontend`: `tau.ui.sidebar` |
| `tau.context.ui.components` | `setup_frontend`: `tau.ui.components` |
| `tau.events` | `setup_loop` (`on` and `emit`) and `setup_frontend` (`on`) |

An extension that only registers hooks, commands or prompt text ports by
renaming `setup` to `setup_loop`.

Turning an `AgentTool` into an executor tool is a change of signature:

```python
# before
async def run(tool_call_id, arguments, signal=None, on_update=None):
    return AgentToolResult(content=[TextContent(text="done")], details={...})

# after
async def run(arguments, ctx):
    return ToolOutcome(content=[TextPart("done")], details={...})
```

`tool_call_id` is `ctx.tool_call_id`, `signal` is `ctx.cancel`, and `on_update`
is `ctx.updates`. The fields of `AgentTool` other than `execute_fn`,
`prepare_arguments` and the two renderers have the same names on `ToolSpec`; a
preparer is passed to `register_tool` as its `prepare_arguments` keyword.
Replace `open`, `pathlib` and `subprocess` with calls on `ctx.workspace`.

Some names change with the split. `ExtensionAPI` is now `LoopAPI`, and importing
the old name fails with a pointer here. A loop's `api.ui` is a `LoopUi`, which
has the dialogs; `ExtensionUi`, which adds the sidebar and components, is the
frontend's. `BuiltInExtension.setup_with_context` is now
`setup_loop_with_context`.

Three things do not port line for line:

- **A frontend has no `tau.on`.** Where `setup()` drew from a `session_start` or
  `turn_end` handler, keep the handler in `setup_loop`, have it emit on the bus,
  and draw from a bus handler in `setup_frontend` ([Sidebar
  sections](#sidebar-sections) shows the whole pattern).
- **The parts do not share closures.** State that `setup()` kept in local
  variables for both a hook and a widget now belongs to one part, and reaches
  the other as plain data over the bus.
- **A project extension keeps only its tools.** Under
  `<project>/.tau/extensions/`, only `setup_executor` is called ([Project
  extensions](#project-extensions)).

For an installed package, change the entry point from the function to its
module: `my_ext = "my_ext.extension:setup"` becomes
`my_ext = "my_ext.extension"`. A `BuiltInExtension(name, setup=...)` declaration
becomes `BuiltInExtension(name, setup_loop=..., setup_frontend=...)`.

An extension that must also load on a Tau from before this change can define
`setup()` beside the new entry points. This Tau never calls it; the older one
calls nothing else.

## Not yet supported

Compared to Pi's extension system, Tau does not yet include a complete package
manager (the installer has no registry, dependency installation, remove, or
package-update commands), custom entry renderers (non-context cards),
declarative keyboard-shortcut registration, CLI flag registration,
system-prompt replacement, or context rewriting. The architecture document
(`dev-notes/architecture/phase-21-extensions.md`) tracks the extension design.
