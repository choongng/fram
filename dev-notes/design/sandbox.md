# The single-host sandbox

`tau --workspace sandbox` runs a session's workspace, the process that runs its
tools, in a rootless Podman container under gVisor on the same machine. This
note explains what was added, why it is shaped the way it is, and how to test
it. The user's side is in `website/content/guides/sandbox.md`.

## What was added

| Where                                  | What                                                         |
| -------------------------------------- | ------------------------------------------------------------ |
| `src/tau_coding/sandbox/podman.py`     | The container's command line, and the checks before it runs  |
| `src/tau_coding/sandbox/executor.py`   | Starting a container and attaching the session to it         |
| `src/tau_coding/workspace_placement.py`| The `sandbox` placement                                      |
| `src/tau_coding/shell_config.py`       | The `sandbox` settings: image, runtime and limits            |
| `src/tau_coding/session.py`            | Choosing the sandbox, with no fallback                       |
| `deploy/runsc-fram`                    | The runtime wrapper root installs                            |
| `deploy/workload/Containerfile`        | The image the tools run in                                   |
| `deploy/setup-gvisor-host.sh`          | Setting a Debian or Ubuntu machine up, as root, once         |

Nothing in `tau_agent`, `tau_exec` or `tau_wire` changed. The sandbox is a new
way to start the `tau-exec` daemon, not a new kind of workspace.

## How it maps to Pi's design

Pi keeps the agent harness apart from the environment its tools act on. Tau
already runs that environment in a `tau-exec` process of its own
(`local-process`), and talks to it over a socket with the wire protocol. The
sandbox moves that process into a container and changes nothing else: the
harness, the session and the TUI see the same `LocalProcessWorkspace`, built by
`tau_exec.launcher.attach`, as they do for `local-process`. Only the function
that opens a connection to the daemon differs.

## How a sandbox starts

`start_sandbox` in `executor.py`, in order:

1. Refuses a project directory that would put secrets in the container: the
   user's home or one above it, a directory of keys in it (`~/.ssh`, `~/.config`
   and the like), and Tau's home, one in it or one above it.
2. `check_runtime`: Tau is not root, Podman is rootless, and the runtime is a
   regular file root owns, in directories only root can write. A runtime anyone
   else can replace could run the container without gVisor. It is not a setting:
   the image check asks the runtime's own container which kernel it runs, so the
   runtime has to be one root vouches for.
3. Makes `~/.tau/sandbox/run`, readable only by the user, and sweeps it: a
   container or socket directory left by a Tau process that has ended is
   removed. Containers are named for the process that started them (its pid and
   start time, so a reused pid does not match) and labelled with a hash of the
   Tau home, so another Tau home's containers, and live ones, are left alone.
4. Once per image and runtime in a Tau process, `check_image`: the image is in
   the local store (`--pull never`), and a throwaway container from it reports a
   gVisor kernel, can make a Unix socket on a host mount (which needs the
   wrapper's `--host-uds=create`), and has Tau's Python version.
5. `attach`, with an opener that creates and starts the container, waits for its
   socket, and connects. The daemon runs as
   `python -P -m tau_exec.daemon --socket /run/tau/exec`.

If any step fails, `SandboxError` stops the session. `session.py` has no `try`
around it on purpose: a sandbox that was asked for and cannot be had must never
turn into tools running on the host. The CLI prints the reason and exits with
status 1.

## Where the sandbox is asked for

The user asks for it with `--workspace sandbox` or with
`"workspacePlacement": "sandbox"` in `settings.json`. The CLI and TUI read the
setting, but other code builds sessions too, and a sandbox must not be lost
because a caller did not think to pass it. So `CodingSessionConfig`'s
`workspace_placement` defaults to `None`, and `CodingSession.load` resolves
`None` from the setting: the sandbox if it says so, and otherwise this process,
which is what an unnamed placement always meant.

A session that ran in the sandbox records it in the session index, and in its
own file, as a custom entry (`PLACEMENT_NAMESPACE`) written with the file's
first entries, so a file loaded by its path, with no index, says so too.
Resuming it with any other placement is refused (`_refuse_unsandboxed_resume`):
what the model was in the middle of was contained, and should not carry on on
the host unasked.

## How a container ends

The wrapper holds each sandbox in a systemd scope with `MemoryMax` and
`TasksMax`, so the limits apply to the whole sandbox: gVisor's own threads count
toward `TasksMax`. A sandbox past its memory limit is killed, and Podman reports
`OOMKilled`; one that reached its process limit in testing ended with status 2,
which is how runsc exits when it cannot make a thread. `SandboxPeer.settle` asks
`podman inspect` how the container ended, for the warning shown when the next
one starts.

Removing a container comes before deleting its socket directory, and a container
that cannot be removed keeps its directory for a later sweep: the container
could still be writing there. `delete_tree` opens each directory without
following links before it makes it writable, since the container can change what
is there while Tau deletes it.

## The container

`locked_down` in `podman.py` is the part every container shares, the image
check's included:

- `--runtime` the wrapper, `--network none`, `--read-only`;
- `--userns keep-id --user uid:gid`, so files the tools write in the project are
  the user's, and `--cap-drop ALL`, `--security-opt no-new-privileges`;
- `--memory` and `--memory-swap` set to the same value, `--cpus`,
  `--pids-limit`, and a sized `/tmp`. `SandboxSettings` refuses a limit that is
  not positive, so none can be turned off;
- `--http-proxy=false` and no `--env` from the host: the environment is the
  fixed `ENVIRONMENT`, with `HOME=/tmp` and `TZ=UTC`;
- `--hostname sandbox` and `--no-hosts`, since Podman would otherwise copy the
  host's `/etc/hosts`, which names the machine;
- `--entrypoint ""` and `--pull never`.

Under `--userns keep-id` Podman writes the user's own name into the container's
`/etc/passwd` and `/etc/group`. The executor's container mounts, read-only, a
`passwd` and a `group` Tau writes into its run directory (`write_accounts`),
which name the user `user` with the user's ids; git needs some name to look up.
The image check, which needs none, runs with `--passwd=false`, a flag
`podman create` does not have.

The executor's container also runs with `--init`: Podman's small init is PID 1
and reaps what is orphaned in the container. The executor, as PID 1, would not,
and the commands a restarted `ipython` kernel left running would stay as
zombies.

Three bind mounts: the project at `/workspace` (read-write), a private socket
directory at `/run/tau` (read-write), and the executor's own packages
(`tau_exec`, `tau_wire` and the compiled ones they import) at `/opt/tau`,
read-only, from Tau's environment. Mounting the code, rather than baking it into
the image, keeps the daemon the same build as Tau: the wire protocol's version
is a hash of its source, and a daemon of another build is refused at the
handshake. It is also why the image's Python must match Tau's: the compiled
packages are built for it.

## What the host trusts

The daemon in the container is not trusted. What it says about itself is checked
or replaced:

- `Vouched(placement="container", ...)` replaces the placement and id the daemon
  reports, so it cannot claim to be on the host, whose paths the session would
  then read as its own, or to be another workspace and share its trust.
- `max_read_bytes` (64 MiB) bounds a whole-file read, so a daemon that never
  ends a file cannot fill Tau's memory.
- The socket is opened with `O_PATH | O_NOFOLLOW` and checked to be a socket
  before Tau connects, so the container cannot point Tau at another file with a
  symbolic link in the shared directory.
- The daemon gets its own token key, an HMAC of the workspace's id under Tau's
  key (`~/.tau/tau-exec.key`). Tau's key never enters the container; a container
  that leaks its key leaks only its own workspace's tokens.
- `WorkspaceOptions` gives the daemon container paths (`/workspace`,
  `/tmp/tau-exec`), never the host's.
- Tool output is shown with the terminal's control characters taken out
  (`terminal_text`), in the print-mode transcript and the TUI alike, so a
  command cannot retitle, clear or otherwise drive the user's terminal.

Tau still decodes what the daemon sends, CBOR frames on the executor link, in
its own process: a flaw in that decoding is a flaw outside the sandbox. The
guide lists it among what the sandbox does not protect against.

## Secrets in the project

The project directory is mounted read-write, so everything in it is readable and
changeable from the sandbox: `.env` files, credentials, SSH keys, cloud configs,
`.git` hooks. gVisor protects the host outside that directory, not the directory
itself. With no network, the sandbox cannot send what it reads anywhere
directly, but it can write it into files the user may commit or run, and the
model can repeat it to its provider. The guide tells users to keep secrets out
of the tree, or to use a separate checkout or a copy, and lists what else the
sandbox does not protect against: the disk the project and socket directories
are on, code the user runs later, sockets the sandbox makes in the project,
gVisor's own bugs, and containers a killed Tau leaves until the next sweep.

## A hostile project

The sandbox is meant to hold a project that is itself hostile, such as a pull
request under test. Such a project can write anything in `/workspace`, `.git`
included: `core.fsmonitor`, `core.hooksPath`, a credential helper, hooks,
`.envrc`. Whatever on the host runs git, or anything else configured by the
project, in that directory runs the attacker's code outside the sandbox. So in a
sandboxed session Tau starts nothing on the host but Podman:

- The TUI's branch (`WorkspaceGitBranch`) runs `git` through `Workspace.exec`,
  which is the container's. File completion lists through the workspace too.
- Project resources (context files, skills, prompts, themes) are read through
  the workspace as data. Project trust for a container workspace is decided per
  run and never saved. Project extensions do not load at all in a sandboxed
  session, even trusted and with `--project-extensions`: they are found with the
  project's in-process extensions, so the session leaves them out and says so
  with a warning.
- The system prompt names no host path: its working directory is `/workspace`,
  the user's own skills, which are not in the container, are left out of its
  index (`/skill:<name>` still expands one, as `user:<name>`, saying that its
  files cannot be read), and the user's own context files are named
  `user:<file name>` (`_placed_prompt`).
- The tools Tau gives the model run in the executor. An extension tool
  registered in `setup_loop` runs in Tau's process, with the host's network, so
  a sandboxed session leaves those out unless `sandbox.hostTools` is set
  (`ExtensionRuntime.compose_tools(..., host_tools=False)`), and warns which. A
  sandboxed session defers every extension's `setup_executor` to the executor
  process (`attach_executor_host`), whose tools are the only ones marked
  `runs_in_executor` and kept. Tau has no built-in web, MCP or provider-side
  tool. A child session works in its parent's workspace and executor, the same
  container, and its `setup_executor` tools are sent there too; one that cannot
  be is not offered.
- An extension sent to the executor is readable there by what the model runs. Of
  a package, only its Python files are sent, with the files its module's
  `EXECUTOR_FILES` patterns name; any other file stays on the host, with a note
  saying which. A pattern is relative to the extension's directory, and the
  loader refuses one that is absolute or climbs out; a match that a link leads
  out of the directory is not sent. The guide warns to keep secrets out of
  extension source and these files.

Podman is started in `/`, never in Tau's own directory, which may be the
project. The extension installer and the updater run git and `uv` on Tau's own
install, and sign-in opens a browser, but none of these is reached from a
session's tools.

What the container can learn about the machine is in the guide: the hardware's
CPU count, memory, uptime and clock, and the user's numeric id, but not the
user's or the machine's name, nor the time zone. gVisor hides the CPU's model.

## The host setup

`deploy/setup-gvisor-host.sh` installs gVisor's apt key only if its fingerprint
is the one written in the script, leaves an existing `/usr/local/libexec` as it
is, and checks that every directory above the runtime is root's alone.
`deploy/runsc-fram` treats any argument `create` as the create command: that can
only make it ask for limits on a command that needed none, while finding the
subcommand by position would need runsc's table of global flags, and a mistake
there would start a sandbox without its limits. The workload image is named by
tag, with a `BASE` build argument for a digest the user has checked.

The image has IPython 8 or later, for the `ipython` tool's kernel, since the
sandbox has no network and nothing can install it there later. The image check
also asks for it, and a missing one is a logged warning, not a refusal: the
sandbox does not know which tools a session uses. The tool's own message says
that a sandbox's image must have IPython. The extension's `setup_executor` lives
in `tau_exec.ipython_tool`, which the executor in the container can import,
since `tau_coding` is not mounted there.

## What was left out

- Remote workspaces, and launching on other machines: this is one host only.
- Network access, even to a proxy: a sandbox that needs packages gets them in
  its image.
- Reusing one container across sessions: each session starts its own (its child
  sessions share it), and background jobs end with it.

## How to test it

```bash
uv run pytest tests/test_sandbox.py tests/test_session_placement.py \
  tests/test_workspace_placement.py tests/test_runsc_fram.py
```

These need no Podman: `tests/test_sandbox.py` runs `start_sandbox` against a
fake `podman` that serves a real `tau-exec` daemon on the socket, and checks the
command line flag by flag, every check's refusals, the key derivation, the
sweep, how a container's end is reported, that a container that cannot be
removed keeps its directory, that deleting follows no link, and that a cancelled
image check removes its container, and that the container names neither the
machine nor the user. `tests/test_session_placement.py` checks that a session
naming no placement gets the sandbox the settings ask for, and that a sandboxed
session is not resumed outside one, by its id or by its file, nor offered host
tools unless `hostTools` is set; that it and its child run `setup_executor`
tools in the executor; that its prompt names no host path; that only an
extension's Python source is sent; and that project extensions are refused with
a warning.

`tests/test_sandbox_gvisor.py` starts real sandboxes. It is skipped unless
Podman, the runtime and the image for the running Python are installed. It
checks from inside the container that the kernel is gVisor, the project is at
`/workspace` and shared with the host, there is no network, the user's home, SSH
keys and Tau's home are absent, an environment variable set in Tau is not passed
in, the code mount is read-only, it has no capabilities, it cannot connect to a
socket the host listens on in the project, a container killed from outside is
replaced on the next call, it is named `sandbox` and its user `user`, and that
nothing is left after close. Another checks that a child session's
`setup_executor` tool runs in its parent's container, and that no second one
starts. A second end-to-end test makes a hostile project (git config and hooks,
`.envrc`, a project extension, each of which would touch a file outside the
project) and checks that loading a trusted session over it, reading its branch,
running git in it and reloading start nothing on the host but Podman, none in
the project, and that none of them ran. Its in-container git half is skipped,
with a reason, if the image has no git.

By hand:

```bash
cd /path/to/a/scratch/project
tau --workspace sandbox -p "run uname -r, pwd, and ls ~"
```

`uname -r` ends in `-gvisor`, `pwd` is `/workspace`, and `~` is `/tmp`.
