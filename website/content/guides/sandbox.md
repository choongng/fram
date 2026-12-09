---
title: Sandboxed tools
description: Run a session's tools in a rootless container under gVisor, with no network and only the project writable.
---

With `--workspace sandbox`, the tools a session runs (`read`, `write`, `edit`,
`bash`, and the tools extensions add to the workspace) run in a container under
[gVisor](https://gvisor.dev), on your own machine. The container has no network
but its own loopback, can write only to your project directory and its own
scratch space, and is held to a cap on memory, CPU and processes. Tau talks to
the tools in it over a Unix socket, and removes the container when the session
ends.

```bash
tau --workspace sandbox
tau --workspace sandbox -p "run the tests and fix what fails"
```

The model and its provider are unaffected: Tau itself, with your credentials,
runs outside the sandbox as usual. Only the tools are inside.

## What you need

- Linux with systemd and cgroup v2: Debian 12 or later, or Ubuntu 24.04 or
  later.
- Rootless Podman 4.3 or later, gVisor's `runsc`, and `jq`.
- The runtime Tau runs the sandbox with, `/usr/local/libexec/fram/runsc-fram`,
  installed by root. It is a small wrapper around `runsc` (`deploy/runsc-fram`)
  that lets the sandbox make the socket Tau reaches it by, and holds each
  container to its memory, CPU and process limits.
- A workload image, built by you, for the Python Tau runs on.

Tau does not run the sandbox as root, and refuses to.

## Set the machine up

From a checkout of Tau, as root, once:

```bash
sudo deploy/setup-gvisor-host.sh
```

It installs Podman, `runsc` from gVisor's own apt repository, `jq` and the
runtime, checks that every directory above the runtime is root's and writable by
root alone, and checks that your account has the range of user ids rootless
Podman needs. It can be run again; it changes only what is missing.

Then, as yourself, build the workload image. Its Python must be the one Tau runs
on, because the executor's compiled dependencies are mounted into it from Tau's
own environment; if they differ, Tau says which it needs:

```bash
podman build --build-arg PYTHON=3.13 \
  -t localhost/fram-workload:3.13 deploy/workload
```

The image is Debian's Python image with `git`, `ripgrep` and IPython (for the
[`ipython` tool](/reference/tools/#ipython)), named by its tag; to build from a
digest you have checked, pass
`--build-arg BASE=docker.io/library/python@sha256:...`. The sandbox has no
network, so nothing can be installed from inside it unless you turn
[egress](#installing-packages-egress) on: add what your projects need to
`deploy/workload/Containerfile` and build again. Tau never pulls an image; it
uses the one in your image store.

## What the sandbox can see

| In the container | What it is                                                                     |
| ---------------- | ------------------------------------------------------------------------------ |
| `/workspace`     | Your project directory, read-write                                             |
| `/run/tau`       | The directory the executor's socket is in, read-write, not capped (see below)  |
| `/tmp`           | Scratch space, capped, gone with the container; also `$HOME`                   |
| `/opt/tau`       | The executor's own code, from Tau's environment, read-only                     |
| everything else  | The image, read-only                                                           |

The container runs as your user id, with no capabilities, no network but
loopback (so a test server and its client, or an app and its database, can talk
inside it), and an environment of its own: `HOME=/tmp` and a few fixed values.
None of your environment variables, such as API keys or proxy settings, is
passed in. Your home directory, Tau's home (`~/.tau`) and its credentials, SSH
keys, and every other directory outside the project are not there.

Two of these are directories on your machine that the sandbox can write to: the
project, and `/run/tau`, which is a directory of its own under
`~/.tau/sandbox/run`, deleted when the container is removed. Neither is held to
a size: what is written there is written to your disk.

Paths in the session are the container's: the model sees its project at
`/workspace`, and the session is labelled `/workspace`. Its system prompt names
no path on your machine: your own instruction files, such as `~/.tau/AGENTS.md`,
are named by their file names alone, and your own skills, which are not in the
sandbox, are not listed for the model (`/skill:<name>` still gives one whole,
named `user:<name>`, and says that the files it refers to cannot be read).

### What it can learn about you and your machine

Inside, the user is named `user` (with your user and group ids, so that files it
writes in the project are yours), the machine is named `sandbox`, and the time
zone is UTC. Your user name, your machine's name, its `/etc/hosts` and your time
zone are not there.

What it can still read:

- **Facts about the hardware**: the number of CPUs, the memory size, the uptime
  and the clock. gVisor reports its own kernel version and hides the CPU's model
  name. These can tell one machine from another, but not where it is or whose it
  is.
- **Your user id**, usually 1000.
- **Everything in the project**: its `.git/config` names its remotes, and may
  name you (`user.email`), as may its commit history.

## Secrets in the project directory

**The project directory is mounted read-write.** Code the model runs in the
sandbox can read and change every file in it: `.env` files, credentials, SSH
keys, cloud configs, a `.git` directory's remotes and hooks, anything you keep
in the tree. gVisor protects your machine outside that directory, not the
directory itself.

The sandbox has no network, so what it reads cannot be sent anywhere directly.
But it can be written into files, which you may later commit, push or run, and
the model may repeat it in its replies, which go to your model provider.

So:

- Keep secrets out of the project tree: in your home directory, a secret
  manager, or environment variables, none of which the sandbox sees.
- Or point the sandbox at a separate checkout or a copy of the project that
  holds none, and review what comes back before you use it.
- Review changes to files that run code, such as `.git/hooks`, build scripts and
  CI configs, before you run them outside the sandbox.

Tau refuses to mount, as a project, your home directory or a directory above it;
`~/.ssh`, `~/.gnupg`, `~/.config`, `~/.local`, `~/.aws`, `~/.kube`, `~/.docker`
or `~/.password-store`, or anything in them; and Tau's home, a directory in it,
or a directory that holds it. Any other directory with secrets in it is yours to
keep out.

## What the sandbox does not protect against

- **Secrets in the project**, as above: the project directory is the sandbox's
  to read and change.
- **Filling your disk.** The project directory and the socket directory are on
  your disk, and what the sandbox writes there is not capped.
- **Code you run later.** Anything the sandbox writes in the project, a hook, a
  script, a build file, runs with all your rights when you, or a tool, run it
  outside the sandbox. If the project holds a checkout or an install of Tau
  itself that you run, the sandbox can change the program you start next.
- **Sockets in the project.** The sandbox can make a listening Unix socket in
  the project (it is how Tau reaches it), and a program on your machine that
  connects to it talks to the sandbox. The sandbox cannot connect to a socket
  your machine makes.
- **gVisor's own bugs.** gVisor stands between the sandbox and your kernel; a
  flaw in gVisor, or in Podman, may let a program out.
- **Containers left by a Tau that was killed.** A Tau process killed outright
  (`kill -9`, or a crash) cannot remove its container; it keeps running until a
  later sandbox session's sweep removes it.

- **Tools that run outside the sandbox.** Tau's own tools (`read`, `write`,
  `edit`, `bash`) run in the sandbox, and so do the tools your extensions
  publish from `setup_executor`, in a child session too. A tool an extension
  registers in `setup_loop`, or any other that would run in Tau's own process,
  runs on your machine, with its network; a sandboxed session does not offer one
  unless you set `sandbox.hostTools` (see below). The model's provider is
  reached from your machine too: what the model reads, it can repeat to the
  provider, and nowhere else.
- **Your extensions' code.** An extension's `setup_executor` runs in the
  sandbox, so its source is sent there, where what the model runs can read it: a
  single-file extension's file, or a package's Python files (its other files are
  not sent). Keep secrets out of extension source.
- **What the sandbox sends back.** Tau reads the messages the executor sends
  over its socket, which code in the sandbox can write. A flaw in how Tau
  decodes them, CBOR frames, would be a flaw in Tau's own process, outside the
  sandbox.

## Running untrusted code, such as pull requests

The sandbox is meant to let a model build and test code you do not trust, such
as a pull request from a stranger, without that code reaching your machine or
your network. To keep it that way:

- **Use a fresh clone that is only for this**, made for the pull request and
  deleted after. The pull request can change anything in it, `.git` included:
  its config can name programs for git to run (`core.fsmonitor`,
  `core.hooksPath`, `core.sshCommand`, a credential helper), and it can add
  hooks, an `.envrc`, or editor task files. Do not run git, `direnv`, an editor,
  or any other tool on your machine in that directory, and do not open it in an
  IDE. Tau itself runs nothing there: in a sandboxed session it reads the branch
  and the project's files through the sandbox, and starts nothing on your
  machine but Podman.
- **Keep secrets out of it**: no `.env`, no credentials, and no remote URL with
  a token in it. Clone over HTTPS from a public URL, and set no `user.email` you
  would not publish.
- **Keep the network off, or use an exit.** The sandbox has none unless you turn
  [egress](#installing-packages-egress) on. If the pull request must install
  packages, use `exit` mode with `"untrusted": true`, never `local` mode, which
  shows the code your home's address.
- **Leave `sandbox.hostTools` off** (`"untrusted": true` refuses it), and do not
  trust the project (`--no-approve`, or answer no when asked): its `AGENTS.md`,
  skills and prompts would otherwise be read as your instructions. Even trusted,
  the project's extensions do not load in a sandboxed session.
- **Read the result before you use it.** Copy out what you want, a diff or a
  test report, and review it before it goes anywhere else.

What stays exposed is in the list above: your disk, through the project and
`/run/tau`; gVisor's own bugs; what the model tells its provider; and the facts
about your hardware.

## Installing packages: egress

With no network, `pip install`, `npm install` and `cargo build` cannot fetch
anything. The `sandbox.egress` setting, in `~/.tau/settings.json` only (never a
project's), gives the sandbox's programs a way out: an HTTPS proxy outside the
sandbox that decides where they may go. The sandbox still has no network
interface of its own. Inside, `HTTPS_PROXY` points at `127.0.0.1:4750`, where
Tau's executor passes each connection out over a socket to the proxy, a
`tau-egress` process Tau starts for each container, with an empty environment.

```json
{
  "sandbox": {
    "egress": { "mode": "local", "allow": ["registries"] }
  }
}
```

The proxy allows only `CONNECT` to port 443 of a name in `allow`, never an IP
address. It resolves the name itself and refuses every address that is not
public: loopback, your LAN, the other special-purpose ranges, and any network
your machine reaches other than through its default route, such as a VPN, a
Tailscale or WireGuard network, or another routing table's. A refused name gets
its own answer; a name that resolves somewhere refused, does not resolve, or
cannot be reached gets one and the same `502`, after the same delay, so the code
cannot use the proxy to map your network.

`allow` is required: there is no default. `"registries"` is PyPI, npm, Yarn,
crates.io, the Go module proxy, Maven Central, RubyGems, NuGet, and GitHub and
GitLab over HTTPS; add other names, `"*.example.org"` for the names under one,
or `"*"` for every public name.

Two modes:

- **`local`**: the proxy connects from your machine. Use it for code you trust,
  such as your own. Every site the code reaches sees your machine's public
  address, and your resolver answers its lookups, so `local` is refused when
  `"untrusted": true`.
- **`exit`**: the proxy on your machine resolves and connects to nothing but an
  exit you run elsewhere, a small cloud host, by its IP address, over mutual
  TLS. The exit applies the same checks on its own network. The code, and the
  sites it reaches, see the exit's address, not yours. If the exit cannot be
  reached, the sandbox gets the same `502`, and nothing goes out another way.
  `"untrusted": true` also refuses `sandbox.hostTools`, whose tools run in Tau's
  own process and reach the network from your machine.

Your machine's routes do not show every address of your own that is not on the
internet proper: your router's public address, which it may forward back in
(hairpin NAT), and the rest of an IPv6 prefix your ISP delegated to you. The
proxy refuses the /64 of each public IPv6 address your machine has. For the
rest, list them in `deny`, addresses or CIDRs refused after DNS:

```json
{ "mode": "local", "allow": ["registries"], "deny": ["203.0.113.7", "2001:db8:1200::/48"] }
```

If the proxy cannot read your machine's routing tables, it does not start.

### Setting an exit up

On your machine, make the certificate authority that vouches for your sandboxes:

```bash
tau-egress init-ca ~/.tau/sandbox/egress
```

On the exit host, with Tau installed (the exit needs only the `tau_egress`
package and Python), make the exit's key, and copy `ca.pem` from your machine
beside it:

```bash
tau-egress init-exit /srv/tau-exit        # prints the exit's pin
scp you@home:.tau/sandbox/egress/ca.pem /srv/tau-exit/
```

Then write its configuration and run it, under a service manager of your choice,
as a user of its own that can read `/srv/tau-exit` and nothing else of note:

```json
{ "listen": "0.0.0.0:4443", "directory": "/srv/tau-exit", "allow": ["registries"] }
```

Only a relay with a certificate from your authority gets past the handshake, but
anyone who can reach the port can make the exit start one. Firewall the port so
that only your machine's public address reaches it, and listen on one address
rather than `0.0.0.0` if the host has several. The exit holds at most
`maxConnections` connections (256 by default for an exit), of which 64 may be in
their handshake, and ends a handshake not done in 10 seconds.

```bash
tau-egress exit --config /srv/tau-exit/exit.json
```

It writes one JSON line for each connection to its standard output. Then, on
your machine:

```json
{
  "sandbox": {
    "egress": {
      "mode": "exit",
      "allow": ["registries"],
      "exit": "203.0.113.7:4443",
      "pin": "sha256:<what init-exit printed>",
      "untrusted": true
    }
  }
}
```

Each sandbox gets a certificate of its own, named for its container, valid for
`certHours` (12 by default) and renewed at about half that. The key never leaves
the proxy's process, and nothing of it is in the sandbox. When the session ends,
its certificate is not renewed. Keep `ca.key` safe: anyone with it can use your
exit.

### What egress does not protect against

- **Sending data out.** Code that can reach an allowed site can send it what it
  read: a package registry or GitHub accepts uploads. With `"*"`, anywhere can.
  The byte cap and the log limit and record it; they do not stop it.
- **Sites behind a shared CDN.** An allowed name and a site you did not allow
  may share a CDN's addresses. The proxy checks the name the code asks for, not
  what the TLS inside the tunnel names, so code can reach other sites on the
  same CDN.
- **Your address, in `local` mode**, as above, and timing: how long requests
  take says something about where the proxy is.
- **Services on public addresses** that trust your address, such as a work
  service that admits your home's IP, in `local` mode.
- **Anything but HTTPS**: plain HTTP, SSH and other protocols do not go through.
  For git over SSH, rewrite to HTTPS in the project's or the image's git config:
  `git config url."https://github.com/".insteadOf git@github.com:`.
- **Private registries**: the proxy adds no credentials, so a registry that
  needs them does not work.
- **The model's provider**, which Tau reaches from your machine as usual.
- **Your own public addresses that your routes do not show**, in `local` mode:
  your router's public address, which it may forward back to services on your
  LAN, and the rest of your ISP's IPv6 prefix beyond your machine's own /64s.
  List them in `deny`.
- **Tools that run in Tau's own process**: extension tools offered with
  `sandbox.hostTools` reach the network from your machine, which is why
  `"untrusted": true` refuses them.

### Limits and the log

Each sandbox may move `maxMb` (4096) MiB through the proxy in any
`windowMinutes` (60); after that, new connections get `429`, which the program's
output shows, and the session logs a warning. A connection idle for
`idleSeconds` (300) is closed, and at most `maxConnections` (32) are open at
once; more wait. An exit has one window of its own for every sandbox that uses
it, set in its configuration: one sandbox can fill it for the others. Each
connection is logged, with its container, in `~/.tau/sandbox/egress.log`: the
entry of `allow` it matched, or, under `"*"`, a keyed hash of the name, never
what the code typed.

The log is readable by you alone. Refused requests are counted and logged
together every 10 seconds, and each sandbox's proxy logs at most about 20 lines
a second, noting how many it left out; at 8 MiB the log is moved to
`egress.log.1`. If a sandbox's proxy stops while the session runs, the session
logs a warning: the sandbox's programs cannot reach the network until a new
sandbox starts.

## Limits

Every sandbox is capped, and the caps can be changed but not removed. Set them
in `~/.tau/settings.json`:

```json
{
  "workspacePlacement": "sandbox",
  "sandbox": {
    "memoryMb": 4096,
    "cpus": 4,
    "pids": 1024,
    "tmpMb": 2048,
    "hostTools": false
  }
}
```

[Configuration](/reference/configuration/#the-sandbox) lists every key.
`workspacePlacement` makes the sandbox the default for every session: those the
`tau` command starts and any other a program builds that names no placement of
its own. Without it, use `--workspace sandbox` each time.

A session that ran in the sandbox is resumed only in the sandbox: resuming it
otherwise, whether by its id or by its file's path, stops with an error that
says so. Start a new session to work on the project outside it.

The memory and process limits apply to the whole sandbox, not to one command. A
sandbox that goes past its memory limit is killed, and one that reaches its
process limit ends too (with status 2): either ends every command running in it,
and the executor. The call running then fails, saying the sandbox is no longer
answering; the warning that Tau then shows says how it ended, and the next call
starts a new container over the same project. A container that keeps dying is
not started again: after two restarts within ten minutes, every call says so.

## When it cannot start

If the sandbox cannot be used, the session does not start, and Tau says why.
Nothing runs outside the sandbox in its place. Before the first container of a
run, Tau checks:

- that it is not running as root, and that Podman is rootless;
- that the runtime, always `/usr/local/libexec/fram/runsc-fram`, is a regular
  file that root owns, in directories only root can change;
- that the image is in your image store, runs on gVisor's kernel, can make a
  socket Tau can reach, and has Tau's Python version.

An image without IPython 8 or later is still used, with a warning: the `ipython`
tool cannot run in it.

Each container is labelled with the Tau home it was started from and named for
the Tau process that started it. When a session starts, Tau removes the
containers, and their socket directories under `~/.tau/sandbox/run`, that a Tau
process which has since ended left behind. Another running session's container
is left alone.

## What else differs

- Extension tools registered in `setup_loop` run in Tau's own process, outside
  the sandbox, and a sandboxed session leaves them out, with a warning that
  names them. Set `"hostTools": true` under `sandbox` to offer them; with
  `sandbox.egress.untrusted` set, Tau refuses to start instead, since those
  tools reach the network from your machine.
- Project extensions do not load, even with `--project-extensions` and the
  project trusted; the session says so with a warning. They are found with the
  project's other extensions, which would run in Tau's own process.
- Your own extensions' `setup_executor` runs in the sandbox, as it does in a
  `tau-exec` process of its own. It can import the standard library, what the
  image has, and the executor's own packages, not the rest of Tau's environment,
  and finds beside it only its package's Python files and the files it names in
  `EXECUTOR_FILES` (see the extensions guide).
- Background jobs end with the container, at the end of the session.
- Each session starts a container of its own. A child session works in its
  parent's container, and its extensions' `setup_executor` tools run there.

## Undo it

As root, remove `/usr/local/libexec/fram`, and, if nothing else uses them, the
`runsc` package, `/etc/apt/sources.list.d/gvisor.list` and
`/usr/share/keyrings/gvisor-archive-keyring.gpg`. As yourself, remove the image
with `podman rmi localhost/fram-workload:3.13`.
