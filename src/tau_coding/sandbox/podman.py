"""Rootless Podman under gVisor: the checks, the container's flags, and cleanup.

Everything here runs the ``podman`` command through a `Runner`, so tests can
stand in for it. Nothing here decides what the sandbox is for; `executor`
starts the executor in it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import re
import secrets
import stat
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tau_coding.branding import BRANDING
from tau_coding.sandbox.egress_settings import EgressSettings
from tau_exec.launcher import LaunchError

_log = logging.getLogger(__name__)

RUNTIME = "/usr/local/libexec/fram/runsc-fram"
"""gVisor's ``runsc`` wrapped for rootless Podman, as root installs it."""

IMAGE_REPOSITORY = "localhost/fram-workload"
"""The workload image, tagged with the Python it has."""

WORKSPACE = "/workspace"
"""Where the project directory is mounted in the container."""
CODE = "/opt/tau"
"""Where the executor's packages are mounted, read-only, and `PYTHONPATH`."""
SOCKETS = "/run/tau"
"""Where the socket directory of one container is mounted."""
SOCKET = f"{SOCKETS}/exec"
"""Where the executor listens, in the container."""
EGRESS_SOCKET = f"{SOCKETS}/egress"
"""Where the executor's egress forwarder binds the socket Tau's proxy dials,
when ``sandbox.egress`` is on."""
EGRESS_PORT = 4750
"""The loopback port in the container the forwarder listens on: the proxy
programs there are pointed at."""
STATE = "/tmp/tau-exec"
"""The executor's own files: on the container's scratch, gone with it."""

HOSTNAME = "sandbox"
"""The container's host name: the same for every one, so as to name no machine."""
USER = "user"
"""The name the sandbox's user goes by, in place of the user's own."""
LABEL = "tau.sandbox"
"""The label every container started from one Tau home carries, valued with
a hash of that home, so that a sweep never touches another home's."""

ENVIRONMENT: Mapping[str, str] = {
    "HOME": "/tmp",
    "PYTHONPATH": CODE,
    "PYTHONDONTWRITEBYTECODE": "1",
    "LANG": "C.UTF-8",
    "TZ": "UTC",
}
"""The executor's whole environment, besides what the image sets.

None of the host's is passed: not its credentials, its tokens, nor its proxy
settings, which Podman would otherwise pass on its own (``--http-proxy``).
Nor its time zone: ``TZ`` is UTC whatever the host's is.
"""


def egress_environment(port: int = EGRESS_PORT) -> dict[str, str]:
    """What points the sandbox's programs at its egress proxy.

    HTTPS alone: the proxy carries ``CONNECT`` to port 443 and nothing else,
    so no plain-HTTP proxy is set, and a program that ignores these has no
    network at all. Node reads the variables only when told to
    (``NODE_USE_ENV_PROXY``), and Java only from its own properties.
    """
    proxy = f"http://127.0.0.1:{port}"
    local = "localhost,127.0.0.1,::1"
    return {
        "HTTPS_PROXY": proxy,
        "https_proxy": proxy,
        "NO_PROXY": local,
        "no_proxy": local,
        "npm_config_https_proxy": proxy,
        "YARN_HTTPS_PROXY": proxy,
        "CARGO_HTTP_PROXY": proxy,
        "NODE_USE_ENV_PROXY": "1",
        "JAVA_TOOL_OPTIONS": f"-Dhttps.proxyHost=127.0.0.1 -Dhttps.proxyPort={port}",
    }


PODMAN_SECONDS = 30.0
CHECK_SECONDS = 300.0
"""An image check: the first container from an image under ``--userns
keep-id`` may copy its layers, mapping their owners."""
REMOVE_SECONDS = 60.0
"""How long `remove` tries before it gives up on a container."""
TIMED_OUT = -1
"""`Ran.code` for a command killed for taking too long."""

_NAME = re.compile(r"tau-sandbox-(\d+)-(\d+)-[0-9a-f]+")


class SandboxError(LaunchError):
    """The sandbox cannot be used: the session does not start without it."""


@dataclass(frozen=True, slots=True)
class Ran:
    """What one ``podman`` command did."""

    code: int
    out: str
    err: str

    @property
    def said(self) -> str:
        return (self.err.strip() or self.out.strip())[-500:]


Runner = Callable[[Sequence[str], float], Awaitable[Ran]]
"""Runs a command, killing it after the seconds given."""


async def run_podman(argv: Sequence[str], seconds: float) -> Ran:
    """Run `argv`, collect what it printed, and kill it after `seconds` or when cancelled.

    It runs in ``/``: Tau's own directory may be the project, whose files are
    the sandbox's to write, and nothing run on the host is to start in it.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd="/",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        return Ran(127, "", f"{argv[0]}: {error}")
    try:
        out, err = await asyncio.wait_for(process.communicate(), seconds)
    except TimeoutError:
        return Ran(TIMED_OUT, "", f"{' '.join(argv[:2])} took more than {seconds:g}s")
    finally:
        if process.returncode is None:
            process.kill()
            await asyncio.shield(process.wait())
    assert process.returncode is not None
    return Ran(process.returncode, out.decode(errors="replace"), err.decode(errors="replace"))


def default_image() -> str:
    """The workload image for this Python: the executor's compiled packages need its version."""
    return f"{IMAGE_REPOSITORY}:{sys.version_info[0]}.{sys.version_info[1]}"


@dataclass(frozen=True, slots=True)
class SandboxSettings:
    """What the sandbox runs, and the limits it runs within.

    Every limit is required: a sandbox never runs without a cap on its memory,
    its CPU, its processes and its ``/tmp``.
    """

    image: str = ""
    """A local image (``--pull never``); `default_image` when empty."""
    runtime: str = RUNTIME
    memory_mb: int = 2048
    cpus: float = 2.0
    pids: int = 512
    tmp_mb: int = 1024
    podman: str = "podman"
    python: str = "python3"
    """The image's Python command."""
    host_tools: bool = False
    """Whether a sandboxed session offers the extension tools that run in
    Tau's own process, outside the sandbox."""
    egress: EgressSettings = field(default_factory=EgressSettings)
    """Whether the sandbox's HTTPS goes out, through a proxy, and where to."""

    def __post_init__(self) -> None:
        if not self.image:
            object.__setattr__(self, "image", default_image())
        if self.image.startswith("-") or any(c.isspace() for c in self.image):
            raise ValueError(f"the sandbox's image {self.image!r} is not an image name")
        if not isinstance(self.egress, EgressSettings):
            raise ValueError("the sandbox's egress must be EgressSettings")
        if not isinstance(self.host_tools, bool):
            raise ValueError("the sandbox's host_tools must be true or false")
        if self.host_tools and self.egress.untrusted:
            raise ValueError(
                "the sandbox's host_tools cannot be true while sandbox.egress.untrusted is:"
                " tools that run outside the sandbox reach the network from this machine"
            )
        for name in ("memory_mb", "pids", "tmp_mb"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"the sandbox's {name} must be a positive whole number")
        cpus = self.cpus
        if isinstance(cpus, bool) or not isinstance(cpus, int | float):
            raise ValueError("the sandbox's cpus must be a positive number")
        if not (math.isfinite(cpus) and cpus > 0):
            raise ValueError("the sandbox's cpus must be a positive number")


@dataclass(frozen=True, slots=True)
class Owner:
    """The Tau process a container belongs to: its PID and when it started."""

    pid: int
    started: int

    @classmethod
    def this_process(cls) -> Owner:
        pid = os.getpid()
        started = _start_time(pid)
        return cls(pid, 0 if started is None else started)

    @property
    def alive(self) -> bool:
        """Whether that process is still running: the same PID, started at the same time."""
        return _start_time(self.pid) == self.started

    def container_name(self) -> str:
        return f"tau-sandbox-{self.pid}-{self.started}-{secrets.token_hex(4)}"

    @classmethod
    def of(cls, name: str) -> Owner | None:
        """The owner a container or socket directory's `name` records, if it is one of ours."""
        match = _NAME.fullmatch(name)
        return None if match is None else cls(int(match[1]), int(match[2]))


def _start_time(pid: int) -> int | None:
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name, in parentheses, may hold spaces and parentheses itself.
    fields = data[data.rindex(")") + 2 :].split()
    return int(fields[19]) if len(fields) > 19 else None


def deployment(home: Path) -> str:
    """The label value of a Tau home's containers."""
    return hashlib.sha256(str(home.resolve()).encode()).hexdigest()[:16]


def locked_down(settings: SandboxSettings, uid: int, gid: int) -> list[str]:
    """The flags every container runs with, the image check's as well."""
    return [
        "--runtime", settings.runtime,
        "--network", "none",
        "--read-only",
        # Podman would add writable tmpfs at /run and /var/tmp, past /tmp's cap.
        "--read-only-tmpfs=false",
        # Nothing that names the machine: Podman would otherwise copy the
        # host's /etc/hosts, with its name in it. The user's name is kept out
        # of /etc/passwd and /etc/group by mounting Tau's own (`create_argv`),
        # or for the image check, which has no use for one, by `--passwd`.
        "--hostname", HOSTNAME,
        "--no-hosts",
        "--userns", "keep-id",
        "--user", f"{uid}:{gid}",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--http-proxy=false",
        "--memory", f"{settings.memory_mb}m",
        "--memory-swap", f"{settings.memory_mb}m",
        "--cpus", f"{settings.cpus:g}",
        "--pids-limit", str(settings.pids),
        "--tmpfs", f"/tmp:size={settings.tmp_mb}m",
        "--log-driver", "k8s-file",
        "--log-opt", "max-size=1m",
        "--entrypoint", "",
        "--pull", "never",
    ]  # fmt: skip


def create_argv(
    settings: SandboxSettings,
    *,
    name: str,
    label: str,
    project: Path,
    sockets: Path,
    code: Mapping[str, Path],
    accounts: Path,
    uid: int,
    gid: int,
) -> list[str]:
    """The ``podman create`` arguments of the executor's container.

    `project` is mounted read-write at `WORKSPACE`, `sockets` at `SOCKETS`,
    and each of `code` (a name under `CODE`, and the host path it is) read-only,
    as are the ``passwd`` and ``group`` files `write_accounts` made in
    `accounts`.
    """
    mounts = [(project, WORKSPACE, ""), (sockets, SOCKETS, "")]
    mounts += [(path, f"{CODE}/{top}", ",readonly") for top, path in sorted(code.items())]
    mounts += [(accounts / name, f"/etc/{name}", ",readonly") for name in ("passwd", "group")]
    argv = [
        "create", "--name", name, "--label", f"{LABEL}={label}",
        *locked_down(settings, uid, gid),
        # A small init as PID 1, which reaps what is orphaned in the container
        # (a restarted kernel's commands): the executor would leave zombies.
        "--init",
        "--workdir", WORKSPACE,
    ]  # fmt: skip
    for source, target, options in mounts:
        argv += ["--mount", f"type=bind,source={_mountable(source)},target={target}{options}"]
    environment = dict(ENVIRONMENT)
    daemon = ["--socket", SOCKET]
    if settings.egress.on:
        # The network stays off (`locked_down`): the executor forwards the
        # proxy's port over a socket in the mounted directory, which Tau's
        # proxy, on the host, dials.
        environment.update(egress_environment())
        daemon += ["--egress-socket", EGRESS_SOCKET, "--egress-port", str(EGRESS_PORT)]
    for key, value in environment.items():
        argv += ["--env", f"{key}={value}"]
    argv += [settings.image, settings.python, "-P", "-m", "tau_exec.daemon", *daemon]
    return argv


def start_argv(settings: SandboxSettings, name: str) -> list[str]:
    """The ``podman start`` arguments of the container `create_argv` made.

    gVisor gets a network of its own with nothing in it but loopback
    (``--network=none`` to runsc), whatever the egress: the sandbox's programs
    talk to one another over it (an app and its database, a test server), and
    with egress on the executor's forwarder listens there. Without the flag,
    runsc copies the interfaces of Podman's empty network namespace, whose
    loopback is down, and the sandbox has none. Podman passes a runtime flag to
    the runtime only for the one podman command, so it is given here, where
    the runtime starts.
    """
    del settings
    return ["--runtime-flag", "network=none", "start", name]


def write_accounts(directory: Path, uid: int, gid: int) -> None:
    """Write the container's ``passwd`` and ``group`` into `directory`.

    The sandbox's user is `USER`, with the user's own IDs, so that its files
    in the project are the user's, and programs that look a user up (git, to
    sign a commit) find one. `directory` must exist and be private.
    """
    (directory / "passwd").write_text(
        "root:x:0:0:root:/root:/bin/sh\n"
        "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n"
        f"{USER}:x:{uid}:{gid}:{USER}:/tmp:/bin/sh\n"
    )
    (directory / "group").write_text(f"root:x:0:\nnogroup:x:65534:\n{USER}:x:{gid}:\n")


def _mountable(path: Path) -> str:
    # `--mount` reads its value as comma-separated fields.
    text = str(path)
    if not path.is_absolute() or "," in text or "\n" in text:
        raise SandboxError(f"{text} cannot be mounted: it must be absolute, with no commas")
    return text


def check_installed(path: str, lstat: Callable[[Path], os.stat_result] = os.lstat) -> None:
    """Refuse a runtime that Tau's own account could change.

    It must be an absolute path to a regular, executable file, not a link,
    and it and every directory above it must be root's and writable by root
    alone. `lstat` is for tests.
    """
    if not os.path.isabs(path):
        raise SandboxError(f"the runtime {path!r} must be an absolute path")
    if os.path.realpath(path) != os.path.normpath(path):
        raise SandboxError(f"the runtime {path} must name the file itself, not a link")
    try:
        info = lstat(Path(path))
    except OSError as error:
        raise SandboxError(
            f"the runtime {path} is not there ({error.strerror}); root installs it"
        ) from error
    if not stat.S_ISREG(info.st_mode) or not info.st_mode & 0o111:
        raise SandboxError(f"the runtime {path} is not a program")
    current = Path(path)
    while True:
        info = lstat(current)
        if info.st_uid != 0 or info.st_mode & 0o022:
            raise SandboxError(
                f"the runtime {path} must be root's and writable by root alone, "
                f"and so must {current}"
            )
        if current == current.parent:
            return
        current = current.parent


async def check_runtime(settings: SandboxSettings, run: Runner, *, uid: int) -> None:
    """Refuse to run as root, a runtime root did not install, and a Podman that is not rootless."""
    if uid == 0:
        raise SandboxError(
            f"the sandbox does not run as root: run {BRANDING.command_name} as your own user"
        )
    check_installed(settings.runtime)
    ran = await run([settings.podman, "info", "--format", "{{.Host.Security.Rootless}}"], 30.0)
    if ran.code != 0:
        raise SandboxError(f"podman cannot be run: {ran.said}")
    if ran.out.strip() != "true":
        raise SandboxError("podman is not rootless: the sandbox runs as your own user")


_CHECK = """\
import platform, socket, sys
socket.socket(socket.AF_UNIX).bind('/run/tau/check')
try:
    import IPython
    ipy = 'ipython' if IPython.version_info >= (8,) else '-'
except Exception:
    ipy = '-'
print('%d.%d' % sys.version_info[:2], ipy, platform.release())
"""
"""The image check: its Python's version, whether it has the IPython the
`ipython` tool's kernel needs, the kernel it runs on, and a socket made where
the host can see it."""


async def check_image(
    settings: SandboxSettings,
    run: Runner,
    *,
    sockets: Path,
    name: str,
    label: str,
    uid: int,
    gid: int,
) -> None:
    """Prove that the image runs under gVisor, can make a socket the host
    reaches, and has this Python's version; warn when it has no IPython for
    the `ipython` tool.

    `sockets` is a fresh, private directory, mounted where the check binds
    its socket; the caller deletes it. The image must be here already: it is
    never pulled.
    """
    ran = await run([settings.podman, "image", "exists", settings.image], PODMAN_SECONDS)
    if ran.code != 0:
        raise SandboxError(
            f"the image {settings.image} is not in your image store; build it first"
            " (see the sandbox guide)"
        )
    argv = [
        settings.podman, "run", "--rm", "--name", name, "--label", f"{LABEL}={label}",
        *locked_down(settings, uid, gid),
        "--mount", f"type=bind,source={_mountable(sockets)},target={SOCKETS}",
        "--passwd=false",
        settings.image, settings.python, "-c", _CHECK,
    ]  # fmt: skip
    try:
        ran = await run(argv, CHECK_SECONDS)
    except BaseException:
        # Cancelled, or Podman could not be waited on: `--rm` may not have run.
        with contextlib.suppress(Exception):
            await asyncio.shield(remove(settings, run, name, seconds=PODMAN_SECONDS))
        raise
    if ran.code != 0:
        await remove(settings, run, name)
        raise SandboxError(f"the image {settings.image} did not run its check: {ran.said}")
    made = sockets / "check"
    host_socket = os.path.lexists(made) and stat.S_ISSOCK(made.lstat().st_mode)
    version, has_ipython, kernel = (ran.out.strip().split(" ", 2) + ["", ""])[:3]
    if "gvisor" not in kernel:
        raise SandboxError(
            f"{settings.runtime} ran {settings.image} on the kernel {kernel or '?'}, not gVisor's"
        )
    if not host_socket:
        raise SandboxError(
            f"{settings.runtime} does not pass --host-uds=create: a socket made in the"
            " container is not one on the host"
        )
    wanted = f"{sys.version_info[0]}.{sys.version_info[1]}"
    if version != wanted:
        raise SandboxError(
            f"the image {settings.image} has Python {version}, but this runs on {wanted}:"
            " the executor's packages are this Python's"
        )
    if has_ipython != "ipython":
        # A warning only: the sandbox does not know which tools the session
        # uses. It has no network, so nothing can be installed from inside it.
        _log.warning(
            "the image %s has no IPython 8 or later: the ipython tool cannot run in it"
            " (deploy/workload builds one that has it)",
            settings.image,
        )


async def remove(
    settings: SandboxSettings, run: Runner, name: str, *, seconds: float | None = None
) -> None:
    """Remove the container `name`, trying again until it is gone or `seconds`
    (`REMOVE_SECONDS` by default) pass."""
    loop = asyncio.get_running_loop()
    give_up = loop.time() + (REMOVE_SECONDS if seconds is None else seconds)
    wait = 0.25
    while True:
        ran = await run([settings.podman, "rm", "--force", "--time", "2", name], PODMAN_SECONDS)
        if ran.code == 0 or _missing(ran):
            return
        if loop.time() >= give_up:
            raise SandboxError(f"the container {name} cannot be removed: {ran.said}")
        _log.warning("removing %s: %s; trying again", name, ran.said)
        await asyncio.sleep(wait)
        wait = min(wait * 2, 5.0)


def _missing(ran: Ran) -> bool:
    """Whether podman said the container is not there, not that podman could not run."""
    said = ran.err.lower()
    return ran.code != 127 and ("no such container" in said or "no such object" in said)


async def sweep(settings: SandboxSettings, run: Runner, *, label: str, run_dir: Path) -> None:
    """Remove what Tau processes that have ended left behind.

    A container labelled for this Tau home whose owner is no longer running
    is removed, and so is its socket directory. What a live Tau process owns,
    another session's, is left alone.
    """
    ran = await run(
        [settings.podman, "ps", "--all", "--filter", f"label={LABEL}={label}",
         "--format", "{{.Names}}"],
        PODMAN_SECONDS,
    )  # fmt: skip
    if ran.code != 0:
        _log.warning("podman cannot list the sandbox's containers: %s", ran.said)
        return
    for name in ran.out.split():
        owner = Owner.of(name)
        if owner is not None and not owner.alive:
            _log.info("removing %s, left by a process that has ended", name)
            with contextlib.suppress(SandboxError):
                await remove(settings, run, name, seconds=PODMAN_SECONDS)
    with contextlib.suppress(FileNotFoundError):
        for entry in run_dir.iterdir():
            owner = Owner.of(entry.name)
            if owner is not None and not owner.alive:
                await asyncio.to_thread(delete_tree, entry)


def private_dir(path: Path) -> None:
    """Make `path`, a directory of this user's alone and not a link, if it is not there."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise SandboxError(f"{path} is not a directory of this user's")
    if info.st_mode & 0o077:
        path.chmod(0o700)


DELETE_SECONDS = 300.0
"""How long `delete_tree` may take by default: a stop or a sweep waits for it,
and a container still running could go on making files."""


def delete_tree(path: Path, seconds: float = DELETE_SECONDS) -> None:
    """Delete what a container left in `path`, opening up what it made unwritable.

    The container may still be changing what is there, so nothing is
    followed: each directory is opened without following a link, and what is
    in it is deleted through that. The directories in it are first moved up
    into `path` itself, so a tree of any depth takes two open files and no
    recursion. What is left after an error or `seconds` is logged, for a later
    sweep.
    """
    try:
        if not path.is_dir() or path.is_symlink():
            path.unlink(missing_ok=True)
            return
        _empty(path, time.monotonic() + seconds)
        path.rmdir()
    except OSError as error:
        _log.warning("%s could not all be deleted (%s); a later sweep tries again", path, error)


def _empty(path: Path, deadline: float) -> None:
    """Delete everything in the directory `path`."""
    prefix = f"delete-{secrets.token_hex(8)}-"
    moved = 0
    top = _open_directory(None, str(path))
    try:
        waiting = _delete_files(top, deadline)
        while waiting:
            name = waiting.pop()
            directory = _open_directory(top, name)
            try:
                for below in _delete_files(directory, deadline):
                    moved += 1
                    above = f"{prefix}{moved}"
                    # A directory is moved only if it may be written, for its "..".
                    os.close(_open_directory(directory, below))
                    os.rename(below, above, src_dir_fd=directory, dst_dir_fd=top)
                    waiting.append(above)
            finally:
                os.close(directory)
            os.rmdir(name, dir_fd=top)
    finally:
        os.close(top)


def _delete_files(directory: int, deadline: float) -> list[str]:
    """Delete all but the directories in the open `directory`, and return those."""
    with os.scandir(directory) as found:
        entries = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in found]
    for name, is_directory in entries:
        if time.monotonic() > deadline:
            raise TimeoutError("it took too long")
        if not is_directory:
            os.unlink(name, dir_fd=directory)
    return [name for name, is_directory in entries if is_directory]


def _open_directory(parent: int | None, name: str) -> int:
    """Open the directory `name` (in `parent`, an open directory), made writable, not a link."""
    flags = os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC
    handle = os.open(name, flags | os.O_PATH, dir_fd=parent)
    try:
        # An O_PATH descriptor cannot be given to fchmod; its /proc link can be
        # changed, and it is the directory opened, whatever `name` is now.
        os.chmod(f"/proc/self/fd/{handle}", 0o700)
    finally:
        os.close(handle)
    return os.open(name, flags | os.O_RDONLY, dir_fd=parent)


__all__ = [
    "CODE",
    "ENVIRONMENT",
    "LABEL",
    "RUNTIME",
    "SOCKET",
    "STATE",
    "WORKSPACE",
    "Owner",
    "Ran",
    "Runner",
    "SandboxError",
    "SandboxSettings",
    "check_image",
    "check_installed",
    "check_runtime",
    "create_argv",
    "default_image",
    "delete_tree",
    "deployment",
    "locked_down",
    "private_dir",
    "remove",
    "run_podman",
    "start_argv",
    "sweep",
]
