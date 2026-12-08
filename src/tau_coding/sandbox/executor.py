"""The session's executor in a container under gVisor, reached over a Unix socket.

`start_sandbox` checks the host once, then attaches to a ``tau_exec.daemon``
in a fresh container (`tau_exec.launcher.attach`). A container that dies is
replaced by a new one over the same project directory, as a dead daemon is.
Its `SandboxPeer` removes the container when the workspace lets it go.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import importlib.metadata
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import tau_exec
import tau_wire
from tau_coding.branding import BRANDING
from tau_coding.sandbox import egress as sandbox_egress
from tau_coding.sandbox.egress import EgressProcess
from tau_coding.sandbox.podman import (
    STATE,
    WORKSPACE,
    Owner,
    Runner,
    SandboxError,
    SandboxSettings,
    check_image,
    check_runtime,
    create_argv,
    delete_tree,
    deployment,
    private_dir,
    remove,
    run_podman,
    start_argv,
    sweep,
    write_accounts,
)
from tau_egress.pool import NotASocketError
from tau_egress.pool import connect_socket as guest_socket
from tau_exec.daemon import WorkspaceOptions
from tau_exec.launcher import LocalProcessWorkspace, attach
from tau_exec.remote import Vouched
from tau_exec.workspace import WsPath
from tau_wire import Link, StreamLink

MAX_READ_BYTES = 64 * 1024 * 1024
"""The most one whole-file read from the sandbox takes into Tau's memory."""
START_SECONDS = 60.0
"""How long a container may take to start and answer."""
CONNECT_SECONDS = 30.0
"""How long the executor may take to listen once its container has started."""

_TOKEN_KEY_PURPOSE = b"tau sandbox executor token\0"
_RUNTIME_DEPENDENCIES = ("cbor2", "pillow")
"""The distributions ``tau_exec`` and ``tau_wire`` import, besides the standard library."""

_checked: set[tuple[str, str]] = set()
"""The (image, runtime) pairs this process has checked."""


class NotASocket(SandboxError):
    """The executor's socket path holds something else."""


def workspace_id(project: Path) -> str:
    """The name the host knows a project's sandbox by, for its trust decisions."""
    return "sandbox-" + hashlib.sha256(str(project).encode()).hexdigest()[:24]


def workspace_token_key(home_key: bytes, workspace: str) -> bytes:
    """The key a sandbox signs persisted jobs' tokens with, its own.

    Derived from the Tau home's key, so a workload that reads it can forge
    tokens only for its own workspace, never for another's or for the
    daemons of sessions outside a sandbox, which hold the home's key itself.
    """
    return hmac.new(home_key, _TOKEN_KEY_PURPOSE + workspace.encode(), hashlib.sha256).digest()


def code_mounts() -> dict[str, Path]:
    """What the executor runs: this Tau's own ``tau_exec`` and ``tau_wire``, and
    their dependencies, each a name under ``/opt/tau`` and the path it is here.

    Mounted read-only, so the container runs this build, which the
    connection's handshake checks (`tau_exec.remote.wire_version`).
    """
    mounts = {
        package.__name__: Path(package.__file__ or "").parent for package in (tau_exec, tau_wire)
    }
    for name in _RUNTIME_DEPENDENCIES:
        distribution = importlib.metadata.distribution(name)
        for file in distribution.files or ():
            top = file.parts[0]
            if top in ("..", "__pycache__") or top.endswith(".dist-info"):
                continue
            mounts[top] = Path(str(distribution.locate_file(top)))
    return mounts


async def connect_socket(path: Path) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to the executor's socket, refusing anything that is not one.

    The path is opened without following a link and checked, and the
    connection is made through that open file, so the workload, which can
    replace what its socket directory holds, cannot point Tau anywhere else
    (`tau_egress.pool.connect_socket`, which the egress proxy dials the
    guest with too).
    """
    try:
        return await guest_socket(path)
    except NotASocketError as error:
        raise NotASocket(str(error)) from error


@dataclass(slots=True)
class SandboxPeer:
    """One container, as the workspace over its executor sees it (`ExecutorPeer`)."""

    container: str
    directory: Path
    """Its socket directory's parent, which is not mounted: deleted with it."""
    settings: SandboxSettings
    run: Runner
    removed: bool = False
    egress: EgressProcess | None = None
    """Its egress proxy, when ``sandbox.egress`` is on."""
    _exit: str | None = field(default=None)

    @property
    def name(self) -> str:
        return f"the sandbox container {self.container}"

    @property
    def pid(self) -> int | None:
        return None

    @property
    def ended(self) -> bool:
        return self.removed

    @property
    def note(self) -> str:
        return ""

    def describe_exit(self, when: str = "") -> str:
        return (self._exit or f"{self.name} is no longer answering") + when

    async def settle(self, seconds: float) -> None:
        """Ask Podman how the container ended, if it has, to say so."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                ran = await self.run(
                    [self.settings.podman, "inspect", "--format", "{{json .State}}",
                     self.container],
                    seconds,
                )  # fmt: skip
                state = json.loads(ran.out) if ran.code == 0 else None
                if isinstance(state, dict) and not state.get("Running"):
                    self._exit = f"{self.name} {_how_it_ended(state, self.settings)}"

    async def stop(self, seconds: float) -> None:
        """Stop its egress proxy, remove the container, and then its socket directory.

        A container that cannot be removed may still be writing there: its
        directory is left for the sweep that removes it later.
        """
        if self.removed:
            return
        if self.egress is not None:
            # First, so that it signs nothing more for this attempt.
            await self.egress.stop()
        await remove(self.settings, self.run, self.container)
        self.removed = True
        await asyncio.to_thread(delete_tree, self.directory)


_KILLED = 137
"""The status of a container whose processes were killed (128 + SIGKILL)."""


def _how_it_ended(state: Mapping[str, object], settings: SandboxSettings) -> str:
    """How a container ended, as `podman inspect` reports its state.

    The memory cap is the runtime's scope's, which kills the whole sandbox;
    Podman usually notices and says so, and otherwise the sandbox was killed.
    """
    if state.get("OOMKilled"):
        return f"was killed for going past its memory limit ({settings.memory_mb} MiB)"
    code = state.get("ExitCode")
    if code == _KILLED:
        return (
            f"was killed (status {code}): by its memory limit ({settings.memory_mb} MiB),"
            " or from outside"
        )
    return f"exited with status {code}"


@dataclass(slots=True)
class _Sandbox:
    """What every container of one session's sandbox shares."""

    settings: SandboxSettings
    project: Path
    run_dir: Path
    label: str
    code: Mapping[str, Path]
    run: Runner
    owner: Owner
    home: Path

    async def open(self) -> tuple[Link, SandboxPeer]:
        """Start a container and connect to its executor."""
        name = self.owner.container_name()
        directory = self.run_dir / name
        sockets = directory / "s"
        private_dir(directory)
        private_dir(sockets)
        peer = SandboxPeer(name, directory, self.settings, self.run)
        try:
            write_accounts(directory, os.getuid(), os.getgid())
            argv = create_argv(
                self.settings,
                name=name,
                label=self.label,
                project=self.project,
                sockets=sockets,
                code=self.code,
                accounts=directory,
                uid=os.getuid(),
                gid=os.getgid(),
            )
            ran = await self.run([self.settings.podman, *argv], 30.0)
            if ran.code == 0:
                ran = await self.run(
                    [self.settings.podman, *start_argv(self.settings, name)], START_SECONDS
                )
            if ran.code != 0:
                raise SandboxError(f"the sandbox's container did not start: {ran.said}")
            reader, writer = await self._connect(peer, sockets / "exec")
            if self.settings.egress.on:
                try:
                    peer.egress = await EgressProcess.start(
                        self.settings.egress,
                        guest_socket=sockets / "egress",
                        state=directory / "egress",
                        home=self.home,
                        attempt=name,
                    )
                except BaseException:
                    writer.close()
                    raise
        except BaseException:
            with contextlib.suppress(Exception):
                await peer.stop(0)
            raise
        return StreamLink(reader, writer), peer

    async def _connect(
        self, peer: SandboxPeer, path: Path
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        loop = asyncio.get_running_loop()
        give_up = loop.time() + CONNECT_SECONDS
        while True:
            try:
                return await connect_socket(path)
            except (FileNotFoundError, ConnectionRefusedError):
                pass
            except OSError as error:
                raise SandboxError(f"the executor's socket cannot be used: {error}") from error
            if loop.time() >= give_up:
                await peer.settle(5.0)
                raise SandboxError(peer.describe_exit(" before its executor listened"))
            await asyncio.sleep(0.1)


async def start_sandbox(
    project: Path,
    *,
    home: Path,
    home_key: bytes,
    settings: SandboxSettings,
    shell_command_prefix: str | None = None,
    bash_default_timeout: float | None = None,
    run: Runner = run_podman,
) -> LocalProcessWorkspace:
    """Open a workspace over `project` with its executor in a sandbox.

    `home` is the Tau home: the containers' socket directories go under it,
    and its containers are labelled for it. Raises `SandboxError` when the
    sandbox cannot be used; nothing is run outside it instead.
    """
    project = project.resolve()
    _refuse_project(project, home)
    sandbox_egress.check(settings.egress, home)
    uid, gid = os.getuid(), os.getgid()
    await check_runtime(settings, run, uid=uid)
    run_dir = home / "sandbox" / "run"
    private_dir(run_dir)
    label = deployment(home)
    owner = Owner.this_process()
    await sweep(settings, run, label=label, run_dir=run_dir)
    if (settings.image, settings.runtime) not in _checked:
        name = owner.container_name()
        try:
            private_dir(run_dir / name / "s")
            await check_image(
                settings,
                run,
                sockets=run_dir / name / "s",
                name=name,
                label=label,
                uid=uid,
                gid=gid,
            )
        finally:
            await asyncio.to_thread(delete_tree, run_dir / name)
        _checked.add((settings.image, settings.runtime))
    sandbox = _Sandbox(settings, project, run_dir, label, code_mounts(), run, owner, home)
    identity = workspace_id(project)
    options = WorkspaceOptions(
        root=WsPath(WORKSPACE),
        state_dir=WsPath(STATE),
        shell_command_prefix=shell_command_prefix,
        bash_default_timeout=bash_default_timeout,
        token_key=workspace_token_key(home_key, identity),
    )
    return await attach(
        sandbox.open,
        options,
        # The executor says what it likes about itself; the host knows it is
        # a container, and which project's, for trust decisions.
        vouched=Vouched(
            placement="container", workspace_id=identity, max_read_bytes=MAX_READ_BYTES
        ),
        start_seconds=START_SECONDS,
        restart_limit=2,
    )


_PRIVATE = (".ssh", ".gnupg", ".config", ".local", ".aws", ".kube", ".docker", ".password-store")
"""Directories in the user's home that hold keys and credentials."""


def _refuse_project(project: Path, home: Path) -> None:
    """Refuse a project directory that would put the user's secrets in the sandbox.

    The project is mounted read-write: the home directory, a directory of keys
    and credentials in it (`_PRIVATE`), anything in the Tau home, and any
    directory above one of these is not a project to give to a sandbox.
    """
    tau_home = home.resolve()
    user_home = Path.home().resolve()
    if project == user_home or project in user_home.parents:
        raise SandboxError(f"{project} is not mounted into a sandbox: use a project directory")
    for private in (user_home / name for name in _PRIVATE):
        if project == private or private in project.parents:
            raise SandboxError(
                f"{project} is in {private}, which holds keys and credentials:"
                " it is not mounted into a sandbox"
            )
    if project == tau_home or project in tau_home.parents or tau_home in project.parents:
        raise SandboxError(
            f"{project} is, holds or is in the {BRANDING.product_name} home {tau_home},"
            " with its credentials: it is not mounted into a sandbox"
        )


__all__ = [
    "MAX_READ_BYTES",
    "NotASocket",
    "SandboxPeer",
    "code_mounts",
    "connect_socket",
    "start_sandbox",
    "workspace_id",
    "workspace_token_key",
]
