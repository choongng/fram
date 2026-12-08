"""`tau-exec`: an executor in a process of its own.

The daemon serves `LocalExecutor` and `LocalWorkspace` over the wire. A loop
reaches it in one of two ways:

- ``tau-exec --fd N`` serves one connection on a descriptor it inherited,
  one end of a socketpair whose other end the loop kept. It exits when that
  connection ends, which is also what happens when the loop dies. This is
  how `tau_exec.launcher` starts it.
- ``tau-exec --socket PATH`` listens on a Unix socket and serves every
  connection made to it, until it is told to stop with SIGTERM or SIGINT.
  It refuses a path where another daemon is listening.

Either way, SIGTERM closes what the daemon holds, ending the commands running
in its workspaces, before it exits.

What a connection is given
--------------------------

The root capability is a `Daemon`, which has one method: `open` makes a
workspace rooted where the loop says, an executor over it with `read`,
`write`, `edit` and `bash` published, and returns an `ExecutorHost` for the
two. Letting go of the host, or losing the connection, closes the workspace,
which stops every command still running in it.

The daemon is the loop's own build: the handshake refuses a peer whose
sources differ (`tau_exec.remote.wire_version`).

What it says
------------

A tool's unexpected exception travels to the loop with its text, as it
would read in process (`serve_executor`). The traceback stays here, in the
log: standard error, or the file named with ``--log-file``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import socket
import stat
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tau_exec.bash_tool import DEFAULT_BASH_TIMEOUT_SECONDS
from tau_exec.builtin_tools import register_builtin_tools
from tau_exec.egress_forwarder import Forwarder
from tau_exec.executor import LocalExecutor
from tau_exec.extension_host import ExtensionGeneration, ExtensionGenerationCalls
from tau_exec.local import LocalWorkspace
from tau_exec.local_jobs import WATCH_SECONDS
from tau_exec.remote import wire_version
from tau_exec.remote_executor import ExecutorCalls, ExecutorServer
from tau_exec.workspace import WsPath
from tau_wire import (
    Acceptor,
    Connection,
    InterfaceSpec,
    Served,
    StreamLink,
    interface,
    socket_link,
)

_log = logging.getLogger("tau_exec.daemon")


@dataclass(frozen=True, slots=True)
class WorkspaceOptions:
    """What the loop asks of the workspace and executor `Daemon.open` makes."""

    root: WsPath
    """The workspace's root directory, as the daemon sees it."""

    state_dir: WsPath | None = None
    """Where the executor keeps files of its own; a temporary one when None."""

    jobs_dir: WsPath | None = None
    """The registry of jobs; ``jobs`` under the state directory when None."""

    jobs_watch_seconds: float = WATCH_SECONDS
    """How often `watch_jobs` reads the registry."""

    shell_command_prefix: str | None = None
    """Prepended to every command the `bash` tool runs."""

    bash_default_timeout: float | None = DEFAULT_BASH_TIMEOUT_SECONDS
    """The `bash` tool's timeout when a call names none; None for no limit."""

    token_key: bytes | None = field(default=None, repr=False)
    """The key a persisted job's token is signed with; one of its own when None.

    A token is reclaimed only by a daemon holding the key it was signed with,
    so a loop that wants a job persisted under one daemon reclaimed under the
    next gives each the same key.
    """


class ExecutorHostCalls(Protocol):
    """One workspace in the daemon, and what serves it."""

    async def executor(self) -> ExecutorCalls: ...

    async def extensions(self) -> ExtensionGenerationCalls:
        """Start a generation of extensions, over this workspace."""
        ...

    async def aclose(self) -> None:
        """Close the workspace, stopping every command still running in it."""
        ...


class DaemonCalls(Protocol):
    """The root a connection to `tau-exec` is given."""

    async def open(self, options: WorkspaceOptions) -> ExecutorHostCalls: ...


EXECUTOR_HOST: InterfaceSpec[ExecutorHostCalls] = interface(
    ExecutorHostCalls, methods=("executor", "extensions", "aclose"), name="ExecutorHost"
)
DAEMON: InterfaceSpec[DaemonCalls] = interface(DaemonCalls, methods=("open",), name="Daemon")


class ExecutorHost:
    """A workspace, the executor over it, and the server for the executor."""

    def __init__(
        self,
        workspace: LocalWorkspace,
        executor: LocalExecutor,
        *,
        token_key: bytes | None = None,
    ) -> None:
        self.workspace = workspace
        self._token_key = token_key
        self._executor = ExecutorServer(executor, token_key=token_key)
        self._closed = False

    async def executor(self) -> ExecutorServer:
        return self._executor

    async def extensions(self) -> ExtensionGeneration:
        """A generation, which the loop lets go of when it reloads or ends."""
        return ExtensionGeneration(self.workspace, token_key=self._token_key)

    async def aclose(self) -> None:
        """Runs when the loop closes the host, lets go of it, or its connection ends."""
        if self._closed:
            return
        self._closed = True
        await self.workspace.aclose()


class Daemon:
    """Opens workspaces for one connection."""

    async def open(self, options: WorkspaceOptions) -> ExecutorHost:
        workspace = LocalWorkspace(
            options.root,
            state_dir=options.state_dir,
            jobs_dir=options.jobs_dir,
            jobs_watch_seconds=options.jobs_watch_seconds,
        )
        try:
            executor = LocalExecutor(workspace)
            await register_builtin_tools(
                executor,
                shell_command_prefix=options.shell_command_prefix,
                bash_default_timeout=options.bash_default_timeout,
            )
        except BaseException:
            await workspace.aclose()
            raise
        return ExecutorHost(workspace, executor, token_key=options.token_key)


def serve_daemon(**options: Any) -> Acceptor:
    """The acceptor that gives each connection a `Daemon` as its root.

    `options` are `tau_wire.Acceptor`'s. As with `serve_executor`, what a
    tool's unexpected exception said reaches the loop unless
    `redact_errors=True` is among them.
    """
    options.setdefault("version", wire_version())
    options.setdefault("redact_errors", False)
    return Acceptor(roots={DAEMON.name: lambda _: Served(Daemon(), DAEMON)}, **options)


# -- the process --------------------------------------------------------------


async def serve_descriptor(fd: int, stop: asyncio.Event | None = None) -> None:
    """Serve the one connection on the inherited socket `fd`, until it ends.

    Setting `stop` ends the connection from this side, which closes the
    workspace and stops every command still running in it.
    """
    sock = socket.socket(fileno=fd)
    # Inherited, it was inheritable; a command started without closing its
    # descriptors, by an extension say, would hold the connection open after
    # the daemon had gone, and the loop would never see it end.
    sock.set_inheritable(False)
    acceptor = serve_daemon()
    try:
        connection = await acceptor.accept(await socket_link(sock))
        if connection is not None:
            await _until_closed_or(connection, stop)
    finally:
        await acceptor.aclose()


async def _until_closed_or(connection: Connection, stop: asyncio.Event | None) -> None:
    """Wait for `connection` to end, ending it first if `stop` is set."""
    if stop is None:
        await connection.wait_closed()
        return
    closed = asyncio.create_task(connection.wait_closed())
    stopped = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait((closed, stopped), return_when=asyncio.FIRST_COMPLETED)
    finally:
        closed.cancel()
        stopped.cancel()
    if stop.is_set():
        _log.info("tau-exec %d told to stop; closing its workspace", os.getpid())
        await connection.aclose()


async def serve_socket(path: Path, stop: asyncio.Event) -> None:
    """Serve every connection made to a Unix socket at `path`, until `stop` is set.

    The socket is made for this user alone, and removed when the daemon
    stops if it is still the one this daemon made. A socket left at `path` by
    a daemon that died is replaced; one that still answers is another's, and
    neither it nor anything else that is not a socket is touched:
    `SocketInUse` is raised.
    """
    _clear_socket_path(path)
    acceptor = serve_daemon()
    tasks: set[asyncio.Task[None]] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connection = await acceptor.accept(StreamLink(reader, writer))
        if connection is not None:
            await connection.wait_closed()

    def track(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(handle(reader, writer), name="tau-exec-connection")
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    old_mask = os.umask(0o077)
    try:
        server = await asyncio.start_unix_server(track, path=str(path))
    finally:
        os.umask(old_mask)
    bound = _identity(path)
    try:
        _log.info("tau-exec %d listening on %s", os.getpid(), path)
        await stop.wait()
    finally:
        server.close()
        await server.wait_closed()
        await acceptor.aclose()
        for task in list(tasks):
            task.cancel()
        if bound is not None and _identity(path) == bound:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()


class SocketInUse(Exception):
    """The socket path is taken: another daemon answers there, or it is not a socket."""


class ForwarderFailed(Exception):
    """The egress forwarder could not listen: in gVisor, a sandbox with no loopback."""


def _clear_socket_path(path: Path) -> None:
    """Remove a socket a daemon that died left at `path`; refuse anything else."""
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(status.st_mode):
        raise SocketInUse(f"{path} exists and is not a socket")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(1.0)
        probe.connect(str(path))
    except OSError:
        path.unlink(missing_ok=True)
        return
    finally:
        probe.close()
    raise SocketInUse(f"another process is already listening on {path}")


def _identity(path: Path) -> tuple[int, int] | None:
    """What tells one file at `path` from another, or None if there is none."""
    try:
        status = os.lstat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tau-exec",
        description="Serve an executor and its workspace over the wire.",
    )
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--fd",
        type=int,
        help="serve the one connection on this inherited socket descriptor, then exit",
    )
    where.add_argument(
        "--socket",
        type=Path,
        help="listen on a Unix socket at this path until SIGTERM or SIGINT",
    )
    parser.add_argument(
        "--egress-socket",
        type=Path,
        help="with --socket: bind this Unix socket for the host's egress proxy to connect to",
    )
    parser.add_argument(
        "--egress-port",
        type=int,
        default=0,
        help="with --egress-socket: the loopback port the sandbox's programs use as their proxy",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="append the log here instead of writing it to standard error",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="the least severe record logged (default: WARNING)",
    )
    return parser.parse_args(argv)


def _ignore_interrupt(signum: int, frame: object) -> None:
    """Do nothing with an interrupt; see `main`. An exec resets it to the default."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run `tau-exec`. Returns the exit status."""
    args = _parse(argv)
    handler: logging.Handler = (
        logging.FileHandler(args.log_file, encoding="utf-8")
        if args.log_file is not None
        else logging.StreamHandler(sys.stderr)
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s tau-exec[%(process)d] %(levelname)s %(name)s: %(message)s")
    )
    logging.basicConfig(level=args.log_level, handlers=[handler], force=True)
    if args.fd is not None:
        # The loop's terminal is not the daemon's: an interrupt typed there is
        # the loop's to handle, and the daemon ends with its connection. A
        # handler that does nothing, not `SIG_IGN`, which every command it
        # runs would inherit, making them deaf to an interrupt sent them.
        signal.signal(signal.SIGINT, _ignore_interrupt)

        async def descriptor() -> None:
            # Terminated, it closes the workspace as if the loop had let go.
            stop = asyncio.Event()
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
            await serve_descriptor(args.fd, stop)

        asyncio.run(descriptor())
        return 0

    if args.egress_socket is not None and not 0 < args.egress_port < 65536:
        print("tau-exec: --egress-socket needs --egress-port", file=sys.stderr)
        return 2

    async def listen() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, stop.set)
        egress: asyncio.Task[None] | None = None
        if args.egress_socket is not None:
            # In a sandbox: the programs' way out, through the host (see
            # `tau_exec.egress_forwarder`).
            forwarder = Forwarder(args.egress_socket, args.egress_port)
            ready = asyncio.Event()
            egress = asyncio.create_task(forwarder.serve(ready), name="tau-exec-egress")
            waiting = asyncio.create_task(ready.wait())
            await asyncio.wait({egress, waiting}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            if egress.done():
                # No way out is a sandbox that cannot do what it was made for:
                # say so, rather than serve programs whose proxy is not there.
                raise ForwarderFailed(f"the egress forwarder did not start: {egress.exception()}")
        try:
            await serve_socket(args.socket, stop)
        finally:
            if egress is not None:
                egress.cancel()
                await asyncio.gather(egress, return_exceptions=True)

    try:
        asyncio.run(listen())
    except (SocketInUse, ForwarderFailed) as error:
        _log.error("%s", error)
        print(f"tau-exec: {error}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "DAEMON",
    "EXECUTOR_HOST",
    "Daemon",
    "DaemonCalls",
    "ExecutorHost",
    "ExecutorHostCalls",
    "SocketInUse",
    "WorkspaceOptions",
    "main",
    "serve_daemon",
    "serve_descriptor",
    "serve_socket",
]


if __name__ == "__main__":
    raise SystemExit(main())
