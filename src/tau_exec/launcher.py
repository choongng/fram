"""Start `tau-exec` for one workspace, and hand back that workspace and its executor.

`launch_local_process` makes a socketpair, starts the daemon with one end of
it (``tau-exec --fd N``), shakes hands over the other, and asks the daemon to
open the workspace. What comes back is a `LocalProcessWorkspace`: the
workspace itself, as a `RemoteWorkspace`, with the executor over it on its
`executor` attribute. Closing the workspace closes the connection, and the
daemon exits with it.

The daemon is this interpreter, running this build: the handshake refuses a
daemon whose sources differ, so an upgrade half done is caught here rather
than as a strange tool failure later.

When the daemon dies
--------------------

The daemon exits when its connection ends, so it never outlives the loop. The
other way round, a daemon that dies leaves the loop running: every call made
after that, to the executor or to the workspace, raises
`ExecutorProcessGone`, whose message says how the daemon ended and where its
log is. Nothing restarts it.

Starting it can fail: the interpreter may not start, the daemon may exit
before it answers, or answer as another build. Each raises `LaunchError`, as
does anything else that goes wrong before the workspace is open, and
the caller decides what to do instead; a coding session runs the workspace
in its own process and says why.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, cast

from tau_exec.daemon import DAEMON, ExecutorHostCalls, WorkspaceOptions
from tau_exec.executor import Executor, ToolCallContext, ToolOutcome, ToolSpec
from tau_exec.extension_host import (
    ExtensionGenerationCalls,
    ExtensionOutcome,
    ExtensionRequest,
    ProjectExtensions,
)
from tau_exec.remote import RemoteWorkspace, wire_version
from tau_exec.remote_executor import RemoteExecutor
from tau_exec.workspace import Workspace
from tau_wire import Connection, Disconnected, RemoteError, WireError, connect, socket_link

_log = logging.getLogger(__name__)

START_SECONDS = 30.0
"""How long the daemon has to start and answer the handshake."""

CLOSE_SECONDS = 5.0
"""How long closing a workspace waits for the daemon to stop what runs in it.

A daemon that does not answer in time, because it is stopped or busy in an
extension's blocking call, is not waited for: its connection is closed, and
it has `EXIT_SECONDS` more to exit before it is killed.
"""

EXIT_SECONDS = 5.0
"""How long the daemon has to exit once its connection is closed."""

LOG_BYTES = 5 * 1024 * 1024
"""How large the daemon's log may grow before a launch moves it aside."""

DAEMON_COMMAND: tuple[str, ...] = (sys.executable, "-P", "-m", "tau_exec.daemon")
"""How the daemon is started, before ``--fd N``.

``-P`` keeps the working directory, which is the project's, off `sys.path`:
without it a module there with a standard library name (an ``argparse.py``)
would run in the daemon before anything has decided to trust the project.
"""


class LaunchError(Exception):
    """The daemon could not be started, or did not answer as this build."""


class ExecutorProcessGone(RuntimeError):
    """The daemon a workspace lives in has exited.

    A call that was in flight when it went may or may not have taken effect.
    """


class _Daemon:
    """The daemon process, as far as the loop can see it."""

    def __init__(self, process: asyncio.subprocess.Process, log_file: Path | None) -> None:
        self.process = process
        self.log_file = log_file

    @property
    def pid(self) -> int:
        return self.process.pid

    def describe_exit(self, when: str = "") -> str:
        """How the daemon ended, as far as is known now, `when`, and where to look."""
        status = self.process.returncode
        if status is None:
            ended = f"the executor process ({self.pid}) is no longer answering"
        elif status < 0:
            try:
                name = signal.Signals(-status).name
            except ValueError:
                name = f"signal {-status}"
            ended = f"the executor process ({self.pid}) was killed by {name}"
        else:
            ended = f"the executor process ({self.pid}) exited with status {status}"
        return ended + when + _log_note(self)

    async def settle(self, seconds: float) -> None:
        """Wait up to `seconds` for the process to finish exiting."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.process.wait(), seconds)

    async def stop(self, seconds: float) -> None:
        """Wait for the process to exit, and kill it if it has not in `seconds`.

        Only this process is signalled, by the PID it was started with, and
        only while it has not been reaped, so the PID is still its own.
        """
        await self.settle(seconds)
        if self.process.returncode is None:
            _log.warning("the executor process %d did not exit; killing it", self.pid)
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()


class LocalProcessExecutor:
    """The executor in the daemon, whose calls say so when the daemon has gone."""

    def __init__(self, remote: RemoteExecutor, daemon: _Daemon) -> None:
        self._remote = remote
        self._daemon = daemon

    async def workspace(self) -> Workspace:
        async with self._translated():
            return await self._remote.workspace()

    async def tool_specs(self) -> Sequence[ToolSpec]:
        async with self._translated():
            return await self._remote.tool_specs()

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        async with self._translated():
            return await self._remote.prepare_arguments(tool, arguments)

    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome:
        async with self._translated():
            return await self._remote.call_tool(tool, arguments, ctx)

    async def aclose(self) -> None:
        with contextlib.suppress(WireError):
            await self._remote.aclose()

    @contextlib.asynccontextmanager
    async def _translated(self) -> AsyncIterator[None]:
        try:
            yield
        except Disconnected as error:
            # The connection ends a moment before the process is reaped.
            await self._daemon.settle(1.0)
            raise ExecutorProcessGone(self._daemon.describe_exit()) from error


class RemoteExtensions:
    """A generation of extensions loaded in the daemon, and the executor of their tools.

    Closing it, which a reload or the session's end does, withdraws the
    tools and forgets the extensions' modules in the daemon.
    """

    def __init__(
        self, generation: ExtensionGenerationCalls, executor: LocalProcessExecutor
    ) -> None:
        self._generation = generation
        self.executor: Executor = executor
        self._executor = executor
        self._closed = False

    async def load(self, request: ExtensionRequest) -> ExtensionOutcome:
        """Load one extension, running its `setup_executor` in the daemon."""
        async with self._executor._translated():
            return await self._generation.load(request)

    async def load_project(self, directory: str) -> ProjectExtensions:
        """Load the project extensions in `directory`, of the workspace, in the daemon."""
        async with self._executor._translated():
            return await self._generation.load_project(directory)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._executor.aclose()
        with contextlib.suppress(WireError):
            await self._generation.aclose()


class _GoneStub:
    """The workspace capability, whose calls say so when the daemon has gone.

    Closing is passed through as it is: a workspace whose connection has
    gone is as closed as it will get.
    """

    def __init__(self, stub: Workspace, daemon: _Daemon) -> None:
        self._stub = stub
        self._daemon = daemon

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._stub, name)
        if name == "aclose" or not callable(method):
            return method

        async def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return await method(*args, **kwargs)
            except Disconnected as error:
                await self._daemon.settle(1.0)
                raise ExecutorProcessGone(self._daemon.describe_exit()) from error

        return call


class LocalProcessWorkspace(RemoteWorkspace):
    """A workspace in a `tau-exec` process of its own, with the executor over it.

    Closing it stops what was started in it, closes the connection, and waits
    for the daemon to exit. Each step has a deadline (`CLOSE_SECONDS`, then
    `EXIT_SECONDS`), after which the daemon is killed, so a daemon that has
    stopped answering does not hold the close.
    """

    def __init__(
        self,
        stub: Workspace,
        *,
        executor: LocalProcessExecutor,
        host: ExecutorHostCalls,
        connection: Connection,
        daemon: _Daemon,
    ) -> None:
        super().__init__(cast(Workspace, _GoneStub(stub, daemon)))
        self._raw_stub = stub
        self.executor: Executor = executor
        self._executor = executor
        self._host = host
        self._connection = connection
        self._daemon = daemon
        self._shut = False

    @property
    def stub(self) -> Workspace:
        return self._raw_stub

    @property
    def pid(self) -> int:
        """The daemon's process ID."""
        return self._daemon.pid

    @property
    def returncode(self) -> int | None:
        """The daemon's exit status once it has exited and been reaped."""
        return self._daemon.process.returncode

    def describe_exit(self) -> str:
        return self._daemon.describe_exit()

    async def open_extensions(self) -> RemoteExtensions:
        """Start a generation of extensions in the daemon, over this workspace."""
        async with self._executor._translated():
            generation = await self._host.extensions()
            remote = RemoteExecutor(await generation.executor())
        return RemoteExtensions(generation, LocalProcessExecutor(remote, self._daemon))

    async def aclose(self) -> None:
        if self._shut:
            return
        self._shut = True
        try:
            try:
                async with asyncio.timeout(CLOSE_SECONDS):
                    with contextlib.suppress(WireError):
                        await super().aclose()
                    await self._executor.aclose()
                    with contextlib.suppress(WireError):
                        await self._host.aclose()
            except TimeoutError:
                _log.warning(
                    "the executor process %d did not close its workspace within %g seconds",
                    self.pid,
                    CLOSE_SECONDS,
                )
        finally:
            await self._connection.aclose()
            await self._daemon.stop(EXIT_SECONDS)


async def launch_local_process(
    options: WorkspaceOptions,
    *,
    log_file: Path | None = None,
    command: Sequence[str] = DAEMON_COMMAND,
    start_seconds: float = START_SECONDS,
    env: Mapping[str, str] | None = None,
) -> LocalProcessWorkspace:
    """Start a daemon, open the workspace `options` describe in it, and return it.

    The daemon writes its log, and anything it prints, to `log_file` (appended
    to, mode 0600, moved aside first once past `LOG_BYTES`; its directory is
    made), or nowhere when that is None. Raises
    `LaunchError` when the daemon does not start and answer within
    `start_seconds`; nothing is left running then.
    """
    try:
        ours, theirs = socket.socketpair()
    except OSError as error:
        raise LaunchError(
            f"the connection to the executor process could not be made: {error}"
        ) from error
    log: IO[bytes] | None = None
    process: asyncio.subprocess.Process | None = None
    try:
        if log_file is not None:
            try:
                log = _open_log(log_file)
            except OSError as error:
                raise LaunchError(
                    f"the executor process's log could not be opened: {error}"
                ) from error
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                "--fd",
                str(theirs.fileno()),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log if log is not None else asyncio.subprocess.DEVNULL,
                stderr=log if log is not None else asyncio.subprocess.DEVNULL,
                pass_fds=(theirs.fileno(),),
                # Away from the loop's terminal: its interrupts and stops are
                # the loop's, and the daemon ends with its connection.
                start_new_session=True,
                env=None if env is None else dict(env),
            )
        except OSError as error:
            raise LaunchError(f"the executor process could not be started: {error}") from error
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()
        if log is not None:
            log.close()
    daemon = _Daemon(process, log_file)
    try:
        return await _open(ours, options, daemon, start_seconds)
    except BaseException:
        ours.close()
        await daemon.stop(0)
        raise


async def _open(
    sock: socket.socket, options: WorkspaceOptions, daemon: _Daemon, start_seconds: float
) -> LocalProcessWorkspace:
    connection: Connection | None = None
    try:
        async with asyncio.timeout(start_seconds):
            connection, root = await connect(
                await socket_link(sock),
                version=wire_version(),
                want=DAEMON,
                handshake_seconds=start_seconds,
            )
            host = await root.open(options)
            remote = RemoteExecutor(await host.executor())
            stub: Any = await _workspace_stub(remote)
    except TimeoutError as error:
        if connection is not None:
            await connection.aclose()
        raise LaunchError(
            f"the executor process ({daemon.pid}) did not answer within {start_seconds:g} seconds"
            + _log_note(daemon)
        ) from error
    except RemoteError as error:
        if connection is not None:
            await connection.aclose()
        if error.code == "version_mismatch":
            raise LaunchError(
                f"the executor process is another build: {error.message}" + _log_note(daemon)
            ) from error
        raise LaunchError(
            f"the executor process could not open {options.root}: {error.message}"
            + _log_note(daemon)
        ) from error
    except WireError as error:
        if connection is not None:
            await connection.aclose()
        await daemon.settle(1.0)
        raise LaunchError(daemon.describe_exit(" before it answered")) from error
    except Exception as error:
        # Whatever else goes wrong in starting it, the caller falls back.
        if connection is not None:
            await connection.aclose()
        raise LaunchError(
            f"the executor process ({daemon.pid}) could not be opened: {error!r}"
            + _log_note(daemon)
        ) from error
    executor = LocalProcessExecutor(remote, daemon)
    return LocalProcessWorkspace(
        stub, executor=executor, host=host, connection=connection, daemon=daemon
    )


async def _workspace_stub(remote: RemoteExecutor) -> Workspace:
    """The executor's workspace capability, which its tool calls are to name."""
    workspace = await remote.workspace()
    assert isinstance(workspace, RemoteWorkspace)
    return workspace.stub


def _open_log(path: Path) -> IO[bytes]:
    """Open the daemon's log to append to, readable by this user alone.

    A log grown past `LOG_BYTES` is first moved aside to ``<name>.1``,
    replacing the one moved there before, so it holds this run and about the
    last `LOG_BYTES` before it, and no more.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        if path.stat().st_size > LOG_BYTES:
            path.replace(path.with_name(path.name + ".1"))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
    try:
        # A log made before it was made private.
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "ab")
    except BaseException:
        os.close(fd)
        raise


def _log_note(daemon: _Daemon) -> str:
    return "" if daemon.log_file is None else f"; its log is {daemon.log_file}"


__all__ = [
    "CLOSE_SECONDS",
    "DAEMON_COMMAND",
    "EXIT_SECONDS",
    "LOG_BYTES",
    "START_SECONDS",
    "ExecutorProcessGone",
    "LaunchError",
    "LocalProcessExecutor",
    "LocalProcessWorkspace",
    "RemoteExtensions",
    "launch_local_process",
]
