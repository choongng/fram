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
other way round, a daemon that dies leaves the loop running. The call it was
serving raises `ExecutorProcessGone`, whose message says how the daemon ended
and where its log is; that call may or may not have taken effect, so it is
not made again. The next call starts a new daemon over the same workspace,
and extension generations load again in it; then each restart listener is
told, with a `WorkspaceRestart`. An out-of-memory kill, which a
sandbox with a memory limit makes likely, costs one tool call, not the
session. A daemon that keeps dying is restarted `RESTART_LIMIT` times within
`RESTART_WINDOW_SECONDS`, and after that every call says it is gone.

Starting it can fail: the interpreter may not start, the daemon may exit
before it answers, or answer as another build. Each raises `LaunchError`, as
does anything else that goes wrong before the workspace is open, and
the caller decides what to do instead; a coding session runs the workspace
in its own process and says why. A restart that fails in any of these ways
makes the call that asked for it raise `ExecutorProcessGone`, saying why.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Protocol, cast

from tau_exec.daemon import DAEMON, ExecutorHostCalls, WorkspaceOptions
from tau_exec.executor import Executor, ToolCallContext, ToolOutcome, ToolSpec
from tau_exec.extension_host import (
    ExtensionGenerationCalls,
    ExtensionOutcome,
    ExtensionRequest,
    ProjectExtensions,
)
from tau_exec.remote import RemoteWorkspace, Vouched, wire_version
from tau_exec.remote_executor import RemoteExecutor
from tau_exec.workspace import (
    ExecSpec,
    ExecStatus,
    JobInfo,
    KillHow,
    Process,
    Sink,
    Workspace,
)
from tau_wire import (
    CallTimes,
    Connection,
    Disconnected,
    Link,
    RemoteError,
    WireError,
    connect,
    socket_link,
)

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

RESTART_LIMIT = 3
"""How many daemons are started in place of dead ones within `RESTART_WINDOW_SECONDS`."""

RESTART_WINDOW_SECONDS = 600.0
"""The window `RESTART_LIMIT` counts restarts in: a daemon that keeps dying is let go."""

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


class ExecutorPeer(Protocol):
    """What the host knows of an executor besides its connection.

    A daemon the host started is a process it can wait for and kill; an
    executor reached another way is whatever placed it. Either way the
    workspace asks the same things of it: whether it is known to have ended,
    how, and to stop it.
    """

    @property
    def name(self) -> str:
        """What a message calls it, as in "the executor process (1234)"."""
        ...

    @property
    def pid(self) -> int | None:
        """Its process ID on this host, when it is a process of this host's."""
        ...

    @property
    def ended(self) -> bool:
        """Whether it is known to have ended, without asking it."""
        ...

    @property
    def note(self) -> str:
        """Where to look for more, as "; its log is ...", or nothing."""
        ...

    def describe_exit(self, when: str = "") -> str:
        """How it ended, as far as is known now, `when`, and where to look."""
        ...

    async def settle(self, seconds: float) -> None:
        """Wait up to `seconds` for it to finish ending."""
        ...

    async def stop(self, seconds: float) -> None:
        """Wait up to `seconds` for it to end, then end it.

        Called once its connection has closed, which for now is taken as the
        executor's end: nothing resumes a connection to it. It may be called
        more than once and must be harmless after the first. What it raises
        is logged and otherwise ignored.
        """
        ...


async def _stop_quietly(peer: ExecutorPeer, seconds: float) -> None:
    try:
        await peer.stop(seconds)
    except Exception:
        _log.warning("could not stop %s", peer.name, exc_info=True)


class _Daemon:
    """The daemon process, as far as the loop can see it."""

    def __init__(self, process: asyncio.subprocess.Process, log_file: Path | None) -> None:
        self.process = process
        self.log_file = log_file

    @property
    def name(self) -> str:
        return f"the executor process ({self.pid})"

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def ended(self) -> bool:
        return self.process.returncode is not None

    @property
    def note(self) -> str:
        return "" if self.log_file is None else f"; its log is {self.log_file}"

    def describe_exit(self, when: str = "") -> str:
        """How the daemon ended, as far as is known now, `when`, and where to look."""
        status = self.process.returncode
        if status is None:
            ended = f"{self.name} is no longer answering"
        elif status < 0:
            try:
                name = signal.Signals(-status).name
            except ValueError:
                name = f"signal {-status}"
            ended = f"{self.name} was killed by {name}"
        else:
            ended = f"{self.name} exited with status {status}"
        return ended + when + self.note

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


@dataclass(slots=True)
class _Incarnation:
    """One executor, and the workspace and executor opened in it."""

    daemon: ExecutorPeer
    connection: Connection
    host: ExecutorHostCalls
    remote: RemoteExecutor
    stub: Workspace

    @property
    def gone(self) -> bool:
        """Whether the daemon is known to have ended, without asking it."""
        return self.connection.closed or self.daemon.ended

    async def discard(self) -> None:
        """Let go of a daemon that has ended, and reap it."""
        await self.connection.aclose()
        await _stop_quietly(self.daemon, 1.0)


class LocalProcessExecutor:
    """An executor in the daemon, whose calls say so when the daemon has gone.

    Each call is made in the daemon the workspace has now, so after a
    restart the same object reaches the new one.
    """

    def __init__(
        self,
        workspace: LocalProcessWorkspace,
        remote: Callable[[_Incarnation], Awaitable[RemoteExecutor]],
        last: Callable[[], RemoteExecutor],
    ) -> None:
        self._owner = workspace
        self._remote = remote
        self._last = last

    async def workspace(self) -> Workspace:
        return self._owner

    async def tool_specs(self) -> Sequence[ToolSpec]:
        async with self._owner._translated() as live:
            return await (await self._remote(live)).tool_specs()

    async def prepare_arguments(
        self, tool: str, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        async with self._owner._translated() as live:
            return await (await self._remote(live)).prepare_arguments(tool, arguments)

    async def call_tool(
        self, tool: str, arguments: Mapping[str, object], ctx: ToolCallContext
    ) -> ToolOutcome:
        async with self._owner._translated() as live:
            return await (await self._remote(live)).call_tool(tool, arguments, ctx)

    async def aclose(self) -> None:
        # Closing never starts a daemon, or loads a generation, only to close it.
        with contextlib.suppress(WireError, ExecutorProcessGone):
            await self._last().aclose()


async def _executor_of(live: _Incarnation) -> RemoteExecutor:
    return live.remote


class RemoteExtensions:
    """A generation of extensions loaded in the daemon, and the executor of their tools.

    Closing it, which a reload or the session's end does, withdraws the
    tools and forgets the extensions' modules in the daemon. What it loaded
    is remembered, so that a daemon started in place of one that died loads
    it again.
    """

    def __init__(
        self,
        workspace: LocalProcessWorkspace,
        generation: ExtensionGenerationCalls,
        remote: RemoteExecutor,
        live: _Incarnation,
    ) -> None:
        self._owner = workspace
        self._generation = generation
        self._remote = remote
        self._loaded: list[ExtensionRequest | str] = []
        """Each extension request, and each project directory, in the order loaded."""
        self._in = live
        """The daemon `_generation` and `_remote` are in, or were last tried in."""
        self._lost: str | None = None
        """Why this generation could not be loaded again in `_in`, if it could not."""
        self._reloading = asyncio.Lock()
        self._executor = LocalProcessExecutor(workspace, self._remote_in, lambda: self._remote)
        self.executor: Executor = self._executor
        self._closed = False

    async def _remote_in(self, live: _Incarnation) -> RemoteExecutor:
        await self._kept_in(live)
        return self._remote

    async def _kept_in(self, live: _Incarnation) -> None:
        """Load this generation again in `live` if it is not loaded there yet,
        and raise if it could not be."""
        if self._in is not live:
            # A restart cut short, by a cancel, left it in the daemon before.
            await self._reload_in(live, [])
        if self._lost is not None:
            raise ExecutorProcessGone(self._lost)

    async def load(self, request: ExtensionRequest) -> ExtensionOutcome:
        """Load one extension, running its `setup_executor` in the daemon."""
        async with self._owner._translated() as live:
            await self._kept_in(live)
            outcome = await self._generation.load(request)
        self._loaded.append(request)
        return outcome

    async def load_project(self, directory: str) -> ProjectExtensions:
        """Load the project extensions in `directory`, of the workspace, in the daemon."""
        async with self._owner._translated() as live:
            await self._kept_in(live)
            found = await self._generation.load_project(directory)
        self._loaded.append(directory)
        return found

    async def _reload_in(self, live: _Incarnation, problems: list[str]) -> None:
        """Load what this generation had loaded again, in a new daemon.

        Called with the workspace's restart under way, or by the next call
        when that was cut short. What does not load again is logged and added
        to `problems` as it is found, so that a reload cut short still says
        what it found; if the generation cannot be opened at all, its tools
        say so when they are called, until it is loaded in a later daemon. A
        reload cancelled part way leaves the generation where it was, so the
        next call loads it again.
        """

        def problem(text: str) -> None:
            _log.warning("after a restart, %s", text)
            problems.append(text)

        async with self._reloading:
            if self._in is live:
                return
            try:
                generation = await live.host.extensions()
                remote = RemoteExecutor(await generation.executor(), vouched=self._owner._vouched)
                for item in self._loaded:
                    if isinstance(item, str):
                        found = await generation.load_project(item)
                        for trouble in found.problems:
                            problem(f"{trouble.name or trouble.path}: {trouble.message}")
                        for extension in found.extensions:
                            failed = extension.outcome.unloadable or extension.outcome.failed
                            if failed is not None:
                                problem(f"{extension.name} did not load: {failed}")
                    else:
                        outcome = await generation.load(item)
                        failed = outcome.unloadable or outcome.failed
                        if failed is not None:
                            problem(f"{item.name} did not load: {failed}")
            except (WireError, OSError) as error:
                self._in = live
                self._lost = (
                    "the executor process was restarted, and the extension tools it ran"
                    f" could not be loaded in the new one: {error}"
                )
                problem(self._lost)
                return
            self._generation, self._remote = generation, remote
            self._in, self._lost = live, None

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(ValueError):
            self._owner._generations.remove(self)
        await self._executor.aclose()
        with contextlib.suppress(WireError):
            await self._generation.aclose()


@dataclass(frozen=True, slots=True)
class WorkspaceRestart:
    """What a restart listener is told when a new daemon replaced one that died."""

    ended: str
    """How the daemon that died ended, as `describe_exit` says it."""
    pid: int | None
    """The new daemon's process ID, when it is a process of this host's."""
    restarts: int
    """How many daemons have been started in place of dead ones, this one included."""
    reload_problems: tuple[str, ...]
    """What the extension generations could not load again in the new daemon."""


type RestartListener = Callable[[WorkspaceRestart], None]


class _LiveStub:
    """The workspace capability of whichever daemon is the workspace's now.

    `RemoteWorkspace` calls this as it would the capability itself. Each
    call starts a new daemon first if the last one has died.
    """

    def __init__(self, owner: LocalProcessWorkspace) -> None:
        self._owner = owner

    async def aclose(self) -> None:
        # Closing never starts a daemon only to close it.
        with contextlib.suppress(WireError):
            await self._owner._current.stub.aclose()

    def __getattr__(self, name: str) -> Callable[..., Awaitable[Any]]:
        async def call(*args: Any, **kwargs: Any) -> Any:
            async with self._owner._translated() as live:
                return await getattr(live.stub, name)(*args, **kwargs)

        return call


class LocalProcessWorkspace(RemoteWorkspace):
    """A workspace in a `tau-exec` process of its own, with the executor over it.

    When the daemon dies, the call it was serving fails with
    `ExecutorProcessGone`, and the next call starts a new daemon over the
    same root and makes it there; extension generations load again in it.
    Restarts are limited: after `restart_limit` within `restart_window`
    seconds, no more are made, and every call says why.

    Closing it stops what was started in it, closes the connection, and waits
    for the daemon to exit. Each step has a deadline (`CLOSE_SECONDS`, then
    `EXIT_SECONDS`), after which the daemon is killed, so a daemon that has
    stopped answering does not hold the close.
    """

    def __init__(
        self,
        first: _Incarnation,
        *,
        relaunch: Callable[[], Awaitable[_Incarnation]],
        restart_limit: int = RESTART_LIMIT,
        restart_window: float = RESTART_WINDOW_SECONDS,
        call_times: CallTimes | None = None,
        vouched: Vouched | None = None,
    ) -> None:
        super().__init__(cast(Workspace, _LiveStub(self)), vouched=vouched)
        self._current = first
        self._relaunch = relaunch
        self._restart_limit = restart_limit
        self._restart_window = restart_window
        self._restarted_at: deque[float] = deque()
        self._restart_lock = asyncio.Lock()
        self._given_up: str | None = None
        self._generations: list[RemoteExtensions] = []
        self._executor = LocalProcessExecutor(self, _executor_of, lambda: self._current.remote)
        self.executor: Executor = self._executor
        self.restarts = 0
        """How many daemons have been started in place of one that died."""
        self.call_times = call_times
        """How long the calls to its daemons took to be answered, by method."""
        self._restart_listeners: list[RestartListener] = []
        self._shut = False

    @property
    def stub(self) -> Workspace:
        """The current daemon's workspace capability, which tool calls name."""
        return self._current.stub

    @property
    def pid(self) -> int | None:
        """The current daemon's process ID, when it is a process of this host's."""
        return self._current.daemon.pid

    @property
    def returncode(self) -> int | None:
        """The current daemon's exit status once it has exited and been reaped."""
        daemon = self._current.daemon
        return daemon.process.returncode if isinstance(daemon, _Daemon) else None

    def describe_exit(self) -> str:
        return self._current.daemon.describe_exit()

    def add_restart_listener(self, listener: RestartListener) -> Callable[[], None]:
        """Call `listener` after each restart; return a function that stops it.

        It is called in the task whose call found the daemon dead, with the
        restart's lock held and that call still waiting, so it must return
        at once: work it starts is scheduled, never awaited. What it raises
        is logged.
        """
        self._restart_listeners.append(listener)

        def remove() -> None:
            with contextlib.suppress(ValueError):
                self._restart_listeners.remove(listener)

        return remove

    async def open_extensions(self) -> RemoteExtensions:
        """Start a generation of extensions in the daemon, over this workspace."""
        async with self._translated() as live:
            generation = await live.host.extensions()
            remote = RemoteExecutor(await generation.executor(), vouched=self._vouched)
        extensions = RemoteExtensions(self, generation, remote, live)
        self._generations.append(extensions)
        return extensions

    async def exec(
        self, spec: ExecSpec, output: Sink[bytes], *, stderr: Sink[bytes] | None = None
    ) -> Process:
        process = await super().exec(spec, output, stderr=stderr)
        return _InDaemon(self, self._current, process)

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        watch = await super().watch_jobs(events)
        return _InDaemon(self, self._current, watch)

    @contextlib.asynccontextmanager
    async def _translated(self) -> AsyncIterator[_Incarnation]:
        """Yield a live daemon, and turn its going mid-call into `ExecutorProcessGone`."""
        live = await self._live()
        async with self._gone_from(live):
            yield live

    @contextlib.asynccontextmanager
    async def _gone_from(self, live: _Incarnation) -> AsyncIterator[None]:
        """Turn the going of `live` mid-call into `ExecutorProcessGone`."""
        try:
            yield
        except Disconnected as error:
            # The connection ends a moment before the process is reaped.
            await live.daemon.settle(1.0)
            after = (
                "; the next call starts a new one"
                if len(self._recent_restarts()) < self._restart_limit
                else "; it has been restarted too often to be started again"
            )
            raise ExecutorProcessGone(live.daemon.describe_exit() + after) from error

    def _recent_restarts(self) -> deque[float]:
        """When the restarts within the window were made, forgetting older ones."""
        now = time.monotonic()
        while self._restarted_at and now - self._restarted_at[0] > self._restart_window:
            self._restarted_at.popleft()
        return self._restarted_at

    async def _live(self) -> _Incarnation:
        """The current daemon, or a new one in place of one that has died."""
        current = self._current
        if not current.gone:
            return current
        async with self._restart_lock:
            if self._current is not current:
                return self._current
            if self._shut:
                raise ExecutorProcessGone(current.daemon.describe_exit())
            if self._given_up is not None:
                raise ExecutorProcessGone(self._given_up)
            await current.daemon.settle(1.0)
            ended = current.daemon.describe_exit()
            recent = self._recent_restarts()
            if len(recent) >= self._restart_limit:
                self._given_up = (
                    f"{ended}; it has been restarted {len(recent)} times in"
                    f" {self._restart_window:g} seconds, and is not restarted again"
                )
                raise ExecutorProcessGone(self._given_up)
            await current.discard()
            # Counted once tried to the end: a call cancelled while the new
            # daemon starts does not spend the budget.
            started = time.monotonic()
            try:
                fresh = await self._relaunch()
            except LaunchError as error:
                recent.append(started)
                raise ExecutorProcessGone(
                    f"{ended}; a new one could not be started: {error}"
                ) from error
            recent.append(started)
            if self._shut:
                # Closed while it started: what the close did not see is
                # closed here, so that no daemon outlives the workspace.
                await fresh.connection.aclose()
                await _stop_quietly(fresh.daemon, EXIT_SECONDS)
                raise ExecutorProcessGone(f"{ended}; the workspace has been closed")
            self._current = fresh
            self.restarts += 1
            _log.warning("%s; started %s in its place", ended, fresh.daemon.name)
            problems: list[str] = []
            try:
                for generation in list(self._generations):
                    await generation._reload_in(fresh, problems)
            finally:
                # The new daemon is current: the listeners hear of it even
                # when the call that started it is cancelled while reloading.
                self._tell_restart_listeners(
                    WorkspaceRestart(
                        ended=ended,
                        pid=fresh.daemon.pid,
                        restarts=self.restarts,
                        reload_problems=tuple(problems),
                    )
                )
            return fresh

    def _tell_restart_listeners(self, restart: WorkspaceRestart) -> None:
        for listener in list(self._restart_listeners):
            try:
                listener(restart)
            except Exception:
                _log.exception("a restart listener failed")

    async def aclose(self) -> None:
        if self._shut:
            return
        self._shut = True
        current = self._current
        try:
            try:
                async with asyncio.timeout(CLOSE_SECONDS):
                    with contextlib.suppress(WireError):
                        await super().aclose()
                    await self._executor.aclose()
                    with contextlib.suppress(WireError):
                        await current.host.aclose()
            except TimeoutError:
                _log.warning(
                    "%s did not close its workspace within %g seconds",
                    current.daemon.name,
                    CLOSE_SECONDS,
                )
        finally:
            await current.connection.aclose()
            await _stop_quietly(current.daemon, EXIT_SECONDS)


class _InDaemon:
    """A command or watch of one daemon, which says so when that daemon has gone.

    It is not made again in a new daemon: its streams have ended, with an
    error, and `wait` raises `ExecutorProcessGone`.
    """

    def __init__(self, owner: LocalProcessWorkspace, live: _Incarnation, process: Process) -> None:
        self._owner = owner
        self._live = live
        self._process = process

    async def wait(self) -> ExecStatus:
        async with self._owner._gone_from(self._live):
            return await self._process.wait()

    async def kill(self, *, how: KillHow = "kill") -> None:
        async with self._owner._gone_from(self._live):
            await self._process.kill(how=how)


async def launch_local_process(
    options: WorkspaceOptions,
    *,
    log_file: Path | None = None,
    command: Sequence[str] = DAEMON_COMMAND,
    start_seconds: float = START_SECONDS,
    env: Mapping[str, str] | None = None,
    restart_limit: int = RESTART_LIMIT,
    restart_window: float = RESTART_WINDOW_SECONDS,
) -> LocalProcessWorkspace:
    """Start a daemon, open the workspace `options` describe in it, and return it.

    The daemon writes its log, and anything it prints, to `log_file` (appended
    to, mode 0600, moved aside first once past `LOG_BYTES`; its directory is
    made), or nowhere when that is None. Raises
    `LaunchError` when the daemon does not start and answer within
    `start_seconds`; nothing is left running then. A daemon that dies later is
    started again the same way, at most `restart_limit` times in
    `restart_window` seconds.
    """

    # One for every daemon this workspace starts, so a restart keeps the count.
    call_times = CallTimes()

    async def start() -> _Incarnation:
        return await _start(options, log_file, command, start_seconds, env, call_times)

    return LocalProcessWorkspace(
        await start(),
        relaunch=start,
        restart_limit=restart_limit,
        restart_window=restart_window,
        call_times=call_times,
    )


async def _start(
    options: WorkspaceOptions,
    log_file: Path | None,
    command: Sequence[str],
    start_seconds: float,
    env: Mapping[str, str] | None,
    call_times: CallTimes,
) -> _Incarnation:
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
        try:
            link = await socket_link(ours)
        except Exception as error:
            raise LaunchError(
                f"{daemon.name} could not be opened: {error!r}" + daemon.note
            ) from error
        return await _open(link, options, daemon, start_seconds, call_times)
    except BaseException:
        ours.close()
        await daemon.stop(0)
        raise


async def _open(
    link: Link,
    options: WorkspaceOptions,
    daemon: ExecutorPeer,
    start_seconds: float,
    call_times: CallTimes,
    connection_options: Mapping[str, Any] | None = None,
    vouched: Vouched | None = None,
) -> _Incarnation:
    connection: Connection | None = None
    try:
        async with asyncio.timeout(start_seconds):
            connection, root = await connect(
                link,
                version=wire_version(),
                want=DAEMON,
                handshake_seconds=start_seconds,
                call_times=call_times,
                **(connection_options or {}),
            )
            host = await root.open(options)
            remote = RemoteExecutor(await host.executor(), vouched=vouched)
            stub: Any = await _workspace_stub(remote)
    except TimeoutError as error:
        if connection is not None:
            await connection.aclose()
        raise LaunchError(
            f"{daemon.name} did not answer within {start_seconds:g} seconds" + daemon.note
        ) from error
    except RemoteError as error:
        if connection is not None:
            await connection.aclose()
        if error.code == "version_mismatch":
            raise LaunchError(
                f"{daemon.name} is another build: {error.message}" + daemon.note
            ) from error
        raise LaunchError(
            f"{daemon.name} could not open {options.root}: {error.message}" + daemon.note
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
        raise LaunchError(f"{daemon.name} could not be opened: {error!r}" + daemon.note) from error
    return _Incarnation(daemon=daemon, connection=connection, host=host, remote=remote, stub=stub)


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


async def attach(
    open_executor: Callable[[], Awaitable[tuple[Link, ExecutorPeer]]],
    options: WorkspaceOptions,
    *,
    vouched: Vouched | None = None,
    start_seconds: float = START_SECONDS,
    restart_limit: int = RESTART_LIMIT,
    restart_window: float = RESTART_WINDOW_SECONDS,
    connection_options: Mapping[str, Any] | None = None,
) -> LocalProcessWorkspace:
    """Open the workspace `options` describe in an executor reached another way.

    `open_executor` gives a link to a ``tau-exec`` serving the daemon
    interface, and the peer that stands for it. It is called again, as a
    dead daemon is started again, when the executor is found to have ended;
    whatever it raises is a `LaunchError` to the caller, and counts against
    the restart limit when it is starting another. `vouched` is what the
    host knows of the workspace, which it reports in place of what the
    executor says (`Vouched`). `connection_options` are passed to the
    connection, for the caps an executor the host does not trust is held
    to (``max_stream_bytes``, ``call_rate``, ``max_inbound_calls``).
    """
    call_times = CallTimes()

    async def start() -> _Incarnation:
        try:
            link, peer = await open_executor()
        except LaunchError:
            raise
        except Exception as error:
            raise LaunchError(f"the executor could not be reached: {error!r}") from error
        try:
            return await _open(
                link, options, peer, start_seconds, call_times, connection_options, vouched
            )
        except BaseException:
            with contextlib.suppress(Exception):
                await link.close()
            await _stop_quietly(peer, 0)
            raise

    return LocalProcessWorkspace(
        await start(),
        relaunch=start,
        restart_limit=restart_limit,
        restart_window=restart_window,
        call_times=call_times,
        vouched=vouched,
    )


__all__ = [
    "CLOSE_SECONDS",
    "DAEMON_COMMAND",
    "EXIT_SECONDS",
    "ExecutorPeer",
    "LOG_BYTES",
    "RESTART_LIMIT",
    "RESTART_WINDOW_SECONDS",
    "START_SECONDS",
    "ExecutorProcessGone",
    "LaunchError",
    "LocalProcessExecutor",
    "LocalProcessWorkspace",
    "RemoteExtensions",
    "RestartListener",
    "WorkspaceRestart",
    "attach",
    "launch_local_process",
]
