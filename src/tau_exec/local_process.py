"""Commands on this machine: the shell they run under and how they are stopped.

`LocalWorkspace.exec` starts a subprocess and hands back a `LocalProcess`, which
copies the command's output to a sink, enforces its timeout, and can kill the
whole process tree. This is the `bash` tool's process handling, behind the
`Workspace` interface.

The sink receives the bytes as they were read from the pipe, so a chunk can end
in the middle of a UTF-8 character. A caller that wants text decodes the stream
incrementally (`codecs.getincrementaldecoder`), not chunk by chunk.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
from collections.abc import Callable, Coroutine, Generator
from pathlib import Path
from time import monotonic
from types import TracebackType
from typing import Any

from tau_exec.workspace import ExecSpec, ExecStatus, KillHow, Sink

READ_CHUNK_BYTES = 64 * 1024
#: Chunks read from the command and not yet taken by the sink. When this many
#: are waiting the command's output is left in the pipe, which slows the command
#: down rather than this process's memory up.
BUFFERED_CHUNKS = 16
#: Seconds the output may stay open after a kill before it is cut off. A killed
#: process tree closes its end of the pipe at once; only a process that left the
#: tree, and so survived the kill, can hold it open longer.
KILL_GRACE_SECONDS = 0.5
#: How often a contained command is looked at to see whether it has exited.
EXIT_POLL_SECONDS = 0.02


def resolve_posix_shell() -> tuple[str | None, bool]:
    """Return the shell commands run under on POSIX and whether it is bash.

    The `bash` tool is named and described as bash, so models write bashisms
    such as `${PIPESTATUS[0]}` or `[[ ... ]]`. `create_subprocess_shell`
    defaults to `/bin/sh`, which is dash on Debian-family systems and rejects
    them. Bash is therefore resolved from `PATH`; only when it is absent does a
    command fall back to the system shell (`None` lets Python choose it, usually
    `/bin/sh`), and the tool says so in its description.
    """
    bash = shutil.which("bash")
    if bash is not None:
        return bash, True
    return None, False


def resolve_shell() -> tuple[str | None, bool]:
    """Return the shell commands run under on this platform and whether it is bash."""
    if os.name == "posix":
        return resolve_posix_shell()
    # Windows runs `cmd.exe`, which is not bash. How a tool words its
    # description there is the tool's business.
    return None, False


async def start_process(
    spec: ExecSpec,
    *,
    cwd: Path,
    shell: str | None,
    split: bool = False,
    scratch: Path | None = None,
) -> asyncio.subprocess.Process:
    """Start `spec` with its output merged into one pipe, or in two when `split`.

    Standard input is disconnected unless the spec supplies some, which keeps an
    interactive program from competing with the frontend for terminal input. On
    POSIX the command is started in a new session, so that it and everything it
    starts form one process group that can be killed together. `scratch` is the
    command's ``TMPDIR``, when `spec.scratch` asked for one.
    """
    stdin = asyncio.subprocess.DEVNULL if spec.stdin is None else asyncio.subprocess.PIPE
    stderr = asyncio.subprocess.PIPE if split else asyncio.subprocess.STDOUT
    env = command_env(spec, scratch)
    if spec.argv is not None:
        if os.name == "posix":
            return await asyncio.create_subprocess_exec(
                *spec.argv,
                cwd=cwd,
                env=env,
                stdin=stdin,
                stdout=asyncio.subprocess.PIPE,
                stderr=stderr,
                start_new_session=True,
            )
        return await asyncio.create_subprocess_exec(
            *spec.argv,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr,
        )
    assert spec.command is not None
    if os.name == "posix":
        return await asyncio.create_subprocess_shell(
            spec.command,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
            executable=shell,
        )
    return await asyncio.create_subprocess_shell(
        spec.command,
        cwd=cwd,
        env=env,
        stdin=stdin,
        stdout=asyncio.subprocess.PIPE,
        stderr=stderr,
    )


def command_env(spec: ExecSpec, scratch: Path | None = None) -> dict[str, str] | None:
    """The environment `spec` runs in, or None for this process's own.

    This process's environment, with `scratch` as ``TMPDIR``, without the
    names in `spec.unset`, and with `spec.env` over it all.
    """
    if spec.env is None and not spec.unset and scratch is None:
        return None
    base = dict(os.environ)
    if scratch is not None:
        base["TMPDIR"] = str(scratch)
    for name in spec.unset:
        base.pop(name, None)
    base.update(spec.env or {})
    return base


class LocalProcess:
    """A running subprocess whose output is being copied to a sink.

    A task of its own follows the command from start to exit, so the output
    keeps flowing and the timeout keeps counting whether or not anyone is
    awaiting `wait`.

    The timeout bounds the command: its exit, the end of its output, and the
    writing of its standard input. Output is read from the pipe by one task and
    handed to the sink by another, so a sink that is slow to take a chunk delays
    `wait` but does not make a command that finished in time look as if it had
    not. That holds only while the chunks waiting for the sink fit the buffer
    (`BUFFERED_CHUNKS` of `READ_CHUNK_BYTES`). Past that the pipe is no longer
    read, the command blocks on its own output, and a slow sink can push it
    over its timeout.

    After a kill, by the timeout or by a caller, the call ends within about two
    periods of `KILL_GRACE_SECONDS`: one for output still in the pipe, one for
    the sink to take what was read. Output not delivered by then is dropped.

    The sink is ended exactly once, however the command ends: with an error if
    the sink itself failed or the follower was stopped by anything else, and
    without one otherwise, a timeout or a kill included (the status reports
    those). Given a `stderr` sink, the process was started with standard error
    in a pipe of its own, which is read and delivered there in the same way;
    both sinks are ended, with the same error.

    A `contained` spec has its process group killed as soon as the command
    exits, and its output is then given `KILL_GRACE_SECONDS` as after a kill.
    The status does not count that as a kill: the command ended by itself.
    `scratch` is a directory removed when the command is over.
    """

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        spec: ExecSpec,
        output: Sink[bytes],
        *,
        stderr: Sink[bytes] | None = None,
        scratch: Path | None = None,
        on_done: Callable[[LocalProcess], object],
    ) -> None:
        self._process = process
        self._started = monotonic()
        self._timed_out = False
        self._killed = False
        self._kill_asked = asyncio.Event()
        self._kill_asked_at: float | None = None
        # When a contained command's group was killed at its exit.
        self._swept_at: float | None = None
        self._scratch = scratch
        # True once nothing of the command is left to signal: it has been
        # reaped and its output has ended or been cut off.
        self._output_over = False
        self._on_done = on_done
        self._finished = asyncio.create_task(self._follow(spec, output, stderr))
        # A failure is the business of whoever calls `wait`. Where nobody does,
        # looking at it here keeps asyncio from logging it as never retrieved.
        self._finished.add_done_callback(_retrieve_exception)

    def wait(self) -> Coroutine[Any, Any, ExecStatus]:
        return _Waiting(self._wait(), on_cancel_before_start=self._abandon)

    async def _wait(self) -> ExecStatus:
        try:
            return await asyncio.shield(self._finished)
        except asyncio.CancelledError:
            self._abandon()
            raise

    def _abandon(self) -> None:
        # The caller gave up on the command, so the command goes too. The
        # follower still collects what was printed and ends the sink. Whatever
        # goes wrong here, the caller's cancellation is what it must see.
        with contextlib.suppress(Exception):
            self._signal("kill")

    async def kill(self, *, how: KillHow = "kill") -> None:
        self._signal(how)

    async def stop(self) -> None:
        """Kill the command and wait until it has been cleaned up."""
        self._signal("kill")
        await asyncio.gather(self._finished, return_exceptions=True)

    async def _follow(
        self, spec: ExecSpec, output: Sink[bytes], stderr: Sink[bytes] | None
    ) -> ExecStatus:
        streams = [(self._process.stdout, output)]
        if stderr is not None:
            streams.append((self._process.stderr, stderr))
        queues: list[asyncio.Queue[bytes]] = [
            asyncio.Queue(maxsize=BUFFERED_CHUNKS) for _ in streams
        ]
        readers = [_read(pipe, chunks) for (pipe, _), chunks in zip(streams, queues, strict=True)]
        reading = asyncio.create_task(_together(*readers))
        pumps = [
            _pump(chunks, reading, sink) for (_, sink), chunks in zip(streams, queues, strict=True)
        ]
        pumping = asyncio.create_task(_together(*pumps))
        feeding = asyncio.create_task(self._feed(spec.stdin))
        exiting = asyncio.create_task(self._process.wait())
        kill_asked = asyncio.create_task(self._kill_asked.wait())
        # Only a contained command needs to know of its exit before its output
        # has ended: `exiting` waits for both.
        exited = asyncio.create_task(self._exited() if spec.contained else _forever())
        tasks = (reading, pumping, feeding, exiting, kill_asked, exited)
        failure: BaseException | None = None
        try:
            await self._until_over(
                spec.timeout, reading, exiting, pumping, feeding, kill_asked, exited
            )
            if spec.contained and self._swept_at is None and self._kill_asked_at is None:
                # Exited, its output ended with it, before the exit was seen:
                # what it left in the background with its output elsewhere is
                # still to go. Swept or killed already, the group is not
                # signalled again: by now it may have no member left.
                self._sweep()
            if not reading.done():
                # Killed or contained, and still something holds the pipe: a
                # process that left the command's group. Its output is not
                # waited for.
                reading.cancel()
                await asyncio.gather(reading, return_exceptions=True)
                self._close_transport()
            self._output_over = True
            feeding.cancel()
            await asyncio.gather(feeding, return_exceptions=True)
            await self._until_drained(pumping, kill_asked)
        except BaseException as error:
            failure = error
            raise
        finally:
            if failure is not None:
                # Nothing here may keep the rest of the cleanup from running.
                with contextlib.suppress(Exception):
                    self._signal("kill")
                with contextlib.suppress(Exception):
                    self._close_transport()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if self._scratch is not None:
                    await asyncio.to_thread(shutil.rmtree, self._scratch, True)
            finally:
                try:
                    await _end_all([sink for _, sink in streams], failure)
                finally:
                    self._on_done(self)
        return ExecStatus(
            exit_code=self._process.returncode,
            timed_out=self._timed_out,
            killed=self._killed,
            duration_seconds=monotonic() - self._started,
        )

    async def _until_drained(
        self, pumping: asyncio.Task[None], kill_asked: asyncio.Task[bool]
    ) -> None:
        """Return when the sink has taken what was read, or will not in time.

        The timeout does not count here: this is the sink taking what the
        command printed, and how long that takes is the sink's affair. A kill
        is different. Whoever asked for one wants the call over, so from then
        the sink has `KILL_GRACE_SECONDS` to take what is left; after that the
        chunks still waiting are dropped. A failure of the sink is raised.
        """
        draining_since = monotonic()
        while not pumping.done():
            if self._kill_asked_at is None:
                await asyncio.wait({pumping, kill_asked}, return_when=asyncio.FIRST_COMPLETED)
                continue
            since = max(self._kill_asked_at, draining_since)
            remaining = since + KILL_GRACE_SECONDS - monotonic()
            if remaining > 0:
                await asyncio.wait({pumping}, timeout=remaining)
            if not pumping.done():
                pumping.cancel()
                await asyncio.gather(pumping, return_exceptions=True)
                return
        pumping.result()

    async def _until_over(
        self,
        timeout: float | None,
        reading: asyncio.Task[None],
        exiting: asyncio.Task[int],
        pumping: asyncio.Task[None],
        feeding: asyncio.Task[None],
        kill_asked: asyncio.Task[bool],
        exited: asyncio.Task[None],
    ) -> None:
        """Return when the command has exited and its output has ended.

        A command is not over while something it started still holds the pipe,
        so the timeout covers the output as well as the process. Once a kill
        has been asked for, by the timeout or by a caller, the output gets
        `KILL_GRACE_SECONDS` more and is then given up on. A contained command
        that exits by itself has its group swept, and from then the grace alone
        bounds its output: it ended in time, so the timeout no longer applies.
        A failure of the sink, or of anything else here, is raised at once.
        """
        while not (reading.done() and exiting.done()):
            if exited.done() and self._swept_at is None and self._kill_asked_at is None:
                self._sweep()
                self._swept_at = monotonic()
            # Which deadline is waited for is decided here, so that a wait that
            # wakes a little early cannot turn the one into the other.
            gives_up = True
            deadline: float | None
            if self._kill_asked_at is not None:
                deadline = self._kill_asked_at + KILL_GRACE_SECONDS
            elif self._swept_at is not None:
                deadline = self._swept_at + KILL_GRACE_SECONDS
            elif timeout is not None:
                deadline, gives_up = self._started + timeout, False
            else:
                deadline = None
            remaining = None if deadline is None else deadline - monotonic()
            watched = {reading, exiting, pumping, feeding, kill_asked, exited}
            waiting = {task for task in watched if not task.done()}
            done: set[asyncio.Task[Any]] = set()
            if remaining is None or remaining > 0:
                done, _pending = await asyncio.wait(
                    waiting, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                )
            for task in done:
                task.result()
            if done:
                continue
            if gives_up:
                return
            if self._kill_asked_at is not None:
                # A caller's kill landed as the timeout ran out: it is a kill,
                # and its grace is waited for on the next pass.
                continue
            self._timed_out = True
            self._signal("kill")

    async def _exited(self) -> None:
        """Return once the command itself has exited, whatever holds its output.

        `asyncio.subprocess.Process.wait` returns only when the pipes have
        closed too, and asyncio offers no other notice, so this looks.
        """
        while self._process.returncode is None:
            await asyncio.sleep(EXIT_POLL_SECONDS)

    def _sweep(self) -> None:
        """Kill what is left of a contained command's process group.

        Not a kill of the command, which has exited: the status does not say
        it was killed. The command has been reaped by now, so its number is
        free. The group keeps it for as long as the group has a member, which
        is the case this is for. A group with no member left is the window
        `_signal` names: the number may have been given out again between the
        reaping and this signal, and that cannot be told apart from here. It is
        signalled once, at the first sight of the exit, to keep that window
        short.
        """
        if os.name != "posix":
            return
        killpg = getattr(os, "killpg")  # noqa: B009
        with contextlib.suppress(ProcessLookupError, PermissionError):
            killpg(self._process.pid, getattr(signal, "SIGKILL"))  # noqa: B009

    async def _feed(self, data: bytes | None) -> None:
        stream = self._process.stdin
        if data is None or stream is None:
            return
        try:
            stream.write(data)
            await stream.drain()
            stream.close()
            await stream.wait_closed()
        except (BrokenPipeError, ConnectionResetError):
            # The command exited without reading all of its input.
            return

    def _close_transport(self) -> None:
        """Let go of the pipes, whoever else still holds their other ends.

        `asyncio.subprocess.Process` has no public way to close a pipe that a
        surviving process keeps open, so this reaches for its transport.
        """
        transport = getattr(self._process, "_transport", None)
        if transport is not None:
            transport.close()

    def _signal(self, how: KillHow) -> None:
        """Signal the command's whole process tree, unless it is already over."""
        if self._finished.done():
            return
        if how == "kill" and self._kill_asked_at is None:
            # Whether or not anything is left to signal, the follower stops
            # waiting for output that a process outside the tree holds open.
            self._kill_asked_at = monotonic()
            self._kill_asked.set()
        if self._process.returncode is not None and self._output_over:
            # Reaped, and nothing holds its output: the command and its group
            # are gone, and by now their number may belong to someone else.
            return
        if os.name == "posix":
            # The group is signalled even when the command itself has exited:
            # something it started may be all that still holds the output open.
            # A group keeps its number for as long as it has a member, so this
            # reaches a stranger only if every member is gone, the number has
            # been given out again, and the output is held open by a process
            # that left the group. That case cannot be told apart from here.
            # `getattr` keeps mypy happy on the Windows stubs.
            killpg = getattr(os, "killpg")  # noqa: B009
            number = getattr(signal, "SIGKILL" if how == "kill" else "SIGTERM")
            try:
                killpg(self._process.pid, number)
            except (ProcessLookupError, PermissionError):
                # Gone already, or not ours to signal: a child that changed
                # user (`sudo`), or on macOS a group with only zombies left.
                # The follower gives up on the output after the grace.
                return
        else:
            # No process groups here: only the direct subprocess is stopped.
            if self._process.returncode is not None:
                return
            try:
                if how == "kill":
                    self._process.kill()
                else:
                    self._process.terminate()
            except (ProcessLookupError, PermissionError):
                return
        self._killed = True


async def _read(stream: asyncio.StreamReader | None, chunks: asyncio.Queue[bytes]) -> None:
    assert stream is not None
    while chunk := await stream.read(READ_CHUNK_BYTES):
        await chunks.put(chunk)


async def _together(*steps: Coroutine[Any, Any, None]) -> None:
    """Run `steps` at once until all are done; the first to fail stops the rest."""
    tasks = [asyncio.create_task(step) for step in steps]
    try:
        pending: set[asyncio.Task[None]] = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
            for task in done:
                task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _forever() -> None:
    await asyncio.Event().wait()


async def _pump(
    chunks: asyncio.Queue[bytes], reading: asyncio.Task[None], output: Sink[bytes]
) -> None:
    """Hand the sink every chunk read, until the reader is done and none is left."""
    while True:
        if not chunks.empty():
            await output.put(chunks.get_nowait())
            continue
        if reading.done():
            return
        arriving = asyncio.ensure_future(chunks.get())
        try:
            await asyncio.wait({arriving, reading}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            arriving.cancel()
            raise
        if arriving.done():
            await output.put(arriving.result())
        else:
            arriving.cancel()


async def _end(output: Sink[bytes], failure: BaseException | None) -> None:
    if failure is None:
        await output.end()
        return
    try:
        await output.end(error=str(failure) or type(failure).__name__)
    except Exception:
        # The failure being reported is the one the caller should see.
        return


async def _end_all(sinks: list[Sink[bytes]], failure: BaseException | None) -> None:
    """End every sink, even when ending one fails or is cancelled; the first such
    failure is raised after."""
    raised: BaseException | None = None
    for sink in sinks:
        try:
            await _end(sink, failure)
        except BaseException as error:
            raised = raised or error
    if raised is not None:
        raise raised


def _retrieve_exception(task: asyncio.Task[ExecStatus]) -> None:
    if not task.cancelled():
        task.exception()


class _Waiting(Coroutine[Any, Any, ExecStatus]):
    """A coroutine that also notices being cancelled before its first step.

    A task cancelled before it has run throws the cancellation into a coroutine
    that has not started, and no ``except`` inside an ``async def`` can see
    that. This wrapper can, and tells the process so.
    """

    def __init__(
        self, inner: Coroutine[Any, Any, ExecStatus], *, on_cancel_before_start: Callable[[], None]
    ) -> None:
        self._inner = inner
        # What a task's repr shows, in place of this wrapper's own name.
        self.__name__ = "wait"
        self.__qualname__ = "LocalProcess.wait"
        self._started = False
        self._on_cancel_before_start = on_cancel_before_start

    def send(self, value: Any) -> Any:
        self._started = True
        return self._inner.send(value)

    def throw(
        self,
        typ: type[BaseException] | BaseException,
        val: BaseException | object = None,
        tb: TracebackType | None = None,
    ) -> Any:
        cancelled = isinstance(typ, asyncio.CancelledError) or (
            isinstance(typ, type) and issubclass(typ, asyncio.CancelledError)
        )
        if cancelled and not self._started:
            self._on_cancel_before_start()
        self._started = True
        if isinstance(typ, BaseException):
            return self._inner.throw(typ)
        return self._inner.throw(typ, val, tb)

    def close(self) -> None:
        self._inner.close()

    def __await__(self) -> Generator[Any, Any, ExecStatus]:
        return self

    def __iter__(self) -> _Waiting:
        return self

    def __next__(self) -> Any:
        return self.send(None)


__all__ = [
    "BUFFERED_CHUNKS",
    "EXIT_POLL_SECONDS",
    "KILL_GRACE_SECONDS",
    "READ_CHUNK_BYTES",
    "LocalProcess",
    "command_env",
    "resolve_posix_shell",
    "resolve_shell",
    "start_process",
]
