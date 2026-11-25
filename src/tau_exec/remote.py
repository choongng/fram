"""A workspace on the far side of a connection.

`WorkspaceServer` answers the calls of the `Workspace` interface by running
them on a workspace it was given. `RemoteWorkspace` is the other end: a
`Workspace` whose every method is a call over a `tau_wire` connection. A
caller cannot tell it from the workspace behind it, which the conformance
suite checks.

This module is the only part of `tau_exec` that needs `tau_wire`, and
`tau_exec` does not import it unasked.

Not a sandbox
-------------

A `WorkspaceServer` does for its peer whatever the workspace behind it does
for anyone: it reads and writes any path that workspace will, and runs any
command. It does not confine paths to the workspace root, and it could not
do so soundly: a path checked and then opened can be made to lead elsewhere
in between, by a symbolic link. Whoever is given the capability is trusted
with everything the serving process can reach. What limits that is where the
server runs, which is meant to be inside the container or machine that is the
boundary, and who is handed the capability.

Errors
------

An exception a workspace is documented to raise travels as an error reply
that names its type, and is raised again as that type on the calling side:

- `FileNotFoundError` as ``not_found``, `PermissionError` as ``denied``;
- `ValueError` and `ToolInputError` as ``bad_arguments``;
- every other one listed in `TRAVELLING_ERRORS` as ``failed``.

The message travels whole. An `OSError` keeps its ``errno``, ``strerror``
and ``filename``, so that the caller's `except` clauses and its tests of
``errno`` work as they do on a local workspace. Anything else a call raised
arrives as `tau_wire.RemoteError` with the code ``failed``. How much it says
is up to the connection of the side that raised it (`redact_errors`): what
it said, with the name of its type beside it, from a side that serves an
executor, and the name alone from one that lends a workspace of its own.

Paths
-----

A file name is bytes to the system, and need not be UTF-8. Python carries
such a name in a `str` with surrogate escapes, which is not text the wire
will send. So every path, `WsPath` and the path parameters alike, travels as
bytes, UTF-8 with the escapes turned back into the bytes they stand for, and
arrives as the same `str`. Glob patterns, command lines, arguments and
environment values are text, and one that is not UTF-8 is refused before it
is sent.

Sizes
-----

A call and its reply are one frame each, so one call moves less than the
connection's frame bound. `RemoteWorkspace.read_file` and `read_files` stay
under it by asking for a large read in pieces. The pieces are separate
reads, so `read_file` looks at the file's size, modification time and
`FileStat.revision` before the first and after each: if any changed it
starts again, and after `READ_ATTEMPTS` tries it raises `OSError` rather than
return a file part old and part new. (`read_files` reports such a file as it
does any it could not read, with None.) The revision is what sees a file
replaced by one of the same size and time, as `cp -p` and rsync leave it. A
workspace that gives no revision is watched by size and time alone.
`write_file` with more data than a frame holds is refused before it is sent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from typing import cast

from tau_exec.errors import ToolInputError
from tau_exec.stream_end import stream_end
from tau_exec.workspace import (
    EditResult,
    ExecSpec,
    ExecStatus,
    FileChunk,
    FileStat,
    ForkedWorkspace,
    ForkKind,
    ForkUnavailableError,
    Job,
    JobInfo,
    JobSpec,
    JobsUnavailableError,
    KillHow,
    OutputStreamError,
    Process,
    Sink,
    TextEdit,
    Workspace,
    WorkspaceClosedError,
    WorkspaceInfo,
    WsPath,
)
from tau_wire import (
    InterfaceSpec,
    RemoteError,
    WireError,
    declare_sink_type,
    declare_wire_form,
    interface,
    source_version,
)

PIECE_BYTES = 4 * 1024 * 1024
"""The most one read asks for in a single call."""

READ_ATTEMPTS = 4
"""How many times a read in pieces is tried on a file that keeps changing."""

OUTPUT_ITEM_BYTES = 64 * 1024
"""The most command output sent as one stream item."""

TRAVELLING_ERRORS: tuple[type[Exception], ...] = (
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
    ConnectionError,
    OSError,
    UnicodeDecodeError,
    ToolInputError,
    ValueError,
    WorkspaceClosedError,
    OutputStreamError,
)
"""The exception types that keep their type across a connection."""

_travelling: dict[str, type[Exception]] = {cls.__name__: cls for cls in TRAVELLING_ERRORS}
_codes: list[tuple[type[Exception], str]] = [
    (FileNotFoundError, "not_found"),
    (PermissionError, "denied"),
    (UnicodeError, "failed"),
    (ValueError, "bad_arguments"),
]


def travels(cls: type[Exception], code: str = "failed") -> None:
    """Let another exception type keep its type across a connection."""
    _travelling[cls.__name__] = cls
    if code != "failed":
        _codes.insert(0, (cls, code))


def error_reply(error: Exception) -> RemoteError | None:
    """The error reply for an exception a served method raised."""
    for cls in type(error).__mro__:
        if _travelling.get(cls.__name__) is cls:
            break
    else:
        return None
    data: dict[str, object] = {"type": cls.__name__}
    if isinstance(error, UnicodeDecodeError):
        data.update(encoding=error.encoding, start=error.start, end=error.end, reason=error.reason)
    if isinstance(error, OSError) and type(error.errno) is int:
        data["errno"] = error.errno
        if isinstance(error.strerror, str):
            data["strerror"] = _text(error.strerror)
        if isinstance(error.filename, str):
            data["filename"] = _path_out(error.filename)
    code = next((code for kind, code in _codes if isinstance(error, kind)), "failed")
    return RemoteError(code, _text(str(error)), data)


def _text(message: str) -> str:
    """`message` as text the wire will carry: a name that is not UTF-8 is spelled out."""
    return message.encode("utf-8", "backslashreplace").decode("utf-8")


def _path_out(path: str) -> bytes:
    return path.encode("utf-8", "surrogateescape")


def _path_in(data: bytes) -> str:
    return data.decode("utf-8", "surrogateescape")


def error_raised(error: RemoteError) -> BaseException | None:
    """The exception a caller should see for an error reply, if it names one."""
    data = error.data
    if not isinstance(data, dict):
        return None
    name = data.get("type")
    cls = _travelling.get(name) if isinstance(name, str) else None
    if cls is None:
        return None
    if cls is UnicodeDecodeError:
        encoding, reason = data.get("encoding"), data.get("reason")
        start, end = data.get("start"), data.get("end")
        if (
            isinstance(encoding, str)
            and isinstance(reason, str)
            and type(start) is int
            and type(end) is int
            and 0 <= start <= end
        ):
            return UnicodeDecodeError(encoding, b"", start, end, reason)
        return UnicodeDecodeError("utf-8", b"", 0, 1, error.message)
    errno, strerror, filename = data.get("errno"), data.get("strerror"), data.get("filename")
    if issubclass(cls, OSError) and type(errno) is int and isinstance(strerror, str):
        # Built as the system builds them, so `errno` and `filename` are there.
        with suppress(Exception):
            if isinstance(filename, bytes):
                return cls(errno, strerror, _path_in(filename))
            return cls(errno, strerror)
    return cls(error.message)


declare_sink_type(Sink)
# The same on every host, whatever its file system encoding is.
declare_wire_form(WsPath, bytes, encode=_path_out, decode=_path_in)

PROCESS: InterfaceSpec[Process] = interface(
    Process, methods=("wait", "kill"), to_error=error_reply, from_error=error_raised
)
WORKSPACE: InterfaceSpec[Workspace] = interface(
    Workspace,
    methods=(
        "info",
        "stat",
        "read_file",
        "read_files",
        "write_file",
        "edit_file",
        "list_dir",
        "glob",
        "which",
        "exec",
        "aclose",
    ),
    to_error=error_reply,
    from_error=error_raised,
    parameter_types={"path": WsPath, "paths": Sequence[WsPath], "root": WsPath | None},
)


# Worked out when this module is imported, so that a build with no sources to
# hash fails when it starts and not at its first connection.
WIRE_VERSION = source_version("tau_wire", "tau_exec")


def wire_version() -> str:
    """The version both ends of a connection must share: a hash of their sources."""
    return WIRE_VERSION


# -- the serving side ---------------------------------------------------------


class _PiecewiseSink:
    """Feeds a sink in items small enough to travel."""

    def __init__(self, output: Sink[bytes]) -> None:
        self._output = output

    async def put(self, item: bytes) -> None:
        if len(item) <= OUTPUT_ITEM_BYTES:
            await self._output.put(item)
            return
        for start in range(0, len(item), OUTPUT_ITEM_BYTES):
            await self._output.put(item[start : start + OUTPUT_ITEM_BYTES])

    async def end(self, error: str | None = None) -> None:
        await self._output.end(error)


class ProcessServer:
    """Answers for one command. Closing it stops the command."""

    def __init__(self, process: Process, on_done: Callable[[ProcessServer], object]) -> None:
        self.process = process
        self._on_done = on_done

    async def wait(self) -> ExecStatus:
        try:
            return await self.process.wait()
        finally:
            # Waited for, cancelled or failed: the command is over either way.
            self._on_done(self)

    async def kill(self, how: KillHow = "kill") -> None:
        await self.process.kill(how=how)

    async def aclose(self) -> None:
        """Runs when the caller lets go of the command, or its connection ends."""
        with suppress(Exception):
            await self.process.kill()
        with suppress(Exception):
            await self.process.wait()
        self._on_done(self)


REVOKED = "this workspace was lent for one call, and the call has ended"


class _Revoked:
    """What a revoked `WorkspaceServer` serves: every method refuses."""

    def __getattr__(self, name: str) -> Callable[..., Awaitable[object]]:
        async def refuse(*args: object, **options: object) -> object:
            raise PermissionError(REVOKED)

        return refuse


class WorkspaceServer:
    """Serves a workspace to one connection.

    It keeps track of the commands started through it, and stops them when
    the caller closes the workspace or the connection ends. The workspace
    itself is closed with it only when `owned`: by default it belongs to
    whoever made it, and may be serving others.

    It is not a sandbox. The peer can do through it all that `workspace`
    allows, on any path: nothing here confines a path to the root. See the
    module's notes.

    `revoke` takes the workspace back from a peer that still holds the
    capability: every call after it is refused with `PermissionError`.
    """

    def __init__(self, workspace: Workspace, *, owned: bool = False) -> None:
        self.workspace = workspace
        self._owned = owned
        self._processes: set[ProcessServer] = set()
        self._closed = False
        self._revoked = False

    async def revoke(self) -> None:
        """Stop serving: end the commands, and refuse every call from now on."""
        self._revoked = True
        await self.aclose()
        self.workspace = cast(Workspace, _Revoked())

    async def info(self) -> WorkspaceInfo:
        return await self.workspace.info()

    async def stat(self, path: str) -> FileStat | None:
        return await self.workspace.stat(path)

    async def read_file(self, path: str, offset: int = 0, limit: int | None = None) -> FileChunk:
        return await self.workspace.read_file(path, offset=offset, limit=limit)

    async def read_files(
        self, paths: Sequence[str], max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        return await self.workspace.read_files(paths, max_bytes_each=max_bytes_each)

    async def write_file(self, path: str, data: bytes, create_parents: bool = True) -> FileStat:
        return await self.workspace.write_file(path, data, create_parents=create_parents)

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        return await self.workspace.edit_file(path, edits)

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        return await self.workspace.list_dir(path)

    async def glob(
        self, pattern: str, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        return await self.workspace.glob(pattern, root=root, limit=limit)

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return await self.workspace.which(names)

    async def exec(self, spec: ExecSpec, output: Sink[bytes]) -> ProcessServer:
        try:
            self._refuse_when_closed()
            process = await self.workspace.exec(spec, _PiecewiseSink(output))
        except BaseException:
            # Nothing will feed the caller's sink. Its end tells the caller so,
            # and gives the sink back.
            with suppress(Exception):
                await output.end("the command did not start")
            raise
        served = ProcessServer(process, self._processes.discard)
        self._processes.add(served)
        if self._closed:
            # Closed while the command was starting: `aclose` did not see it.
            await served.aclose()
            self._refuse_when_closed()
        return served

    def _refuse_when_closed(self) -> None:
        if self._revoked:
            raise PermissionError(REVOKED)
        if self._closed:
            raise WorkspaceClosedError("the workspace is closed")

    async def aclose(self) -> None:
        self._closed = True
        await asyncio.gather(*(process.aclose() for process in list(self._processes)))
        if self._owned:
            self._owned = False
            await self.workspace.aclose()


# -- the calling side ---------------------------------------------------------


def _state(stat: FileStat) -> tuple[int, int, str | None]:
    """What changes when a file does, as far as its workspace can tell."""
    return stat.size, stat.mtime_ns, stat.revision


class _Relay:
    """Stands between the connection and a caller's output sink.

    It holds the stream back until `exec` has returned, drops it when `exec`
    failed, and remembers the error of a `put` the caller's sink refused, so
    that `RemoteProcess.wait` can raise it as a local workspace's does.
    """

    def __init__(self, output: Sink[bytes]) -> None:
        self._output = output
        self._settled = asyncio.Event()
        self._dropped = False
        self.failure: Exception | None = None
        self.ended = asyncio.Event()
        self.on_failure: Callable[[], object] | None = None
        self.on_end: Callable[[], object] | None = None

    def start(self) -> None:
        self._settled.set()

    def drop(self) -> None:
        self._dropped = True
        self._settled.set()

    async def put(self, item: bytes) -> None:
        await self._settled.wait()
        if self._dropped:
            return
        try:
            await self._output.put(item)
        except Exception as error:
            self.failure = error
            if self.on_failure is not None:
                await _settle(self.on_failure())
            raise

    async def end(self, error: str | None = None) -> None:
        await self._settled.wait()
        try:
            if not self._dropped:
                await self._output.end(error)
        finally:
            self.ended.set()
            if self.on_end is not None:
                self.on_end()


async def _settle(result: object) -> None:
    if asyncio.iscoroutine(result):
        with suppress(Exception):
            await result


class RemoteProcess:
    """A command running in a remote workspace."""

    def __init__(self, process: Process, relay: _Relay) -> None:
        self._process = process
        self._relay = relay
        self._status: ExecStatus | None = None
        self._killed = asyncio.Event()

    async def wait(self) -> ExecStatus:
        if self._status is None:
            # Cancelling this cancels the call, which stops the command.
            self._status = await self._process.wait()
        # The status can overtake the last of the output on its way to the
        # sink. After a kill, what has not come in a moment is not waited for.
        await stream_end([self._relay.ended], self._killed)
        if self._relay.failure is not None:
            raise self._relay.failure
        return self._status

    async def kill(self, *, how: KillHow = "kill") -> None:
        self._killed.set()
        await self._process.kill(how=how)


class RemoteWorkspace:
    """A `Workspace` served over a connection.

    `stub` is the capability, as `tau_wire` handed it over. Whoever serves it
    has not confined it: see the module's notes. Closing the
    workspace stops the commands started through it and gives the capability
    back; it does not end the connection, which whoever opened it closes.
    """

    def __init__(self, stub: Workspace, *, piece_bytes: int = PIECE_BYTES) -> None:
        self._stub = stub
        self._piece_bytes = piece_bytes
        self._running: set[RemoteProcess] = set()
        self._closed = False

    @property
    def stub(self) -> Workspace:
        """The capability itself, to pass back to the side that serves it."""
        return self._stub

    async def info(self) -> WorkspaceInfo:
        info = await self._stub.info()
        # Jobs and forks do not cross the wire yet, so this workspace offers neither.
        carried = (name for name in info.features if name != "jobs" and name[:5] != "fork:")
        return replace(info, features=frozenset(carried))

    async def stat(self, path: str) -> FileStat | None:
        return await self._stub.stat(path)

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> FileChunk:
        piece = self._piece_bytes
        if limit is not None and limit <= piece:
            return await self._stub.read_file(path, offset=offset, limit=limit)
        # Most files fit one piece, and one read is whole as a local read is.
        first = await self._stub.read_file(path, offset=offset, limit=piece)
        if first.eof or not first.data:
            return first
        for _ in range(READ_ATTEMPTS):
            chunk = await self._read_in_pieces(path, offset, limit)
            if chunk is not None:
                return chunk
        raise OSError(
            f"{path} changed each of the {READ_ATTEMPTS} times it was read; "
            "it is too large to read in one piece, and is being written to"
        )

    async def _read_in_pieces(self, path: str, offset: int, limit: int | None) -> FileChunk | None:
        """Read across several calls, or return None if the file changed meanwhile."""
        piece = self._piece_bytes
        before = await self._stub.stat(path)
        if before is None:
            # Gone, or never a file: the read says which, in its own words.
            await self._stub.read_file(path, offset=offset, limit=0)
            return None
        parts: list[bytes] = []
        read = 0
        while True:
            want = piece if limit is None else min(piece, limit - read)
            chunk = await self._stub.read_file(path, offset=offset + read, limit=want)
            after = await self._stub.stat(path)
            if after is None or _state(after) != _state(before):
                return None
            parts.append(chunk.data)
            read += len(chunk.data)
            if chunk.eof or not chunk.data or (limit is not None and read >= limit):
                return FileChunk(b"".join(parts), offset, chunk.total_size, chunk.eof)

    async def read_files(
        self, paths: Sequence[str], *, max_bytes_each: int
    ) -> Sequence[FileChunk | None]:
        if max_bytes_each < 0:
            raise ValueError("max_bytes_each must not be negative")
        paths = list(paths)
        if max_bytes_each > self._piece_bytes:
            return [await self._read_or_none(path, max_bytes_each) for path in paths]
        together = max(1, self._piece_bytes // max(1, max_bytes_each))
        chunks: list[FileChunk | None] = []
        for start in range(0, len(paths), together):
            batch = paths[start : start + together]
            chunks.extend(await self._stub.read_files(batch, max_bytes_each=max_bytes_each))
        return chunks

    async def _read_or_none(self, path: str, limit: int) -> FileChunk | None:
        try:
            return await self.read_file(path, limit=limit)
        except OSError:
            return None

    async def write_file(self, path: str, data: bytes, *, create_parents: bool = True) -> FileStat:
        return await self._stub.write_file(path, data, create_parents=create_parents)

    async def edit_file(self, path: str, edits: Sequence[TextEdit]) -> EditResult:
        return await self._stub.edit_file(path, edits)

    async def list_dir(self, path: str) -> Sequence[FileStat]:
        return await self._stub.list_dir(path)

    async def glob(
        self, pattern: str, *, root: str | None = None, limit: int = 10_000
    ) -> Sequence[WsPath]:
        return await self._stub.glob(pattern, root=root, limit=limit)

    async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
        return await self._stub.which(names)

    async def exec(self, spec: ExecSpec, output: Sink[bytes]) -> Process:
        if self._closed:
            raise WorkspaceClosedError("the workspace is closed")
        relay = _Relay(output)
        try:
            served = await self._stub.exec(spec, relay)
        except BaseException:
            relay.drop()
            raise
        process = RemoteProcess(served, relay)
        # Held until its output has ended: a caller that drops the process
        # while its command runs has not asked for the command to be stopped.
        self._running.add(process)
        relay.on_end = lambda: self._running.discard(process)
        relay.on_failure = served.kill
        relay.start()
        return process

    async def fork(self, *, kind: ForkKind, label: str) -> ForkedWorkspace:
        raise ForkUnavailableError(f"a remote workspace has no {kind!r} fork yet")

    async def start_job(self, spec: JobSpec) -> Job:
        raise JobsUnavailableError("a remote workspace runs no jobs yet")

    async def list_jobs(self, *, limit: int = 50) -> Sequence[JobInfo]:
        raise JobsUnavailableError("a remote workspace runs no jobs yet")

    async def watch_jobs(self, events: Sink[JobInfo]) -> Process:
        raise JobsUnavailableError("a remote workspace runs no jobs yet")

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        # A workspace whose connection has gone is as closed as it will get.
        with suppress(WireError):
            await self._stub.aclose()


__all__ = [
    "PROCESS",
    "TRAVELLING_ERRORS",
    "WORKSPACE",
    "ProcessServer",
    "RemoteProcess",
    "RemoteWorkspace",
    "WorkspaceServer",
    "error_raised",
    "error_reply",
    "travels",
    "wire_version",
]
