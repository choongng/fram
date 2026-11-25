"""`tau serve`: one session behind a Unix socket, outliving its connections.

Each connection speaks the JSONL of `--mode rpc` (`tau_coding.rpc`), with a
`seq` on every record. Closing a connection cancels nothing: the session and
whatever it is running stay, and another connection can pick them up.

Who may connect is decided three times over, on purpose:

- the default socket lives in a directory only its owner can enter (`0700`)
  and is itself `0600`;
- every connection's peer is asked of the kernel, and a peer running as some
  other user is dropped before a byte of it is read;
- with a token file, the first command of each connection must carry the
  token that was written there.

There is no TCP listener. A client on another machine forwards the socket
over `ssh`.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import secrets
import signal
import socket
import stat
import struct
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import anyio
from anyio.abc import SocketAttribute, SocketStream, TaskStatus
from anyio.streams.buffered import BufferedByteReceiveStream

from tau_coding.branding import BRANDING
from tau_coding.paths import TauPaths
from tau_coding.rpc import (
    DEFAULT_EVENT_RING_SIZE,
    MAX_EVENT_RING_CHARS,
    ClientDropped,
    DetachedDialogs,
    RpcConnection,
    RpcCore,
    RpcSession,
    encode_record,
    parse_command,
)

_LOG = logging.getLogger(__name__)

_MAX_RECORD_BYTES = 16 * 1024 * 1024
# A connection that must authenticate has this long to send its first command.
_AUTH_TIMEOUT_SECONDS = 10.0
# How long a closing connection may take to read what is still queued for it.
_DRAIN_TIMEOUT_SECONDS = 5.0
# How much may wait to be sent to one client, in characters, and in records
# (`serve_session` sets that count from the ring size). Both are room for a
# replay of the whole ring with the events of a run on top: a client that lets
# more pile up is not reading, and is cut off.
_MAX_QUEUED_CHARS = 2 * MAX_EVENT_RING_CHARS
# The longest path a Unix socket address holds, less its terminating NUL.
_MAX_SOCKET_PATH_BYTES = 103 if sys.platform == "darwin" else 107


class ServeError(RuntimeError):
    """`tau serve` cannot start as asked."""


@dataclass(frozen=True, slots=True)
class ServeOptions:
    """How `tau serve` listens.

    `socket_path` defaults to `<Tau home>/serve/<session id>.sock`. With
    `token_file`, a fresh token is written there and each connection must
    present it. With `linger`, the server ends once that many seconds have
    passed with no client connected and no run in progress; without it, it
    runs until it is stopped. `detached_dialogs` says whether an extension
    dialog waits for a controller to come and answer it, or resolves as
    cancelled when there is none.
    """

    socket_path: Path | None = None
    token_file: Path | None = None
    linger: float | None = None
    detached_dialogs: DetachedDialogs = "wait"
    ring_size: int = DEFAULT_EVENT_RING_SIZE


@dataclass(frozen=True, slots=True)
class ServeInfo:
    """Where a running `tau serve` can be reached."""

    socket_path: Path
    token_file: Path | None
    session_id: str | None

    def ready_record(self) -> dict[str, object]:
        """Return the line `tau serve` prints once it accepts connections."""
        return {
            "type": "serve_ready",
            "socket": str(self.socket_path),
            "tokenFile": None if self.token_file is None else str(self.token_file),
            "sessionId": self.session_id,
            "pid": os.getpid(),
        }


def default_socket_path(session_id: str | None) -> Path:
    """Return the socket path used when none is given."""
    return TauPaths().home / "serve" / f"{session_id or f'pid-{os.getpid()}'}.sock"


def prepare_private_dir(directory: Path) -> None:
    """Make sure `directory` exists, is ours, and admits nobody else."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = os.lstat(directory)
    if not stat.S_ISDIR(status.st_mode):
        raise ServeError(f"{directory} is not a directory")
    if status.st_uid != os.geteuid():
        raise ServeError(f"{directory} belongs to another user")
    if stat.S_IMODE(status.st_mode) & 0o077:
        os.chmod(directory, 0o700)


def require_private_parent(path: Path) -> None:
    """Refuse a `path` whose directory somebody else could write to.

    Whoever can write to the directory can replace the socket or the token
    file with one of their own, whatever the mode of the file. So the
    directory must be this user's, and writable by nobody else: not by other
    users, and by its group only if that is the user's private group. The
    sticky bit does not make up for it: `/tmp` is refused.
    """
    directory = path.parent
    try:
        status = os.stat(directory)
    except OSError as exc:
        raise ServeError(f"Cannot use {directory}: {exc.strerror}") from exc
    if not stat.S_ISDIR(status.st_mode):
        raise ServeError(f"{directory} is not a directory")
    if status.st_uid != os.geteuid():
        raise ServeError(
            f"{directory} belongs to another user; {path.name} would not be safe there"
        )
    mode = stat.S_IMODE(status.st_mode)
    if mode & 0o002:
        raise ServeError(
            f"{directory} can be written to by other users; {path.name} would not be safe there"
        )
    if mode & 0o020 and not _is_private_group(status.st_gid):
        raise ServeError(
            f"{directory} can be written to by its group, which other users may be in; "
            f"run `chmod g-w {directory}` or put {path.name} elsewhere"
        )


def _is_private_group(gid: int) -> bool:
    """Whether `gid` is this user's own group, with nobody else in it.

    That is the group a system with user private groups gives each user, and
    under its umask of 002 every directory the user makes is group-writable.
    It is this process's group, it has the user's name, and it lists no
    members. A user whose primary group it is would not be listed; such
    systems give each user a group of their own.
    """
    if gid != os.getgid():
        return False
    try:
        import grp
        import pwd

        group = grp.getgrgid(gid)
        user = pwd.getpwuid(os.geteuid())
    except (ImportError, KeyError):
        return False
    return group.gr_name == user.pw_name and not group.gr_mem


class _Claim:
    """One server's hold on a socket path, and what it made there.

    The hold is a lock on `<socket>.lock`, kept for as long as the server
    lives, so that of two servers started on one path the second is refused,
    and does not take the first one's socket from under it. The system drops
    the lock of a server that died.

    At the end only what this server made is removed: the socket, if the path
    still names the one it bound, and the token file, if it still holds this
    server's token.
    """

    def __init__(self, socket_path: Path) -> None:
        try:
            import fcntl
        except ImportError as exc:
            raise ServeError(
                f"{BRANDING.command_name} serve needs Unix sockets, which this platform lacks"
            ) from exc
        self.socket_path = socket_path
        self._lock_path = socket_path.with_name(socket_path.name + ".lock")
        self._bound: tuple[int, int] | None = None
        while True:
            try:
                descriptor = os.open(
                    self._lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
                )
            except OSError as exc:
                raise ServeError(f"Cannot lock {self._lock_path}: {exc.strerror}") from exc
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                os.close(descriptor)
                raise ServeError(f"Another server is already listening on {socket_path}") from exc
            # A server on its way out removes the file it had locked. If that
            # is the file we opened, the lock we now hold is on no path.
            if _identity(self._lock_path) == _identity(descriptor):
                self._descriptor = descriptor
                return
            os.close(descriptor)

    def bound(self) -> None:
        """Remember the socket now at the path as the one this server bound."""
        self._bound = _identity(self.socket_path)

    def unbind(self) -> None:
        """Remove the socket, if the path still names the one this server bound."""
        if self._bound is not None and _identity(self.socket_path) == self._bound:
            self.socket_path.unlink(missing_ok=True)
        self._bound = None

    def release(self, token_file: Path | None = None, token: str | None = None) -> None:
        """Remove what this server made, and let the next one have the path."""
        self.unbind()
        if token_file is not None and token is not None:
            with contextlib.suppress(OSError, UnicodeDecodeError):
                if token_file.read_text(encoding="ascii").strip() == token:
                    token_file.unlink(missing_ok=True)
        # Still under the lock, so that nobody holds a lock on a removed file
        # for longer than it takes them to notice.
        self._lock_path.unlink(missing_ok=True)
        os.close(self._descriptor)


def _identity(file: Path | int) -> tuple[int, int] | None:
    """Return what tells one file from another at the same path, None if absent."""
    try:
        status = os.fstat(file) if isinstance(file, int) else os.lstat(file)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def write_token_file(path: Path) -> str:
    """Write a fresh token to `path` and return it.

    The file is created with mode `0600` under a temporary name and renamed
    into place, so the token is at no moment readable by anyone else and a
    reader never sees half of it.
    """
    token = secrets.token_urlsafe(32)
    # mkstemp opens with O_EXCL and mode 0600.
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as file:
            file.write(token + "\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return token


def peer_uid(connection: socket.socket) -> int | None:
    """Return the uid of the process at the other end, None when it is unknown."""
    try:
        if hasattr(socket, "SO_PEERCRED"):
            # Linux: struct ucred { pid_t pid; uid_t uid; gid_t gid; }
            credentials = connection.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
            )
            return int(struct.unpack("3i", credentials)[1])
        if sys.platform == "darwin" or "bsd" in sys.platform:
            # struct xucred { u_int cr_version; uid_t cr_uid; ... } at level
            # SOL_LOCAL (0), option LOCAL_PEERCRED (1).
            option = int(getattr(socket, "LOCAL_PEERCRED", 1))
            credentials = connection.getsockopt(0, option, 76)
            return int(struct.unpack_from("2I", credentials)[1])
    except (OSError, struct.error):
        return None
    return None


async def bind_socket(path: Path) -> anyio.abc.SocketListener:
    """Listen on a Unix socket at `path`, mode `0600`.

    A socket left behind by a server that died is replaced. One that still
    answers is another server's, and so is anything that is not a socket:
    neither is touched.
    """
    if not hasattr(socket, "AF_UNIX"):
        raise ServeError(
            f"{BRANDING.command_name} serve needs Unix sockets, which this platform lacks"
        )
    if len(os.fsencode(path)) > _MAX_SOCKET_PATH_BYTES:
        raise ServeError(f"Socket path is too long ({path}); pass a shorter one with --socket")
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISSOCK(status.st_mode):
            raise ServeError(f"{path} exists and is not a socket")
        if _answers(path):
            raise ServeError(f"Another server is already listening on {path}")
        path.unlink()
    return await anyio.create_unix_listener(path, mode=0o600)


def _answers(path: Path) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(1.0)
        probe.connect(str(path))
    except OSError:
        return False
    finally:
        probe.close()
    return True


class _SocketLines:
    """One socket as lines: read with a size limit, written without blocking.

    Records to write are queued and sent by `pump`. The queue holds at most
    `queue_size` records and `max_chars` characters. A client that lets it
    fill is not reading; it is cut off, so that it cannot hold the server's
    memory, and can attach again.
    """

    def __init__(
        self, stream: SocketStream, *, queue_size: int, max_chars: int = _MAX_QUEUED_CHARS
    ) -> None:
        self._stream = stream
        self._buffered = BufferedByteReceiveStream(stream)
        self._send, self._receive = anyio.create_memory_object_stream[str](queue_size)
        self._max_chars = max_chars
        self._queued_chars = 0
        self._pushed_back: str | None = None
        self._closed = False
        self._dropped = False
        self._pumped = anyio.Event()

    async def read_line(self) -> str | None:
        """Return the next line, None when the client is gone or sent too much.

        Raise `ClientDropped` once the client has been cut off.
        """
        if self._pushed_back is not None:
            line, self._pushed_back = self._pushed_back, None
            return line
        try:
            data = await self._buffered.receive_until(b"\n", _MAX_RECORD_BYTES)
        except (
            anyio.EndOfStream,
            anyio.IncompleteRead,
            anyio.DelimiterNotFound,
            anyio.BrokenResourceError,
            anyio.ClosedResourceError,
        ):
            if self._dropped:
                raise ClientDropped from None
            return None
        return data.decode("utf-8", errors="replace")

    def push_back(self, line: str) -> None:
        """Make `line` the next one `read_line` returns."""
        self._pushed_back = line

    def write_line(self, line: str) -> None:
        """Queue one record for the client."""
        if self._closed:
            return
        if self._queued_chars + len(line) > self._max_chars:
            self.cut_off()
            return
        try:
            self._send.send_nowait(line)
        except anyio.WouldBlock:
            self.cut_off()
        except (anyio.BrokenResourceError, anyio.ClosedResourceError):
            self._closed = True
        else:
            self._queued_chars += len(line)

    def cut_off(self) -> None:
        """Drop the client now: nothing more is read from it or queued for it."""
        self._closed = True
        self._dropped = True
        with contextlib.suppress(OSError):
            self._stream.extra(SocketAttribute.raw_socket).shutdown(socket.SHUT_RDWR)

    def finish(self) -> None:
        """Queue nothing more; `pump` returns once what is queued is sent."""
        self._closed = True
        self._send.close()

    async def pump(self) -> None:
        """Send queued records until `finish`, or until the client is gone."""
        try:
            async with self._receive:
                async for line in self._receive:
                    self._queued_chars -= len(line)
                    try:
                        await self._stream.send(line.encode("utf-8", errors="replace") + b"\n")
                    except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                        self._closed = True
                        return
        finally:
            self._pumped.set()

    async def drain(self, timeout: float) -> None:
        """Wait for `pump` to send what `finish` left queued; cut the client off after `timeout`.

        The client is cut off, and not the pump cancelled: see `close_all`.
        """
        try:
            with anyio.move_on_after(timeout):
                await self._pumped.wait()
        finally:
            if not self._pumped.is_set():
                self.cut_off()


async def serve_session(
    session: RpcSession,
    options: ServeOptions | None = None,
    *,
    stop: anyio.Event | None = None,
    on_ready: Callable[[ServeInfo], None] | None = None,
) -> None:
    """Serve `session` on a Unix socket until `stop` is set, then close it.

    Stopping ends the connections, cancels a run in progress, closes the
    session, and removes the socket and the token file.
    """
    options = options or ServeOptions()
    stop = stop or anyio.Event()
    try:
        claim, listener = await _listen(session, options)
    except BaseException:
        # The session is the caller's to have closed, as `RpcCore.running`
        # closes it once the server has started.
        with anyio.CancelScope(shield=True):
            await session.aclose()
        raise
    socket_path = claim.socket_path
    token: str | None = None
    try:
        token = None if options.token_file is None else write_token_file(options.token_file)
        core = RpcCore(
            session, ring_size=options.ring_size, detached_dialogs=options.detached_dialogs
        )
        connections = _Connections(core, token=token, queue_size=2 * options.ring_size + 1024)
        async with core.running(), anyio.create_task_group() as tasks:
            accepting = anyio.CancelScope()

            async def accept() -> None:
                with accepting, contextlib.suppress(anyio.ClosedResourceError):
                    while True:
                        stream = await listener.accept()
                        tasks.start_soon(connections.serve, stream)

            tasks.start_soon(accept)
            if options.linger is not None:
                tasks.start_soon(
                    _stop_when_idle,
                    stop,
                    options.linger,
                    lambda: connections.any_open or core.streaming,
                    lambda: connections.changed_at,
                )
            if on_ready is not None:
                on_ready(ServeInfo(socket_path, options.token_file, session.session_id))
            await stop.wait()
            accepting.cancel()
            # Nobody new is let in: a client that connected now would wait for
            # a server that is going away.
            claim.unbind()
            with anyio.CancelScope(shield=True):
                await listener.aclose()
            # First, or a command waiting for a dialog keeps its connection
            # open for as long as closing waits.
            core.begin_close()
            await connections.close_all()
            tasks.cancel_scope.cancel()
    finally:
        with anyio.CancelScope(shield=True):
            await listener.aclose()
        claim.release(options.token_file, token)


async def _listen(
    session: RpcSession, options: ServeOptions
) -> tuple[_Claim, anyio.abc.SocketListener]:
    """Claim the socket path and listen on it, or say why that cannot be done."""
    if options.socket_path is None:
        socket_path = default_socket_path(session.session_id)
        prepare_private_dir(socket_path.parent)
    else:
        socket_path = options.socket_path
        require_private_parent(socket_path)
    if options.token_file is not None:
        require_private_parent(options.token_file)
    claim = _Claim(socket_path)
    try:
        listener = await bind_socket(socket_path)
    except BaseException:
        claim.release()
        raise
    claim.bound()
    return claim, listener


async def run_serve(session: RpcSession, options: ServeOptions | None = None) -> None:
    """Run `tau serve`: serve the session and say on stdout where.

    The one line written to stdout is a `serve_ready` record. Whoever started
    the server reads the socket path from it instead of guessing.
    """

    def announce(info: ServeInfo) -> None:
        sys.stdout.write(json.dumps(info.ready_record(), separators=(",", ":")) + "\n")
        sys.stdout.flush()

    stop = anyio.Event()
    try:
        async with anyio.create_task_group() as tasks:
            await tasks.start(_stop_on_signal, stop)
            await serve_session(session, options, stop=stop, on_ready=announce)
            tasks.cancel_scope.cancel()
    except BaseExceptionGroup as group:
        # The task group hands on what the server raised inside a group. The
        # caller is to see the error itself: a `ServeError` says in one line
        # why the server cannot start.
        if len(group.exceptions) == 1:
            raise group.exceptions[0] from None
        raise


async def _stop_on_signal(
    stop: anyio.Event, *, task_status: TaskStatus[None] = anyio.TASK_STATUS_IGNORED
) -> None:
    """Set `stop` at the first SIGINT, SIGTERM or SIGHUP.

    SIGHUP is what a server gets when the terminal it was started from goes
    away; it too must leave no socket and no token behind. The handlers are
    then put back, so a second signal ends the process at once if the orderly
    way hangs.
    """
    wanted = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        wanted.append(signal.SIGHUP)
    with anyio.open_signal_receiver(*wanted) as signals:
        task_status.started()
        async for _ in signals:
            stop.set()
            return


async def _stop_when_idle(
    stop: anyio.Event, linger: float, busy: Callable[[], bool], changed_at: Callable[[], float]
) -> None:
    """Set `stop` once nothing has been `busy` for `linger` seconds.

    `busy` is looked at now and then. `changed_at` says when a client last
    came or went, and the wait starts again from there: a client that came
    and went between two looks was here all the same.
    """
    interval = min(1.0, max(linger / 4, 0.01))
    idle_since: float | None = None
    while True:
        now = anyio.current_time()
        if busy():
            idle_since = None
        else:
            idle_since = max(now if idle_since is None else idle_since, changed_at())
            if now - idle_since >= linger:
                stop.set()
                return
        await anyio.sleep(interval)


class _Connections:
    """The connections of one server."""

    def __init__(self, core: RpcCore, *, token: str | None, queue_size: int) -> None:
        self._core = core
        self._token = token
        self._queue_size = queue_size
        self._open: set[_SocketLines] = set()
        self._changed_at = anyio.current_time()
        self._none_open = anyio.Event()
        self._none_open.set()

    @property
    def any_open(self) -> bool:
        """Whether a client is connected."""
        return bool(self._open)

    @property
    def changed_at(self) -> float:
        """When a client last connected or disconnected, on anyio's clock."""
        return self._changed_at

    def _add(self, lines: _SocketLines) -> None:
        self._open.add(lines)
        self._none_open = anyio.Event()
        self._changed_at = anyio.current_time()

    def _remove(self, lines: _SocketLines) -> None:
        self._open.discard(lines)
        if not self._open:
            self._none_open.set()
        self._changed_at = anyio.current_time()

    async def serve(self, stream: SocketStream) -> None:
        """Serve one accepted connection to its end.

        Whatever goes wrong in it ends there: the connection is dropped, and
        the server and its other connections carry on.
        """
        try:
            await self._serve(stream)
        except Exception:
            _LOG.warning("A connection failed and was dropped", exc_info=True)

    async def _serve(self, stream: SocketStream) -> None:
        async with stream:
            uid = peer_uid(stream.extra(SocketAttribute.raw_socket))
            if uid is None or uid != os.geteuid():
                return
            lines = _SocketLines(stream, queue_size=self._queue_size)
            self._add(lines)
            try:
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(lines.pump)
                    try:
                        if self._token is None or await _authenticate(lines, self._token):
                            await RpcConnection(
                                self._core, lines.read_line, lines.write_line, numbered=True
                            ).run()
                    finally:
                        lines.finish()
                        await lines.drain(_DRAIN_TIMEOUT_SECONDS)
            finally:
                self._remove(lines)

    async def close_all(self) -> None:
        """End every connection, giving each a moment to finish what it is at.

        Each is ended by shutting its socket, which its reader sees as the end
        of input and its writer as a failed send, and not by cancelling them.
        A task waiting on a socket that is cancelled just as the socket becomes
        ready leaves anyio's asyncio backend setting the result of a cancelled
        future in an event-loop callback, which raises `InvalidStateError`
        there. The time limits on a connection (`_authenticate`, `drain`) cut
        the client off for the same reason.
        """
        for lines in tuple(self._open):
            lines.cut_off()
        with anyio.move_on_after(_DRAIN_TIMEOUT_SECONDS):
            while self._open:
                await self._none_open.wait()


async def _cut_off_after(lines: _SocketLines, seconds: float) -> None:
    await anyio.sleep(seconds)
    lines.cut_off()


async def _authenticate(lines: _SocketLines, token: str) -> bool:
    """Check the token in the connection's first command.

    A connection that passes has that command put back, to be carried out
    like any other. One that fails is told why and has seen nothing else.
    """
    line: str | None = None
    async with anyio.create_task_group() as timer:
        # When time is up the client is cut off, and the reader sees the end of
        # its input; it is not cancelled (see `_Connections.close_all`).
        timer.start_soon(_cut_off_after, lines, _AUTH_TIMEOUT_SECONDS)
        with contextlib.suppress(ClientDropped):
            line = await lines.read_line()
        timer.cancel_scope.cancel()
    if line is None:
        return False
    command_type: object = "parse"
    request_id: object = None
    presented: object = None
    command = parse_command(line)
    if isinstance(command, dict):
        command_type = command.get("type", "parse")
        request_id = command.get("id")
        presented = command.get("token")
    # `surrogatepass`: half a surrogate pair is a wrong token, not an error.
    if isinstance(presented, str) and hmac.compare_digest(
        presented.encode("utf-8", errors="surrogatepass"), token.encode("utf-8")
    ):
        lines.push_back(line)
        return True
    response: dict[str, object] = {
        "type": "response",
        "command": command_type if isinstance(command_type, str) else "parse",
        "success": False,
        "error": "This server requires a token in the first command of a connection",
    }
    if request_id is not None:
        response["id"] = request_id
    lines.write_line(encode_record(response))
    return False


__all__ = [
    "ServeError",
    "ServeInfo",
    "ServeOptions",
    "bind_socket",
    "default_socket_path",
    "peer_uid",
    "prepare_private_dir",
    "run_serve",
    "serve_session",
    "write_token_file",
]
