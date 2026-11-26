"""`RemoteWorkspace` and `WorkspaceServer`: what the conformance suite cannot see.

That suite holds a remote workspace to everything a workspace must do. Here
are the parts that only exist because there is a connection: what happens to
a command when the connection ends, how a large read is cut into pieces, how
an exception keeps its type on the way across.
"""

from __future__ import annotations

import asyncio
import errno
import gc
import os
import signal
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from fifo_helpers import writerless_fifo
from tau_exec import (
    ExecSpec,
    ExecStatus,
    ForkNotSavedError,
    ForkResult,
    JobInfo,
    JobNotFoundError,
    JobSpec,
    ListSink,
    LocalWorkspace,
    OutputStreamError,
    ToolInputError,
    Workspace,
    WorkspaceClosedError,
    WsPath,
)
from tau_exec.remote import (
    _TOKEN_KEY,
    OUTPUT_ITEM_BYTES,
    READ_ATTEMPTS,
    TRAVELLING_ERRORS,
    WORKSPACE,
    RemoteWorkspace,
    WorkspaceServer,
    _signed,
    error_raised,
    error_reply,
    wire_version,
)
from tau_exec.testing import FakeFork, FakeWorkspace
from tau_wire import (
    Acceptor,
    Connection,
    Disconnected,
    EncodeError,
    RemoteError,
    Served,
    connect,
    decode_payload,
    encode_payload,
    memory_link_pair,
    socketpair_links,
)
from wire_support import eventually, no_stray_tasks

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class Remote:
    workspace: RemoteWorkspace
    client: Connection
    server: Connection
    far_link: Any


@asynccontextmanager
async def remote(
    served: Workspace, *, owned: bool = False, piece_bytes: int = 1 << 22, **options: Any
) -> AsyncIterator[Remote]:
    near, far = await socketpair_links()
    acceptor = Acceptor(
        version=wire_version(),
        roots={WORKSPACE.name: lambda _: Served(WorkspaceServer(served, owned=owned), WORKSPACE)},
        # As `tau-exec` serves: its caller reads what went wrong there.
        redact_errors=False,
        **options,
    )
    server = await acceptor.accept(far)
    assert server is not None
    client, stub = await connect(near, version=wire_version(), want=WORKSPACE, **options)
    try:
        yield Remote(RemoteWorkspace(stub, piece_bytes=piece_bytes), client, server, far)
    finally:
        await client.aclose()
        await acceptor.aclose()
        await server.wait_closed()
        await no_stray_tasks()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def started_pid(sink: ListSink[bytes]) -> int:
    await eventually(lambda: b"\n" in b"".join(sink.items))
    return int(b"".join(sink.items).split()[0])


# -- a command and its connection ---------------------------------------------

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")


@posix_only
@pytest.mark.parametrize("ending", ["closed", "link lost", "server closed"])
async def test_a_connection_that_ends_while_a_command_runs_leaves_no_process(
    tmp_path: Path, ending: str
) -> None:
    local = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    async with remote(local) as far:
        process = await far.workspace.exec(ExecSpec(command="echo $$; exec sleep 30"), sink)
        pid = await started_pid(sink)
        assert alive(pid)

        if ending == "closed":
            await far.client.aclose()
        elif ending == "link lost":
            await far.far_link.close()
        else:
            await far.server.aclose()

        await eventually(lambda: not alive(pid))
        with pytest.raises(Disconnected):
            await process.wait()
        # The caller's sink is told its stream was cut short, once.
        await eventually(lambda: sink.ended)
        assert sink.error is not None
    await local.aclose()


@posix_only
async def test_a_process_nobody_holds_runs_on_until_its_output_ends(tmp_path: Path) -> None:
    local = LocalWorkspace(tmp_path)
    sink: ListSink[bytes] = ListSink()
    async with remote(local) as far:
        await far.workspace.exec(ExecSpec(command="echo $$; sleep 0.3; echo done"), sink)
        # The process object is dropped at once; the command is not stopped.
        await eventually(lambda: sink.ended)

        assert b"".join(sink.items).split()[1:] == [b"done"]
        assert sink.error is None
    await local.aclose()


@posix_only
async def test_closing_the_remote_workspace_stops_its_commands_and_no_others(
    tmp_path: Path,
) -> None:
    local = LocalWorkspace(tmp_path)
    ours: ListSink[bytes] = ListSink()
    theirs: ListSink[bytes] = ListSink()
    other = await local.exec(ExecSpec(command="echo $$; exec sleep 30"), theirs)
    async with remote(local) as far:
        process = await far.workspace.exec(ExecSpec(command="echo $$; exec sleep 30"), ours)
        pid, other_pid = await started_pid(ours), await started_pid(theirs)

        await far.workspace.aclose()

        assert (await process.wait()).killed
        assert not alive(pid)
        assert alive(other_pid)
        # The workspace was lent to the server, not given: it still works.
        assert (await local.stat(".")) is not None
        with pytest.raises(WorkspaceClosedError):
            await far.workspace.exec(ExecSpec(command="true"), ListSink())
        await far.workspace.aclose()
    await other.kill()
    await other.wait()
    await local.aclose()


async def test_a_workspace_the_server_owns_is_closed_with_its_connection() -> None:
    lent, owned = FakeWorkspace(), FakeWorkspace()
    async with remote(lent) as far:
        await far.workspace.info()
    async with remote(owned, owned=True) as far:
        await far.workspace.info()

    assert (lent.closed, owned.closed) == (False, True)


async def test_closing_a_workspace_whose_connection_has_gone_is_quiet() -> None:
    async with remote(FakeWorkspace()) as far:
        await far.client.aclose()

        await far.workspace.aclose()
        with pytest.raises(WorkspaceClosedError):
            await far.workspace.exec(ExecSpec(command="true"), ListSink())


async def test_a_command_that_does_not_start_leaves_the_callers_sink_alone() -> None:
    fake = FakeWorkspace()
    sink: ListSink[bytes] = ListSink()
    async with remote(fake) as far:
        with pytest.raises(FileNotFoundError):
            await far.workspace.exec(ExecSpec(command="true", cwd="absent"), sink)  # type: ignore[arg-type]
        await eventually(lambda: len(far.client.exports) == 0)

    assert (sink.items, sink.ended) == ([], False)


async def test_large_output_arrives_whole_in_items_that_fit_a_frame() -> None:
    fake = FakeWorkspace()
    output = bytes(range(256)) * 1200
    fake.script("big", output=output)
    sink: ListSink[bytes] = ListSink()
    async with remote(fake) as far:
        process = await far.workspace.exec(ExecSpec(command="big"), sink)
        await process.wait()

    assert b"".join(sink.items) == output
    assert max(len(item) for item in sink.items) <= OUTPUT_ITEM_BYTES
    assert (sink.ended, sink.error) == (True, None)


# -- reads in pieces ----------------------------------------------------------


class CountingWorkspace(FakeWorkspace):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reads: list[tuple[int, int | None]] = []
        self.batches: list[int] = []

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> Any:
        self.reads.append((offset, limit))
        return await super().read_file(path, offset=offset, limit=limit)

    async def read_files(self, paths: Any, *, max_bytes_each: int) -> Any:
        self.batches.append(len(paths))
        return await super().read_files(paths, max_bytes_each=max_bytes_each)


CONTENT = bytes(range(35))


@pytest.mark.parametrize(
    ("offset", "limit"),
    [(0, None), (0, 35), (0, 34), (0, 10), (0, 11), (3, None), (3, 25), (30, 100), (35, None)],
)
async def test_a_read_in_pieces_is_the_read_in_one(offset: int, limit: int | None) -> None:
    fake = CountingWorkspace({"data.bin": CONTENT, "empty": b""})
    async with remote(fake, piece_bytes=10) as far:
        chunk = await far.workspace.read_file("data.bin", offset=offset, limit=limit)
        empty = await far.workspace.read_file("empty")

    assert chunk == await fake.read_file("data.bin", offset=offset, limit=limit)
    assert empty == await fake.read_file("empty")
    assert all(asked is not None and asked <= 10 for _, asked in fake.reads[:-3])


async def test_a_read_within_one_piece_is_one_call() -> None:
    fake = CountingWorkspace({"data.bin": CONTENT})
    async with remote(fake, piece_bytes=100) as far:
        await far.workspace.read_file("data.bin", limit=100)
        await far.workspace.read_file("data.bin")

    assert fake.reads == [(0, 100), (0, 100)]


async def test_a_read_in_pieces_still_refuses_what_a_read_refuses() -> None:
    fake = CountingWorkspace({"data.bin": CONTENT})
    async with remote(fake, piece_bytes=10) as far:
        with pytest.raises(ValueError):
            await far.workspace.read_file("data.bin", offset=-1)
        with pytest.raises(ValueError):
            await far.workspace.read_file("data.bin", limit=-1)
        with pytest.raises(FileNotFoundError):
            await far.workspace.read_file("absent")


@pytest.mark.parametrize("each", [4, 10, 11, 100])
async def test_many_files_are_read_in_batches_that_fit(each: int) -> None:
    files: dict[str, bytes | str] = {
        f"f{index}": bytes([index]) * (index * 3) for index in range(9)
    }
    fake = CountingWorkspace(files)
    fake.add_dir("folder")
    paths = ["f0", "absent", "f8", "folder", *sorted(files)]
    async with remote(fake, piece_bytes=10) as far:
        chunks = await far.workspace.read_files(paths, max_bytes_each=each)
        nothing = await far.workspace.read_files([], max_bytes_each=each)

    assert list(chunks) == list(await fake.read_files(paths, max_bytes_each=each))
    assert nothing == []
    assert all(count * each <= 10 or count == 1 for count in fake.batches[:-1])


class SwappingWorkspace(FakeWorkspace):
    """Replaces a file with another of the same length, after a read of part of it."""

    def __init__(self, *args: Any, swaps: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.swaps = swaps
        self.reads = 0
        self.version = 0

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> Any:
        chunk = await super().read_file(path, offset=offset, limit=limit)
        self.reads += 1
        if offset == 0 and not chunk.eof and self.swaps:
            self.swaps -= 1
            self.version += 1
            await self.write_file(path, bytes([self.version]) * chunk.total_size)
        return chunk


async def test_a_file_replaced_between_pieces_is_read_again_whole() -> None:
    # One swap after the first look, and one after the first careful piece.
    fake = SwappingWorkspace({"data.bin": bytes(35)}, swaps=2)
    async with remote(fake, piece_bytes=10) as far:
        chunk = await far.workspace.read_file("data.bin")
        window = await far.workspace.read_file("data.bin", offset=5, limit=25)

    # Never part of one file and part of another.
    assert chunk.data == bytes([2]) * 35
    assert (chunk.total_size, chunk.eof) == (35, True)
    assert window.data == bytes([2]) * 25


class QuietlySwapping(LocalWorkspace):
    """Replaces a file after its first careful piece, keeping its size and its time."""

    how = "in place"
    starts = 0

    async def read_file(self, path: str, *, offset: int = 0, limit: int | None = None) -> Any:
        chunk = await super().read_file(path, offset=offset, limit=limit)
        self.starts += offset == 0
        # The first read from the start is the look. The second is a piece.
        if offset == 0 and self.starts == 2:
            # Past the tick of a file system that keeps coarse times.
            time.sleep(0.02)
            target = Path((await self.info()).root) / path
            kept = target.stat()
            if self.how == "in place":
                # As `cp -p` leaves it: the same file, written over.
                target.write_bytes(b"N" * kept.st_size)
            else:
                # As rsync leaves it: another file, renamed over the first.
                new = target.with_name("incoming")
                new.write_bytes(b"N" * kept.st_size)
                os.replace(new, target)
            os.utime(target, ns=(kept.st_atime_ns, kept.st_mtime_ns))
        return chunk


@pytest.mark.parametrize("how", ["in place", "renamed over"])
async def test_a_file_replaced_by_one_of_the_same_size_and_time_is_read_again_whole(
    tmp_path: Path, how: str
) -> None:
    local = QuietlySwapping(tmp_path)
    local.how = how
    (tmp_path / "data.bin").write_bytes(b"O" * 35)
    before = await local.stat("data.bin")
    async with remote(local, piece_bytes=10) as far:
        chunk = await far.workspace.read_file("data.bin")
    after = await local.stat("data.bin")
    await local.aclose()

    # The size and the time say nothing happened.
    assert before is not None and after is not None
    assert (before.size, before.mtime_ns) == (after.size, after.mtime_ns)
    # Never part of one file and part of the other.
    assert chunk.data == b"N" * 35
    assert local.starts == 3


async def test_text_that_is_not_unicode_is_refused_as_a_value_the_wire_cannot_carry() -> None:
    fake = FakeWorkspace({"a.txt": "hello"})
    async with remote(fake) as far:
        # A path travels as bytes. A pattern, an argument and a name are text.
        for call in (
            far.workspace.glob("caf\udce9*"),
            far.workspace.which(["caf\udce9"]),
            far.workspace.exec(ExecSpec(argv=["echo", "caf\udce9"]), ListSink()),
            far.workspace.exec(ExecSpec(command="true", env={"NAME": "caf\udce9"}), ListSink()),
        ):
            with pytest.raises(EncodeError, match="not Unicode") as refused:
                await call
            assert not isinstance(refused.value, UnicodeError)
        # Nothing was sent, and the connection goes on.
        assert (await far.workspace.read_file("a.txt")).data == b"hello"


async def test_a_file_that_keeps_changing_is_an_error_and_not_a_mixture() -> None:
    fake = SwappingWorkspace({"data.bin": bytes(35), "still.bin": bytes(35)}, swaps=10**6)
    async with remote(fake, piece_bytes=10) as far:
        with pytest.raises(OSError, match="changed each of the 4 times"):
            await far.workspace.read_file("data.bin")
        reads = fake.reads
        # Many files, each larger than a piece: the one that cannot be read is None.
        fake.swaps = 0
        assert (await far.workspace.read_files(["still.bin"], max_bytes_each=30))[0] is not None

    assert reads == 1 + READ_ATTEMPTS


async def test_read_files_refuses_a_negative_size_before_anything_is_sent() -> None:
    fake = CountingWorkspace({"data.bin": CONTENT})
    async with remote(fake, piece_bytes=10) as far:
        with pytest.raises(ValueError, match="max_bytes_each must not be negative"):
            await far.workspace.read_files(["data.bin"], max_bytes_each=-1)

    assert fake.batches == [] and fake.reads == []


async def test_a_write_too_large_for_a_frame_is_refused_before_it_is_sent() -> None:
    fake = FakeWorkspace()
    async with remote(fake, max_frame=4096) as far:
        with pytest.raises(ValueError, match="frame bound"):
            await far.workspace.write_file("big.bin", bytes(5000))
        await far.workspace.write_file("small.bin", bytes(1000))

    assert await fake.stat("big.bin") is None
    assert (await fake.read_file("small.bin")).data == bytes(1000)


# -- errors -------------------------------------------------------------------


def raised(cls: type[Exception]) -> Exception:
    if cls is UnicodeDecodeError:
        try:
            b"ab\xff\xfe".decode("utf-8")
        except UnicodeDecodeError as error:
            return error
    if cls is ForkNotSavedError:
        return ForkNotSavedError("what went wrong", kept_at=WsPath("/forks/t1"))
    return cls("what went wrong")


@pytest.mark.parametrize("cls", TRAVELLING_ERRORS, ids=lambda cls: cls.__name__)
async def test_a_documented_error_keeps_its_type_and_message(cls: type[Exception]) -> None:
    original = raised(cls)

    reply = error_reply(original)
    assert reply is not None
    back = error_raised(reply)

    assert type(back) is cls
    if isinstance(original, UnicodeDecodeError):
        assert isinstance(back, UnicodeDecodeError)
        assert (back.encoding, back.start, back.end, back.reason) == (
            original.encoding,
            original.start,
            original.end,
            original.reason,
        )
    else:
        assert str(back) == "what went wrong"


@pytest.mark.parametrize(
    "original",
    [
        FileNotFoundError(errno.ENOENT, "No such file or directory", "/work/caf\udce9.txt"),
        IsADirectoryError(errno.EISDIR, "Is a directory", "/work"),
        PermissionError(errno.EACCES, "Permission denied", "/root/x"),
        OSError(errno.ENOSPC, "No space left on device"),
        ConnectionError(errno.ECONNRESET, "Connection reset by peer"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_system_error_keeps_its_number_and_its_file_name(original: OSError) -> None:
    reply = error_reply(original)
    assert reply is not None
    # As it travels: through the payload codec, which takes no stray surrogate.
    reply = RemoteError(reply.code, reply.message, decode_payload(encode_payload(reply.data)))
    back = error_raised(reply)

    assert type(back) is type(original)
    assert isinstance(back, OSError)
    assert (back.errno, back.strerror, back.filename) == (
        original.errno,
        original.strerror,
        original.filename,
    )
    assert str(back) == str(original) == reply.message


async def test_a_missing_file_is_the_same_error_from_across_a_connection(tmp_path: Path) -> None:
    local = LocalWorkspace(tmp_path)
    with pytest.raises(FileNotFoundError) as near:
        await local.read_file("absent.txt")
    async with remote(local) as far:
        with pytest.raises(FileNotFoundError) as across:
            await far.workspace.read_file("absent.txt")
        with pytest.raises(OSError) as directory:
            await far.workspace.read_file(".")

    assert across.value.errno == near.value.errno == errno.ENOENT
    assert across.value.filename == near.value.filename
    assert str(across.value) == str(near.value)
    assert directory.value.errno == errno.EISDIR


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
@pytest.mark.parametrize("piece_bytes", [4, 1 << 22])
async def test_a_pipe_is_refused_from_across_a_connection(tmp_path: Path, piece_bytes: int) -> None:
    (tmp_path / "plain.txt").write_bytes(b"ok")
    local = LocalWorkspace(tmp_path)
    async with writerless_fifo(tmp_path / "fifo"), remote(local, piece_bytes=piece_bytes) as far:
        with pytest.raises(OSError) as error:
            await asyncio.wait_for(far.workspace.read_file("fifo"), 5)
        chunks = await asyncio.wait_for(
            far.workspace.read_files(["fifo", "plain.txt"], max_bytes_each=10), 5
        )

    assert error.value.errno == errno.EINVAL
    assert str(error.value) == f"[Errno 22] Not a regular file: '{tmp_path}/fifo'"
    assert chunks[0] is None
    assert chunks[1] is not None
    assert chunks[1].data == b"ok"


async def test_a_workspace_that_was_revoked_refuses_every_call() -> None:
    fake = FakeWorkspace({"a.txt": "hello"})
    served = WorkspaceServer(fake)
    near, far = memory_link_pair()
    acceptor = Acceptor(version="v", roots={WORKSPACE.name: lambda _: Served(served, WORKSPACE)})
    await acceptor.accept(far)
    client, stub = await connect(near, version="v", want=WORKSPACE)
    workspace = RemoteWorkspace(stub)
    assert (await workspace.read_file("a.txt")).data == b"hello"

    await served.revoke()

    for refused in (
        workspace.read_file("a.txt"),
        workspace.write_file("a.txt", b"changed"),
        workspace.stat("a.txt"),
        workspace.info(),
        workspace.glob("*"),
        workspace.exec(ExecSpec(command="true"), ListSink()),
    ):
        with pytest.raises(PermissionError, match="lent for one call"):
            await refused
    assert (await fake.read_file("a.txt")).data == b"hello"
    await client.aclose()
    await acceptor.aclose()
    await no_stray_tasks()


def test_the_code_says_what_kind_of_error_it_was() -> None:
    class Narrower(FileNotFoundError):
        pass

    codes = {
        cls.__name__: reply.code
        for cls in (*TRAVELLING_ERRORS, Narrower)
        if (reply := error_reply(raised(cls))) is not None
    }

    assert codes.pop("FileNotFoundError") == codes.pop("Narrower") == "not_found"
    assert codes.pop("JobNotFoundError") == "not_found"
    assert codes.pop("PermissionError") == "denied"
    assert codes.pop("ValueError") == codes.pop("ToolInputError") == "bad_arguments"
    assert set(codes.values()) == {"failed"}
    # A subclass travels as the nearest type the other side knows.
    assert type(error_raised(error_reply(Narrower("x")))) is FileNotFoundError  # type: ignore[arg-type]


def test_an_error_nobody_documented_is_left_to_the_wire() -> None:
    assert error_reply(KeyError("x")) is None
    assert error_reply(RuntimeError("x")) is None
    assert error_raised(RemoteError("failed", "x")) is None
    assert error_raised(RemoteError("failed", "x", {"type": "SystemExit"})) is None
    assert error_raised(RemoteError("failed", "x", {"type": ["FileNotFoundError"]})) is None
    assert error_raised(RemoteError("failed", "x", "FileNotFoundError")) is None


def test_a_decode_error_that_arrives_malformed_is_still_a_decode_error() -> None:
    for data in (
        {"type": "UnicodeDecodeError"},
        {"type": "UnicodeDecodeError", "encoding": 1, "start": 0, "end": 1, "reason": "r"},
        {"type": "UnicodeDecodeError", "encoding": "u", "start": 5, "end": 1, "reason": "r"},
        {"type": "UnicodeDecodeError", "encoding": "u", "start": True, "end": 1, "reason": "r"},
    ):
        back = error_raised(RemoteError("failed", "the message", data))
        assert isinstance(back, UnicodeDecodeError)
        assert "the message" in str(back)


class BrokenWorkspace(FakeWorkspace):
    async def stat(self, path: str) -> Any:
        raise RuntimeError("a bug in the workspace")

    async def list_dir(self, path: str) -> Any:
        raise OutputStreamError("cut short")

    async def edit_file(self, path: str, edits: Any) -> Any:
        raise ToolInputError("Written for the model.\nOn two lines.")


async def test_errors_cross_a_real_connection_as_they_are_documented() -> None:
    async with remote(BrokenWorkspace()) as far:
        with pytest.raises(RemoteError) as bug:
            await far.workspace.stat("x")
        with pytest.raises(OutputStreamError, match="cut short"):
            await far.workspace.list_dir("x")
        with pytest.raises(ToolInputError) as refused:
            await far.workspace.edit_file("x", [])

    # What nobody documented reaches the caller with what it said.
    assert (bug.value.code, bug.value.message) == ("failed", "a bug in the workspace")
    assert bug.value.data == {"type": "RuntimeError"}
    assert str(refused.value) == "Written for the model.\nOn two lines."


def test_the_wire_version_is_one_hash_of_both_packages() -> None:
    assert wire_version() == wire_version()
    assert wire_version().startswith("src-")


async def test_a_memory_link_serves_a_workspace_too() -> None:
    near, far = memory_link_pair()
    fake = FakeWorkspace({"a.txt": "hello"})
    acceptor = Acceptor(
        version="v", roots={WORKSPACE.name: lambda _: Served(WorkspaceServer(fake), WORKSPACE)}
    )
    await acceptor.accept(far)
    client, stub = await connect(near, version="v", want=WORKSPACE)
    workspace = RemoteWorkspace(stub)

    assert (await workspace.read_file("a.txt")).data == b"hello"

    await workspace.aclose()
    with suppress(Disconnected):
        await client.aclose()
    await acceptor.aclose()
    await no_stray_tasks()


# -- jobs and forks -----------------------------------------------------------

RUNS_ON = ("serve",)
PRINTS = ("print",)
LOG = bytes(range(35))


def with_jobs() -> FakeWorkspace:
    fake = FakeWorkspace({"README.md": "hello\n"}, forkable=True)
    fake.script(RUNS_ON, output="started", hangs=True)
    fake.script(PRINTS, output=LOG)
    return fake


async def test_letting_go_of_a_job_leaves_it_running() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        before = len(far.server.exports)
        job = await far.workspace.start_job(JobSpec(label="server", argv=RUNS_ON))
        job_id = (await job.info()).id
        assert len(far.server.exports) == before + 1

        del job
        gc.collect()
        # The hold on it was given back, and nothing was done to the job.
        await eventually(lambda: len(far.server.exports) == before)
        assert [(info.id, info.status) for info in await far.workspace.list_jobs()] == [
            (job_id, "running")
        ]


async def test_a_job_ends_with_the_connection_unless_it_was_persisted() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        kept = await far.workspace.start_job(JobSpec(label="kept", argv=RUNS_ON))
        await far.workspace.start_job(JobSpec(label="ended", argv=RUNS_ON))
        token = await kept.persist()
        # The connection ends without the workspace being closed.
        await far.client.aclose()

    assert [(await job.info()).status for job in fake.jobs] == ["running", "done"]
    assert (await fake.jobs[1].info()).outcome == "signalled"
    # A later connection to the same executor reclaims it by its token.
    async with remote(fake) as far:
        again = await far.workspace.reclaim_job(token)
        assert (await again.info()).id == fake.jobs[0].id


@posix_only
async def test_a_job_ends_with_the_connection_with_all_it_started(tmp_path: Path) -> None:
    """The job's own process dies at TERM. Its child ignores TERM and runs on."""
    child_pid = tmp_path / "child.pid"
    inner = f"echo $$ > {child_pid}; exec sleep 30"
    command = f"(trap '' TERM; exec /bin/sh -c '{inner}') & wait"
    local = LocalWorkspace(tmp_path, jobs_dir=tmp_path / "jobs")
    pid = 0
    try:
        async with remote(local) as far:
            job = await far.workspace.start_job(
                JobSpec(label="tree", argv=["/bin/sh", "-c", command])
            )
            await eventually(lambda: child_pid.is_file() and child_pid.read_text().strip() != "")
            pid = int(child_pid.read_text())
            del job
            await far.client.aclose()

        await eventually(lambda: not alive(pid), timeout=10)
    finally:
        if pid > 0:
            with suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        await local.aclose()


def test_a_server_refuses_an_empty_token_key() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        WorkspaceServer(FakeWorkspace(), token_key=b"")


async def test_a_signed_token_reclaims_only_a_job_that_was_persisted() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        job = await far.workspace.start_job(JobSpec(label="server", argv=RUNS_ON))
        job_id = (await job.info()).id.encode()

        # Signed as `persist` would sign it, but the job's record says no.
        with pytest.raises(JobNotFoundError, match="no persisted job"):
            await far.workspace.reclaim_job(_signed(job_id, _TOKEN_KEY))
        # And a token signed by another executor names nothing here.
        await job.persist()
        with pytest.raises(JobNotFoundError, match="no persisted job"):
            await far.workspace.reclaim_job(_signed(job_id, b"another executor's key"))


async def test_cancelling_the_wait_for_a_job_leaves_it_running() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        job = await far.workspace.start_job(JobSpec(label="server", argv=RUNS_ON))
        waiting = asyncio.ensure_future(job.wait())
        await eventually(lambda: len(far.server._handlers) == 1)

        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        assert (await job.info()).status == "running"
        fake.jobs[0].finish(0)
        done = await job.wait(timeout=5)
        assert done is not None and done.status == "done"


@pytest.mark.parametrize(
    ("start", "max_bytes"),
    [(None, 35), (None, 100), (None, 34), (None, 11), (0, 100), (0, 25), (3, 25), (30, 100)],
)
async def test_a_tail_in_pieces_is_the_tail_in_one(start: int | None, max_bytes: int) -> None:
    fake = with_jobs()
    async with remote(fake, piece_bytes=10) as far:
        job = await far.workspace.start_job(JobSpec(label="noisy", argv=PRINTS))

        chunk = await job.tail(start=start, max_bytes=max_bytes)

    assert chunk == await fake.jobs[0].tail(start=start, max_bytes=max_bytes)


async def test_a_connection_that_ends_discards_the_forks_made_over_it() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        kept = await far.workspace.fork(kind="worktree", label="kept")
        await kept.write_file("new.txt", b"kept\n")
        saved = await kept.conclude(description="done in time")
        left = await far.workspace.fork(kind="worktree", label="left")
        await left.write_file("new.txt", b"left open\n")
        watch = await far.workspace.watch_jobs(ListSink[JobInfo]())
        assert watch is not None

    first, second = fake.forks
    assert isinstance(first, FakeFork) and isinstance(second, FakeFork)
    assert (saved.has_changes, first.concluded) == (True, saved)
    assert (second.discarded, second.concluded) == (True, None)
    # The watch went with the connection too.
    assert not fake._job_watches
    assert not fake.closed


async def test_a_fork_asked_again_answers_as_it_did_even_when_closed() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        before = len(far.server.exports)
        fork = await far.workspace.fork(kind="worktree", label="t1")
        await fork.write_file("new.txt", b"dirty\n")
        result = await fork.conclude(description="my task")
        await fork.aclose()
        # Given back: the other side serves what it did before the fork.
        await eventually(lambda: len(far.server.exports) == before)

        assert await fork.conclude(description="again") == result
        await fork.discard()
        assert await fork.conclude(description="and again") == result

        unconcluded = await far.workspace.fork(kind="worktree", label="t2")
        await unconcluded.aclose()
        assert (await unconcluded.conclude(description="too late")).has_changes is False

    assert [fork.discarded for fork in fake.forks] == [False, True]


async def test_a_fork_that_was_not_saved_says_where_it_was_kept() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        fork = await far.workspace.fork(kind="worktree", label="t1")
        made = fake.forks[0]
        made.save_fails = True

        with pytest.raises(ForkNotSavedError, match="told not to save") as raised:
            await fork.conclude(description="my task")
        with pytest.raises(ForkNotSavedError):
            await fork.conclude(description="again")
        await fork.discard()

        assert raised.value.kept_at == (await made.info()).root
        assert made.discarded is False


def test_a_fork_not_saved_that_does_not_say_where_is_left_to_the_wire() -> None:
    kept = ForkNotSavedError("git refused", kept_at="/forks/t1\udcff")  # type: ignore[arg-type]
    reply = error_reply(kept)
    assert reply is not None
    back = error_raised(RemoteError(reply.code, reply.message, reply.data))
    assert isinstance(back, ForkNotSavedError)
    assert (str(back), back.kept_at) == ("git refused", "/forks/t1\udcff")

    assert error_raised(RemoteError("failed", "git refused", {"type": "ForkNotSavedError"})) is None


async def test_revoking_a_workspace_takes_back_its_forks_and_its_jobs() -> None:
    fake = with_jobs()
    served = WorkspaceServer(fake)
    near, far = memory_link_pair()
    acceptor = Acceptor(version="v", roots={WORKSPACE.name: lambda _: Served(served, WORKSPACE)})
    await acceptor.accept(far)
    client, stub = await connect(near, version="v", want=WORKSPACE)
    workspace = RemoteWorkspace(stub)
    fork = await workspace.fork(kind="worktree", label="t1")
    job = await workspace.start_job(JobSpec(label="server", argv=RUNS_ON))
    in_fork = await fork.start_job(JobSpec(label="in the fork", argv=RUNS_ON))

    await served.revoke()

    for refused in (
        workspace.fork(kind="worktree", label="t2"),
        workspace.start_job(JobSpec(label="x", argv=RUNS_ON)),
        workspace.list_jobs(),
        workspace.watch_jobs(ListSink[JobInfo]()),
        fork.read_file("README.md"),
        fork.conclude(description="too late"),
        fork.discard(),
        job.info(),
        job.tail(max_bytes=10),
        job.wait(timeout=0),
        job.kill(),
        in_fork.kill(),
    ):
        with pytest.raises(PermissionError, match="lent for one call"):
            await refused
    # The fork went with the loan, and its job with it. The workspace's job is
    # the lender's, and ends when the lender closes its workspace.
    assert fake.forks[0].discarded is True
    assert [(await made.info()).status for made in fake.jobs] == ["running", "done"]
    await client.aclose()
    await acceptor.aclose()
    await no_stray_tasks()


@asynccontextmanager
async def lent(
    fake: Workspace, *, owned: bool = False
) -> AsyncIterator[tuple[WorkspaceServer, RemoteWorkspace]]:
    """A workspace served to a peer by a server the test can revoke."""
    served = WorkspaceServer(fake, owned=owned)
    near, far = memory_link_pair()
    acceptor = Acceptor(version="v", roots={WORKSPACE.name: lambda _: Served(served, WORKSPACE)})
    await acceptor.accept(far)
    client, stub = await connect(near, version="v", want=WORKSPACE)
    try:
        yield served, RemoteWorkspace(stub)
    finally:
        await client.aclose()
        await acceptor.aclose()
        await no_stray_tasks()


async def refused(*calls: Any) -> None:
    for call in calls:
        with pytest.raises(PermissionError, match="lent for one call"):
            await call


async def test_a_fork_that_is_over_serves_no_more_files() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        root = (await far.workspace.info()).root
        discarded = await far.workspace.fork(kind="worktree", label="t1")
        concluded = await far.workspace.fork(kind="worktree", label="t2")
        await concluded.write_file("new.txt", b"kept\n")
        await discarded.discard()
        result = await concluded.conclude(description="done")

        for fork in (discarded, concluded):
            # Not its own files, and not the parent's by their full path.
            for call in (
                fork.read_file("README.md"),
                fork.read_file(f"{root}/README.md"),
                fork.write_file(f"{root}/README.md", b"through a dead fork\n"),
                fork.info(),
                fork.exec(ExecSpec(command="true"), ListSink()),
                fork.start_job(JobSpec(label="late", argv=RUNS_ON)),
                fork.fork(kind="worktree", label="deeper"),
            ):
                with pytest.raises(WorkspaceClosedError, match="concluded or discarded"):
                    await call
        # The two calls that end a fork still answer.
        assert await concluded.conclude(description="again") == result
        await discarded.discard()

    assert (await fake.read_file("README.md")).data == b"hello\n"
    assert fake.jobs == []


async def test_revoking_reaches_a_fork_that_was_concluded_or_discarded() -> None:
    fake = with_jobs()
    async with lent(fake) as (served, workspace):
        root = (await workspace.info()).root
        discarded = await workspace.fork(kind="worktree", label="t1")
        concluded = await workspace.fork(kind="worktree", label="t2")
        jobs = [
            await fork.start_job(JobSpec(label="in a fork", argv=RUNS_ON))
            for fork in (discarded, concluded)
        ]
        # Persisted, so that they outlive their forks and only the holds go.
        for job in jobs:
            await job.persist()
        await discarded.discard()
        await concluded.conclude(description="done")

        await served.revoke()

        for fork in (discarded, concluded):
            await refused(
                fork.read_file(f"{root}/README.md"),
                fork.write_file(f"{root}/README.md", b"after the loan\n"),
                fork.start_job(JobSpec(label="late", argv=RUNS_ON)),
            )
        await refused(*(job.info() for job in jobs), *(job.kill() for job in jobs))
    assert (await fake.read_file("README.md")).data == b"hello\n"
    assert [(await job.info()).status for job in fake.jobs] == ["running", "running"]


async def test_revoking_reaches_the_fork_of_a_fork_and_a_fork_let_go_of() -> None:
    fake = with_jobs()
    async with lent(fake) as (served, workspace):
        child = await workspace.fork(kind="worktree", label="child")
        grandchild = await child.fork(kind="worktree", label="grandchild")
        deep_job = await grandchild.start_job(JobSpec(label="deep", argv=RUNS_ON))
        gone = await workspace.fork(kind="worktree", label="gone")
        orphan_job = await gone.start_job(JobSpec(label="orphan", argv=RUNS_ON))
        for job in (deep_job, orphan_job):
            await job.persist()
        # The peer gives the fork back and keeps the hold on its job.
        await gone.aclose()
        await eventually(lambda: len(served._forks) == 1)

        await served.revoke()

        await refused(
            grandchild.read_file("README.md"),
            grandchild.write_file("README.md", b"after the loan\n"),
            grandchild.conclude(description="too late"),
            grandchild.fork(kind="worktree", label="deeper"),
            deep_job.info(),
            deep_job.kill(),
            orphan_job.info(),
            orphan_job.kill(),
            child.read_file("README.md"),
        )
    made = fake.forks[0]
    assert isinstance(made, FakeFork)
    deepest = made.forks[0]
    assert isinstance(deepest, FakeFork)
    assert (made.discarded, deepest.discarded, deepest.concluded) == (True, True, None)
    assert [(await job.info()).status for job in fake.jobs] == ["running", "running"]


async def test_a_fork_that_will_not_close_leaves_no_other_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = with_jobs()
    async with lent(fake) as (served, workspace):
        child = await workspace.fork(kind="worktree", label="child")
        grandchild = await child.fork(kind="worktree", label="grandchild")
        sibling = await workspace.fork(kind="worktree", label="sibling")
        made, beside = fake.forks
        assert isinstance(made, FakeFork) and isinstance(beside, FakeFork)
        (deepest,) = made.forks

        async def wont_close() -> None:
            raise OSError("the worktree would not go")

        deepest.aclose = wont_close  # type: ignore[method-assign]

        # Not raised: the loan is over, and nobody could do anything about it.
        await served.revoke()

        await refused(
            child.read_file("README.md"),
            grandchild.read_file("README.md"),
            sibling.read_file("README.md"),
        )
        # The fork above the one that failed is closed all the same, and none is kept.
        assert (made.discarded, beside.discarded) == (True, True)
        assert served._forks == set()
    assert "the worktree would not go" in caplog.text


class SlowWorkspace(FakeWorkspace):
    """One whose `start_job` and `aclose` each wait until a test lets them go."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.entered = asyncio.Event()
        self.go = asyncio.Event()
        self.closing = asyncio.Event()
        self.close_now = asyncio.Event()
        self.close_now.set()

    async def start_job(self, spec: JobSpec) -> Any:
        self.entered.set()
        await self.go.wait()
        return await super().start_job(spec)

    async def aclose(self) -> None:
        self.closing.set()
        await self.close_now.wait()
        await super().aclose()


async def test_a_job_started_while_the_workspace_is_revoked_gives_no_hold() -> None:
    fake = SlowWorkspace()
    fake.script(RUNS_ON, output="started", hangs=True)
    async with lent(fake) as (served, workspace):
        starting = asyncio.ensure_future(workspace.start_job(JobSpec(label="x", argv=RUNS_ON)))
        await fake.entered.wait()

        await served.revoke()
        fake.go.set()

        # The call was let in before the loan ended, and returns after it.
        try:
            job = await starting
        except PermissionError:
            return
        await refused(job.info(), job.tail(max_bytes=10), job.wait(timeout=0), job.kill())
    assert (await fake.jobs[0].info()).status == "running"


async def test_a_job_started_while_a_lent_workspace_closes_is_ended() -> None:
    fake = SlowWorkspace()
    fake.script(RUNS_ON, output="started", hangs=True)
    served = WorkspaceServer(fake, lent=True, jobs_close_grace=0.1)
    starting = asyncio.ensure_future(served.start_job(JobSpec(label="x", argv=RUNS_ON)))
    await fake.entered.wait()

    await served.aclose()
    fake.go.set()

    # The caller is told the job did not start, so it does not run.
    with pytest.raises(WorkspaceClosedError):
        await starting
    assert (await fake.jobs[0].info()).status == "done"


async def test_nothing_is_served_while_a_workspace_is_being_revoked() -> None:
    fake = SlowWorkspace({"a.txt": "hello"}, forkable=True)
    fake.script(RUNS_ON, output="started", hangs=True)
    fake.go.set()
    async with lent(fake, owned=True) as (served, workspace):
        fork = await workspace.fork(kind="worktree", label="t1")
        job = await workspace.start_job(JobSpec(label="x", argv=RUNS_ON))
        fake.close_now.clear()
        revoking = asyncio.ensure_future(served.revoke())
        await fake.closing.wait()
        assert not revoking.done()

        await refused(
            workspace.read_file("a.txt"),
            workspace.write_file("a.txt", b"during"),
            workspace.fork(kind="worktree", label="t2"),
            fork.read_file("a.txt"),
            fork.conclude(description="during"),
            job.kill(),
        )
        fake.close_now.set()
        await revoking
    assert (await fake.read_file("a.txt")).data == b"hello"
    assert len(fake.forks) == 1


class WontClose(FakeWorkspace):
    async def aclose(self) -> None:
        raise OSError("the workspace would not close")


async def test_a_revoke_that_fails_has_still_taken_the_workspace_back() -> None:
    fake = WontClose({"a.txt": "hello"})
    async with lent(fake, owned=True) as (served, workspace):
        with pytest.raises(OSError, match="would not close"):
            await served.revoke()

        await refused(workspace.read_file("a.txt"), workspace.write_file("a.txt", b"after"))
    assert (await fake.read_file("a.txt")).data == b"hello"


async def test_a_fork_that_was_discarded_is_not_asked_again() -> None:
    fake = with_jobs()
    async with remote(fake) as far:
        fork = await far.workspace.fork(kind="worktree", label="t1")
        await fork.discard()
        sent = far.client._next_call_id

        await fork.discard()
        assert await fork.conclude(description="after") == ForkResult(has_changes=False)

        assert far.client._next_call_id == sent


class NeverEndingProcess:
    async def wait(self) -> ExecStatus:
        return ExecStatus(exit_code=0, timed_out=False, killed=False, duration_seconds=0.0)

    async def kill(self, how: str = "kill") -> None:
        return None


class NeverEndingWorkspace:
    """A far side whose commands finish and keep their output open, never ending it."""

    def __init__(self) -> None:
        self.kept: list[object] = []

    async def exec(self, spec: ExecSpec, output: Any, *, stderr: Any = None) -> Any:
        # Held, so that letting go does not end it either.
        self.kept.append(output)
        await output.put(b"some of it")
        return NeverEndingProcess()

    async def aclose(self) -> None:
        return None


async def test_a_kill_still_stops_the_wait_for_output_that_never_ends() -> None:
    near, far = await socketpair_links()
    served = NeverEndingWorkspace()
    acceptor = Acceptor(
        version=wire_version(), roots={WORKSPACE.name: lambda _: Served(served, WORKSPACE)}
    )
    server = await acceptor.accept(far)
    assert server is not None
    client, stub = await connect(near, version=wire_version(), want=WORKSPACE)
    try:
        workspace = RemoteWorkspace(stub)
        output: ListSink[bytes] = ListSink()
        process = await workspace.exec(ExecSpec(command="true"), output)
        waiting = asyncio.ensure_future(process.wait())
        await eventually(lambda: output.items == [b"some of it"])
        await asyncio.sleep(0.2)
        # The status is in, and the end of the output is waited for.
        assert not waiting.done()

        # As a tool does when it is cancelled: kill, and wait for the status.
        await process.kill()
        status = await asyncio.wait_for(waiting, 10)
        assert status.exit_code == 0
        assert not output.ended
    finally:
        await client.aclose()
        await acceptor.aclose()
        await server.wait_closed()
        await no_stray_tasks()
