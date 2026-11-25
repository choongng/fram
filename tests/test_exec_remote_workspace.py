"""`RemoteWorkspace` and `WorkspaceServer`: what the conformance suite cannot see.

That suite holds a remote workspace to everything a workspace must do. Here
are the parts that only exist because there is a connection: what happens to
a command when the connection ends, how a large read is cut into pieces, how
an exception keeps its type on the way across.
"""

from __future__ import annotations

import errno
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tau_exec import (
    ExecSpec,
    ListSink,
    LocalWorkspace,
    OutputStreamError,
    ToolInputError,
    Workspace,
    WorkspaceClosedError,
)
from tau_exec.remote import (
    OUTPUT_ITEM_BYTES,
    READ_ATTEMPTS,
    TRAVELLING_ERRORS,
    WORKSPACE,
    RemoteWorkspace,
    WorkspaceServer,
    error_raised,
    error_reply,
    wire_version,
)
from tau_exec.testing import FakeWorkspace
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
