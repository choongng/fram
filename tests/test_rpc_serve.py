"""`tau serve`: the socket, who may connect to it, and what a connection is."""

import ast
import contextlib
import json
import os
import signal
import socket
import stat
import subprocess
import sys
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import anyio
import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta
from rpc_helpers import ClientModel, GatedProvider
from serve_helpers import SocketClient, attach, follow, serving, short_directory
from tau_agent import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, rpc, rpc_serve
from tau_coding.rpc import RpcCore
from tau_coding.rpc_serve import (
    ServeError,
    ServeOptions,
    bind_socket,
    peer_uid,
    prepare_private_dir,
    write_token_file,
)
from test_rpc_attach import load_session, tool_turn_streams
from test_rpc_roles import ask_before_each_turn, is_dialog


@pytest.fixture
def short_tmp() -> Iterator[Path]:
    with short_directory() as directory:
        yield directory


def _one_reply(text: str) -> list[object]:
    return [
        assistant_start(model="fake"),
        text_delta(text),
        assistant_done(AssistantMessage(content=text, model="fake")),
    ]


async def _session(tmp_path: Path, *replies: str) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([_one_reply(reply) for reply in replies]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            session_id="s1",
        )
    )


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.mark.anyio
async def test_the_default_socket_is_private_and_is_removed_at_the_end(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_HOME", str(short_tmp / "home"))
    session = await _session(tmp_path)

    async with serving(session, ServeOptions()) as info:
        assert info.socket_path == short_tmp / "home" / "serve" / "s1.sock"
        assert stat.S_ISSOCK(os.lstat(info.socket_path).st_mode)
        assert _mode(info.socket_path) == 0o600
        assert _mode(info.socket_path.parent) == 0o700
        assert info.ready_record()["socket"] == str(info.socket_path)

    assert not info.socket_path.exists()


def test_a_private_directory_is_tightened_and_a_symlink_refused(short_tmp: Path) -> None:
    loose = short_tmp / "loose"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    prepare_private_dir(loose)
    assert _mode(loose) == 0o700

    link = short_tmp / "link"
    link.symlink_to(loose)
    with pytest.raises(ServeError, match="not a directory"):
        prepare_private_dir(link)


def test_a_directory_of_another_user_is_refused(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)
    with pytest.raises(ServeError, match="another user"):
        prepare_private_dir(short_tmp)


@pytest.mark.anyio
async def test_a_turn_runs_over_the_socket_and_the_session_outlives_the_connection(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await _session(tmp_path, "one", "two")

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        first = await SocketClient.connect(info.socket_path)
        assert (await first.request({"type": "prompt", "message": "hi"}))["success"] is True
        await first.read_until(lambda record: record["type"] == "agent_settled")
        seqs = [record["seq"] for record in first.events]
        # Number 1 said that this client drives, to the clients before it.
        assert seqs == list(range(2, len(seqs) + 2))
        await first.aclose()

        second = await SocketClient.connect(info.socket_path)
        state = await second.request({"type": "get_state"})
        assert state["data"]["messageCount"] == 2  # type: ignore[index]
        assert state["seq"] > seqs[-1]  # type: ignore[operator]
        assert (await second.request({"type": "prompt", "message": "again"}))["success"] is True
        settled = await second.read_until(lambda record: record["type"] == "agent_settled")
        assert settled["seq"] > seqs[-1]  # type: ignore[operator]
        await second.aclose()

    assert [message.role for message in session.messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_the_peer_of_a_socket_is_known_to_be_this_user() -> None:
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert peer_uid(ours) == os.geteuid()
    finally:
        ours.close()
        theirs.close()


@pytest.mark.anyio
@pytest.mark.parametrize("claimed", [None, "other"])
async def test_a_peer_that_is_not_this_user_is_dropped_unread(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch, claimed: str | None
) -> None:
    uid = None if claimed is None else os.geteuid() + 1
    monkeypatch.setattr(rpc_serve, "peer_uid", lambda connection: uid)
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        client = await SocketClient.connect(info.socket_path)
        with contextlib.suppress(anyio.BrokenResourceError):
            await client.send({"type": "get_state", "id": "a"})
        assert await client.read() is None
        await client.aclose()


def test_the_token_file_is_private_from_the_start_and_replaces_what_was_there(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = short_tmp / "token"
    path.write_text("old\n")
    os.chmod(path, 0o644)
    modes: list[int] = []
    real_replace = os.replace

    def watching_replace(source: str, target: Path) -> None:
        # The token is already in the file here, under its temporary name.
        modes.append(_mode(Path(source)))
        assert Path(source).parent == target.parent
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", watching_replace)

    token = write_token_file(path)

    assert modes == [0o600]
    assert _mode(path) == 0o600
    assert path.read_text() == token + "\n"
    assert len(token) >= 43
    assert token != write_token_file(path)
    assert sorted(item.name for item in short_tmp.iterdir()) == ["token"]


@pytest.mark.anyio
async def test_with_a_token_file_a_connection_must_present_the_token_first(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await _session(tmp_path, "one")
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")

    async with serving(session, options) as info:
        assert info.token_file == short_tmp / "token"
        assert _mode(info.token_file) == 0o600
        token = info.token_file.read_text().strip()

        idle = await SocketClient.connect(info.socket_path)

        for presented in ({}, {"token": "wrong"}, {"token": token + "x"}, {"token": 7}):
            refused = await SocketClient.connect(info.socket_path)
            await refused.send({"type": "get_messages", "id": "a", **presented})
            reply = await refused.read()
            assert reply is not None
            assert reply["success"] is False
            assert reply["command"] == "get_messages"
            assert "token" in str(reply["error"])
            assert "data" not in reply
            assert await refused.read() is None
            await refused.aclose()

        client = await SocketClient.connect(info.socket_path)
        first = await client.request({"type": "prompt", "message": "hi", "token": token})
        assert first["success"] is True
        await client.read_until(lambda record: record["type"] == "agent_settled")
        # Only the first command needs it.
        assert (await client.request({"type": "get_state"}))["success"] is True
        await client.aclose()

        # A connection that has not presented the token was sent none of that.
        await idle.send({"type": "get_state", "id": "late"})
        reply = await idle.read()
        assert reply is not None and reply["success"] is False
        assert idle.records == [reply]
        await idle.aclose()

    assert not (short_tmp / "token").exists()


_HOSTILE_LINES = {
    "nested": "[" * 200_000,
    "digits": '{"type":"get_state","id":' + "9" * 5000 + "}",
    "nan": '{"type":"get_state","id":NaN}',
    "infinity": '{"type":"get_state","id":1e999}',
    "surrogate": '{"type":"get_state","id":"half \\ud800 pair"}',
    "surrogate-type": '{"type":"\\udfff","id":"x"}',
    "surrogate-token": '{"type":"get_state","token":"\\ud800"}',
    "deep-id": '{"type":"get_state","id":' + "[" * 5000 + "]" * 5000 + "}",
    "deep-id-that-parses": '{"type":"get_state","id":' + "[" * 400 + "]" * 400 + "}",
}


async def _strict_reply(client: SocketClient) -> dict[str, object] | None:
    """Read one record, which must be UTF-8 and JSON by the letter."""

    def refuse(constant: str) -> object:
        raise AssertionError(f"{constant} is not JSON")

    record = await client.read()
    if record is not None:
        json.loads(json.dumps(record), parse_constant=refuse)
    return record


@pytest.mark.anyio
@pytest.mark.parametrize("line", list(_HOSTILE_LINES.values()), ids=list(_HOSTILE_LINES))
@pytest.mark.parametrize("authenticated", [False, True], ids=["before-auth", "after-auth"])
async def test_no_line_a_client_sends_ends_the_server_or_another_connection(
    tmp_path: Path, short_tmp: Path, line: str, authenticated: bool
) -> None:
    session = await _session(tmp_path)
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")

    async with serving(session, options) as info:
        assert info.token_file is not None
        token = info.token_file.read_text().strip()
        bystander = await SocketClient.connect(info.socket_path)
        assert (await bystander.request({"type": "get_state", "token": token}))["success"]

        hostile = await SocketClient.connect(info.socket_path)
        if authenticated:
            assert (await hostile.request({"type": "get_state", "token": token}))["success"]
        await hostile.send_line(line)
        reply = await _strict_reply(hostile)
        if authenticated:
            # It is answered, and the connection goes on.
            assert reply is not None and reply["type"] == "response"
            assert (await hostile.request({"type": "get_state"}))["success"]
        else:
            # It carried no token: it is refused, and told nothing else.
            assert reply is not None and reply["success"] is False
            assert "token" in str(reply["error"])
            assert await hostile.read() is None
        await hostile.aclose()

        assert (await bystander.request({"type": "get_state"}))["success"]
        late = await SocketClient.connect(info.socket_path)
        assert (await late.request({"type": "get_state", "token": token}))["success"]
        await late.aclose()
        await bystander.aclose()


@pytest.mark.anyio
async def test_a_connection_that_fails_is_dropped_and_the_rest_go_on(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path)
    handle = RpcCore.handle

    async def failing(self: RpcCore, client: object, command: dict[str, object]) -> None:
        if command.get("type") == "explode":
            raise RuntimeError("a bug in the server")
        await handle(self, client, command)  # type: ignore[arg-type]

    monkeypatch.setattr(RpcCore, "handle", failing)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        bystander = await SocketClient.connect(info.socket_path)
        assert (await bystander.request({"type": "get_state"}))["success"]

        unlucky = await SocketClient.connect(info.socket_path)
        await unlucky.send({"type": "explode"})
        assert await unlucky.read() is None
        await unlucky.aclose()

        assert (await bystander.request({"type": "get_state"}))["success"]
        late = await SocketClient.connect(info.socket_path)
        assert (await late.request({"type": "get_state"}))["success"]
        await late.aclose()
        await bystander.aclose()


@pytest.mark.anyio
async def test_a_socket_in_use_is_left_alone_and_a_dead_one_is_replaced(
    tmp_path: Path, short_tmp: Path
) -> None:
    path = short_tmp / "s.sock"
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=path)):
        with pytest.raises(ServeError, match="already listening"):
            await bind_socket(path)
        assert stat.S_ISSOCK(os.lstat(path).st_mode)

    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(path))
    dead.close()
    listener = await bind_socket(path)
    await listener.aclose()
    assert _mode(path) == 0o600
    path.unlink()

    path.write_text("not a socket")
    with pytest.raises(ServeError, match="not a socket"):
        await bind_socket(path)
    assert path.read_text() == "not a socket"

    with pytest.raises(ServeError, match="too long"):
        await bind_socket(short_tmp / ("x" * 120))


@pytest.mark.anyio
async def test_a_second_server_on_one_path_is_refused_and_takes_nothing_away(
    tmp_path: Path, short_tmp: Path
) -> None:
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")
    first = await _session(tmp_path)
    (tmp_path / "second").mkdir()
    second = await _session(tmp_path / "second")

    async with serving(first, options) as info:
        assert info.token_file is not None
        token = info.token_file.read_text()
        made = os.lstat(info.socket_path).st_ino

        with pytest.raises(ServeError, match="already listening"):
            await rpc_serve.serve_session(second, options)

        # The one that lost left the winner's socket and token as they were.
        assert os.lstat(info.socket_path).st_ino == made
        assert info.token_file.read_text() == token
        client = await SocketClient.connect(info.socket_path)
        reply = await client.request({"type": "get_state", "token": token.strip()})
        assert reply["success"] is True
        await client.aclose()

    assert sorted(item.name for item in short_tmp.iterdir()) == []

    # The path is free again.
    async with serving(second, options) as info:
        assert stat.S_ISSOCK(os.lstat(info.socket_path).st_mode)


@pytest.mark.anyio
@pytest.mark.parametrize("taken", ["by a server", "by a file"])
async def test_run_serve_says_why_it_cannot_start_and_closes_the_session(
    tmp_path: Path, short_tmp: Path, taken: str
) -> None:
    options = ServeOptions(socket_path=short_tmp / "s.sock")
    (tmp_path / "second").mkdir()
    session = await _session(tmp_path / "second")
    closed: list[bool] = []
    close = session.aclose

    async def aclose() -> None:
        closed.append(True)
        await close()

    session.aclose = aclose  # type: ignore[method-assign]

    async with contextlib.AsyncExitStack() as stack:
        if taken == "by a server":
            await stack.enter_async_context(serving(await _session(tmp_path), options))
            expected = "already listening"
        else:
            (short_tmp / "s.sock").write_text("not a socket")
            expected = "is not a socket"
        # The error itself, which the CLI shows in one line, and not a group.
        with pytest.raises(ServeError, match=expected):
            await rpc_serve.run_serve(session, options)
    assert closed == [True]


@pytest.mark.anyio
async def test_a_server_removes_only_the_socket_and_the_token_it_made(
    tmp_path: Path, short_tmp: Path
) -> None:
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")
    session = await _session(tmp_path)

    async with serving(session, options) as info:
        assert info.token_file is not None
        # Somebody else's files are at the paths by the time the server ends.
        info.socket_path.unlink()
        other = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        other.bind(str(info.socket_path))
        info.token_file.write_text("another token\n")

    other.close()
    assert stat.S_ISSOCK(os.lstat(short_tmp / "s.sock").st_mode)
    assert (short_tmp / "token").read_text() == "another token\n"
    assert not (short_tmp / "s.sock.lock").exists()


def test_a_lock_taken_on_a_file_removed_meanwhile_is_taken_again(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    path = short_tmp / "s.sock"
    lock = short_tmp / "s.sock.lock"
    flock = fcntl.flock
    removed = []
    held: list[int] = []

    def flock_after_the_holder_left(descriptor: int, operation: int) -> None:
        # A server on its way out removes the lock file between our opening
        # it and our locking it.
        if not removed:
            removed.append(os.fstat(descriptor).st_ino)
            # Keep the removed file open, so that its inode number is not
            # handed to the file made in its place, as ext4 is apt to do.
            held.append(os.open(lock, os.O_RDONLY))
            lock.unlink()
        flock(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", flock_after_the_holder_left)
    claim = rpc_serve._Claim(path)

    # What it holds is the lock on the file now at the path, not on that one.
    assert removed and os.lstat(lock).st_ino != removed[0]
    with pytest.raises(ServeError, match="already listening"):
        rpc_serve._Claim(path)
    claim.release()
    os.close(held[0])


def test_a_lock_on_a_file_that_was_removed_is_not_taken_for_the_lock(short_tmp: Path) -> None:
    path = short_tmp / "s.sock"
    first = rpc_serve._Claim(path)
    with pytest.raises(ServeError, match="already listening"):
        rpc_serve._Claim(path)
    assert _mode(short_tmp / "s.sock.lock") == 0o600
    first.release()
    assert not (short_tmp / "s.sock.lock").exists()
    second = rpc_serve._Claim(path)
    with pytest.raises(ServeError, match="already listening"):
        rpc_serve._Claim(path)
    second.release()


@pytest.mark.anyio
@pytest.mark.parametrize("option", ["socket_path", "token_file"])
@pytest.mark.parametrize("fault", ["writable", "foreign", "missing"])
async def test_a_path_in_a_directory_others_can_write_to_is_refused(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch, option: str, fault: str
) -> None:
    session = await _session(tmp_path)
    shared = short_tmp / "shared"
    paths = {"socket_path": short_tmp / "s.sock", "token_file": short_tmp / "token"}
    paths[option] = shared / "file"
    if fault != "missing":
        shared.mkdir()
    if fault == "writable":
        # As `/tmp` is: the sticky bit does not make it safe.
        os.chmod(shared, 0o1777)
    if fault == "foreign":
        owner = os.stat(shared).st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1)
        os.chmod(short_tmp, 0o700)
        paths = {option: paths[option]}

    with pytest.raises(ServeError, match="other users|another user|Cannot use"):
        await rpc_serve.serve_session(session, ServeOptions(**paths))  # type: ignore[arg-type]

    assert [item.name for item in short_tmp.iterdir() if item.name != "shared"] == []
    assert not shared.exists() or list(shared.iterdir()) == []


class _Named:
    def __init__(self, name: str, members: list[str]) -> None:
        self.gr_name = self.pw_name = name
        self.gr_mem = members


@pytest.mark.parametrize(
    ("group", "members", "process_gid", "private"),
    [
        ("me", [], None, True),
        ("staff", [], None, False),
        ("me", ["someone"], None, False),
        ("me", [], 1, False),
    ],
    ids=["private", "another-name", "has-members", "not-our-group"],
)
def test_a_group_writable_directory_is_safe_only_with_a_group_of_ones_own(
    short_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str,
    members: list[str],
    process_gid: int | None,
    private: bool,
) -> None:
    import grp
    import pwd

    # What a umask of 002 makes of every directory.
    shared = short_tmp / "project"
    shared.mkdir()
    os.chmod(shared, 0o775)
    gid = os.stat(shared).st_gid
    monkeypatch.setattr(os, "getgid", lambda: gid if process_gid is None else gid + process_gid)
    monkeypatch.setattr(grp, "getgrgid", lambda _: _Named(group, members))
    monkeypatch.setattr(pwd, "getpwuid", lambda _: _Named("me", []))

    if private:
        rpc_serve.require_private_parent(shared / "s.sock")
    else:
        with pytest.raises(ServeError, match="chmod g-w .*project"):
            rpc_serve.require_private_parent(shared / "s.sock")
    # Whatever the group is, a directory anyone may write to is refused.
    os.chmod(shared, 0o777)
    with pytest.raises(ServeError, match="other users"):
        rpc_serve.require_private_parent(shared / "s.sock")


def test_a_group_nobody_can_name_is_not_ones_own(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import grp

    def unknown(gid: int) -> object:
        raise KeyError(gid)

    os.chmod(short_tmp, 0o770)
    monkeypatch.setattr(grp, "getgrgid", unknown)
    with pytest.raises(ServeError, match="chmod g-w"):
        rpc_serve.require_private_parent(short_tmp / "s.sock")


def test_tmp_is_no_place_for_a_socket() -> None:
    with pytest.raises(ServeError, match="other users|another user"):
        rpc_serve.require_private_parent(Path("/tmp/x.sock"))


@pytest.mark.anyio
async def test_a_client_that_does_not_read_is_cut_off(short_tmp: Path) -> None:
    path = short_tmp / "s.sock"
    accepted: list[rpc_serve._SocketLines] = []
    done = anyio.Event()

    async def handle(stream: anyio.abc.SocketStream) -> None:
        lines = rpc_serve._SocketLines(stream, queue_size=2)
        accepted.append(lines)
        for number in range(4):
            lines.write_line(f'{{"n":{number}}}')
        done.set()
        await anyio.sleep_forever()

    listener = await bind_socket(path)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(listener.serve, handle)
        client = await SocketClient.connect(path)
        await done.wait()
        assert await client.read() is None
        await client.aclose()
        tasks.cancel_scope.cancel()
    await listener.aclose()


@pytest.mark.anyio
async def test_a_client_that_lets_too_many_characters_pile_up_is_cut_off(
    short_tmp: Path,
) -> None:
    path = short_tmp / "s.sock"
    done = anyio.Event()

    async def handle(stream: anyio.abc.SocketStream) -> None:
        # Room for many records, but not for their size.
        lines = rpc_serve._SocketLines(stream, queue_size=1000, max_chars=100)
        for number in range(4):
            lines.write_line(json.dumps({"n": number, "pad": "x" * 30}))
        done.set()
        await anyio.sleep_forever()

    listener = await bind_socket(path)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(listener.serve, handle)
        client = await SocketClient.connect(path)
        await done.wait()
        assert await client.read() is None
        await client.aclose()
        tasks.cancel_scope.cancel()
    await listener.aclose()


@pytest.mark.anyio
async def test_records_sent_make_room_for_more(short_tmp: Path) -> None:
    path = short_tmp / "s.sock"

    async def handle(stream: anyio.abc.SocketStream) -> None:
        lines = rpc_serve._SocketLines(stream, queue_size=1000, max_chars=100)
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(lines.pump)
            for number in range(20):
                lines.write_line(json.dumps({"n": number, "pad": "x" * 30}))
                # Sent before the next is queued: never more than one waits.
                await anyio.sleep(0.01)
            lines.finish()

    listener = await bind_socket(path)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(listener.serve, handle)
        client = await SocketClient.connect(path)
        numbers = [(await client.read_until(lambda record: True))["n"] for _ in range(20)]
        assert numbers == list(range(20))
        await client.aclose()
        tasks.cancel_scope.cancel()
    await listener.aclose()


def _note_cancellation(monkeypatch: pytest.MonkeyPatch, name: str, cancelled: list[str]) -> None:
    """Wrap one `_SocketLines` method so that a cancellation of it is noted."""
    method = getattr(rpc_serve._SocketLines, name)

    async def noted(self: rpc_serve._SocketLines) -> object:
        try:
            return await method(self)
        except anyio.get_cancelled_exc_class():
            cancelled.append(name)
            raise

    monkeypatch.setattr(rpc_serve._SocketLines, name, noted)


@pytest.mark.anyio
async def test_time_limits_cut_a_client_off_and_cancel_no_reader_or_writer(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rpc_serve, "_AUTH_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(rpc_serve, "_DRAIN_TIMEOUT_SECONDS", 0.2)
    cancelled: list[str] = []
    _note_cancellation(monkeypatch, "read_line", cancelled)
    _note_cancellation(monkeypatch, "pump", cancelled)
    session = await _session(tmp_path)
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")

    async with serving(session, options) as info:
        token = (short_tmp / "token").read_text().strip()
        # Says nothing, and is cut off when its time to authenticate is up.
        silent = await SocketClient.connect(info.socket_path)
        assert await silent.read() is None
        await silent.aclose()

        # Asks for more than it reads, and stops sending: what is left queued
        # for it when its commands are done has its time to go out, and then
        # the client is cut off.
        stuck = await SocketClient.connect(info.socket_path)
        command = json.dumps({"type": "get_state", "token": token})
        await stuck.send_line("\n".join([command] * 1000))
        await stuck._stream.send_eof()
        await anyio.sleep(1.0)
        with anyio.fail_after(5):
            while (await stuck.read()) is not None:
                pass
        assert len(stuck.records) < 1000
        await stuck.aclose()

    assert cancelled == []


def test_serving_opens_no_network_listener() -> None:
    """The server listens on a Unix socket and on nothing else."""
    source = Path(rpc_serve.__file__).read_text()
    names = {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    assert "create_unix_listener" in names
    assert not names & {
        "AF_INET",
        "AF_INET6",
        "create_tcp_listener",
        "create_udp_socket",
        "start_server",
        "create_server",
    }


@pytest.mark.anyio
@pytest.mark.parametrize("resume", [True, False], ids=["with-seq", "without-seq"])
@pytest.mark.parametrize("held_at", range(9))
async def test_a_client_that_drops_in_a_turn_and_attaches_again_converges(
    tmp_path: Path, short_tmp: Path, held_at: int, resume: bool
) -> None:
    """The exit test of step A3, at every point of a turn with a tool call.

    The client leaves as soon as its prompt is accepted. The turn runs on to
    the point where the provider is held, and there the client comes back:
    with the `seq` it last saw, to be replayed what it missed, or without one,
    for a snapshot. Its transcript at the end is the session's.
    """
    provider = GatedProvider(tool_turn_streams())
    assert provider.event_count == 9
    provider.hold_before(held_at)
    session = await load_session(tmp_path, provider)
    model = ClientModel()

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        client = await SocketClient.connect(info.socket_path)
        assert await attach(client, model, resume=resume) == "snapshot"
        await client.send({"type": "prompt", "message": "hi", "id": "p"})
        await follow(client, model, lambda record: record.get("id") == "p")
        await client.aclose()

        with anyio.fail_after(5):
            await provider.held.wait()
        assert session.messages  # the turn went on with nobody attached

        client = await SocketClient.connect(info.socket_path)
        assert await attach(client, model, resume=resume) == ("replay" if resume else "snapshot")
        provider.release()
        await follow(client, model, lambda record: record["type"] == "agent_settled")
        await client.send({"type": "get_messages", "id": "m"})
        final = await follow(client, model, lambda record: record.get("id") == "m")
        await client.aclose()

    assert model.messages == final["data"]["messages"]  # type: ignore[index]
    assert [message["role"] for message in model.messages] == [  # type: ignore[index]
        "user",
        "assistant",
        "toolResult",
        "assistant",
    ]
    assert len(session.messages) == 4
    assert model.resets == 0


@pytest.mark.anyio
async def test_linger_ends_a_server_nobody_is_using(tmp_path: Path, short_tmp: Path) -> None:
    provider = GatedProvider(tool_turn_streams())
    provider.hold_before(2)
    session = await load_session(tmp_path, provider)
    path = short_tmp / "s.sock"
    finished = anyio.Event()

    async def run() -> None:
        await rpc_serve.serve_session(session, ServeOptions(socket_path=path, linger=0.2))
        finished.set()

    async with anyio.create_task_group() as tasks:
        with anyio.fail_after(10):
            tasks.start_soon(run)
            while not path.exists():
                await anyio.sleep(0.01)
            client = await SocketClient.connect(path)
            # A connected client keeps it up, however quiet.
            await anyio.sleep(0.5)
            assert (await client.request({"type": "prompt", "message": "hi"}))["success"] is True
            await provider.held.wait()
            await client.aclose()
            # So does a run, with nobody connected.
            await anyio.sleep(0.5)
            assert not finished.is_set()
            provider.release()
            await finished.wait()

    assert len(session.messages) == 4
    assert not path.exists()


@pytest.mark.anyio
async def test_linger_starts_again_when_a_client_comes_and_goes_between_two_looks() -> None:
    stop = anyio.Event()
    started = anyio.current_time()
    changed = [started]

    async with anyio.create_task_group() as tasks:
        # It looks every 0.1 seconds; nobody is there when it does.
        tasks.start_soon(rpc_serve._stop_when_idle, stop, 0.4, lambda: False, lambda: changed[0])
        await anyio.sleep(0.25)
        changed[0] = anyio.current_time()
        with anyio.fail_after(5):
            await stop.wait()

    assert anyio.current_time() - changed[0] >= 0.4


@pytest.mark.anyio
async def test_linger_counts_from_the_last_client_to_leave(tmp_path: Path, short_tmp: Path) -> None:
    session = await _session(tmp_path)
    path = short_tmp / "s.sock"
    finished = anyio.Event()
    left = 0.0

    async def run() -> None:
        await rpc_serve.serve_session(session, ServeOptions(socket_path=path, linger=0.4))
        finished.set()

    async with anyio.create_task_group() as tasks:
        with anyio.fail_after(10):
            tasks.start_soon(run)
            while not path.exists():
                await anyio.sleep(0.01)
            for _ in range(4):
                # Each visit is shorter than the time between two looks.
                await anyio.sleep(0.15)
                client = await SocketClient.connect(path)
                assert (await client.request({"type": "get_state"}))["success"] is True
                await client.aclose()
                left = anyio.current_time()
                assert not finished.is_set()
            await finished.wait()

    assert anyio.current_time() - left >= 0.35


_SERVE_SCRIPT = """
import sys
from pathlib import Path

import anyio

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.rpc_serve import ServeOptions, run_serve


async def main() -> None:
    work = Path(sys.argv[1])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(work / "session.jsonl"),
            cwd=work,
            session_id="s1",
        )
    )
    await run_serve(
        session, ServeOptions(socket_path=work / "s.sock", token_file=work / "token")
    )


anyio.run(main)
"""


@pytest.mark.parametrize("signal_number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_stops_the_server_and_removes_what_it_made(
    short_tmp: Path, signal_number: signal.Signals
) -> None:
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE_SCRIPT, str(short_tmp)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout is not None
        ready = json.loads(server.stdout.readline())
        assert ready == {
            "type": "serve_ready",
            "socket": str(short_tmp / "s.sock"),
            "wireSocket": str(short_tmp / "s.sock.wire"),
            "tokenFile": str(short_tmp / "token"),
            "sessionId": "s1",
            "pid": server.pid,
        }
        token = (short_tmp / "token").read_text().strip()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(10)
            client.connect(ready["socket"])
            client.sendall(json.dumps({"type": "get_state", "token": token}).encode() + b"\n")
            reply = json.loads(client.makefile().readline())
            assert reply["success"] is True
            # Stopped with a client still connected.
            server.send_signal(signal_number)
            assert server.wait(timeout=20) == 0
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
    assert not (short_tmp / "s.sock").exists()
    assert not (short_tmp / "s.sock.wire").exists()
    assert not (short_tmp / "token").exists()


@pytest.mark.anyio
async def test_stopping_ends_a_run_whose_provider_has_stalled(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rpc, "RUN_STOP_GRACE_SECONDS", 1.0)
    provider = GatedProvider(tool_turn_streams())
    # Held between two chunks, and never let go: told to stop, the run would
    # wait for the next one for ever.
    provider.hold_before(2)
    session = await load_session(tmp_path, provider)
    path = short_tmp / "s.sock"
    stop = anyio.Event()
    ready = anyio.Event()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(
                partial(
                    rpc_serve.serve_session,
                    session,
                    ServeOptions(socket_path=path),
                    stop=stop,
                    on_ready=lambda info: ready.set(),
                )
            )
            await ready.wait()
            client = await SocketClient.connect(path)
            reply = await client.request({"type": "prompt", "message": "hi"})
            assert reply["success"] is True
            await provider.held.wait()
            stop.set()
            started = anyio.current_time()
            await anyio.sleep(0.5)
            # Still waiting for the run, and already letting nobody in.
            assert not path.exists()
            with pytest.raises(OSError):
                await anyio.connect_unix(path)
        elapsed = anyio.current_time() - started
    await client.aclose()
    assert elapsed < 1.0 + rpc_serve._DRAIN_TIMEOUT_SECONDS / 2
    assert sorted(item.name for item in short_tmp.iterdir()) == []


@pytest.mark.anyio
async def test_two_clients_one_forbidden_command_one_take_over(
    tmp_path: Path, short_tmp: Path
) -> None:
    """The test of step A4, over the socket and in the middle of a turn."""
    provider = GatedProvider(tool_turn_streams())
    provider.hold_before(2)
    session = await load_session(tmp_path, provider)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        driver = await SocketClient.connect(info.socket_path)
        watcher = await SocketClient.connect(info.socket_path)
        mine = (await driver.request({"type": "attach"}))["data"]
        theirs = (await watcher.request({"type": "attach"}))["data"]
        assert (mine["role"], theirs["role"]) == ("controller", "observer")  # type: ignore[index]
        assert theirs["controller"] == mine["clientId"]  # type: ignore[index]

        assert (await driver.request({"type": "prompt", "message": "hi"}))["success"] is True
        with anyio.fail_after(5):
            await provider.held.wait()

        # The forbidden command: an observer may not stop the turn.
        refused = await watcher.request({"type": "abort"})
        assert refused["success"] is False
        assert refused["error"] == "Only the controller may send abort; this client is an observer"

        # The take-over.
        taken = await watcher.request({"type": "control", "action": "take", "force": True})
        assert taken["data"]["role"] == "controller"  # type: ignore[index]
        told = await driver.read_until(lambda record: record["type"] == "control_changed")
        assert told["controller"] == theirs["clientId"]  # type: ignore[index]
        assert told["previous"] == mine["clientId"]  # type: ignore[index]
        assert (await driver.request({"type": "abort"}))["success"] is False

        # The turn was not disturbed, and both see it end.
        provider.release()
        await driver.read_until(lambda record: record["type"] == "agent_settled")
        await watcher.read_until(lambda record: record["type"] == "agent_settled")
        assert (await watcher.request({"type": "abort"}))["success"] is True
        await driver.aclose()
        await watcher.aclose()

    assert [message.role for message in session.messages] == [
        "user",
        "assistant",
        "toolResult",
        "assistant",
    ]


@pytest.mark.anyio
async def test_a_controller_the_server_cuts_off_goes_with_the_reason_disconnect(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await _session(tmp_path)
    options = ServeOptions(socket_path=short_tmp / "s.sock", ring_size=0)
    async with serving(session, options) as info:
        stuck = await SocketClient.connect(info.socket_path)
        assert (await stuck.request({"type": "attach"}))["data"]["role"] == "controller"
        watcher = await SocketClient.connect(info.socket_path)
        await watcher.request({"type": "attach"})

        async def flood() -> None:
            # Commands, and never a read of their responses.
            with contextlib.suppress(anyio.BrokenResourceError, OSError):
                while True:
                    await stuck.send_line('{"type":"get_state"}')

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(flood)
            changed = await watcher.read_until(lambda record: record["type"] == "control_changed")
            tasks.cancel_scope.cancel()
        await stuck.aclose()
    assert changed["reason"] == "disconnect"
    assert changed["controller"] is None


@pytest.mark.anyio
async def test_a_dialog_outlives_the_connection_that_was_to_answer_it(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    options = ServeOptions(socket_path=short_tmp / "s.sock", detached_dialogs="wait")

    async with serving(session, options) as info:
        driver = await SocketClient.connect(info.socket_path)
        watcher = await SocketClient.connect(info.socket_path)
        assert (await watcher.request({"type": "attach"}))["data"]["role"] == "observer"  # type: ignore[index]
        await driver.send({"type": "prompt", "message": "hi", "id": "p"})
        request = await watcher.read_until(is_dialog)

        # The connection drops with the question open.
        await driver.aclose()
        gone = await watcher.read_until(lambda record: record["type"] == "control_changed")
        assert (gone["controller"], gone["reason"]) == (None, "input_ended")
        state = (await watcher.request({"type": "attach"}))["data"]
        assert [dialog["id"] for dialog in state["pendingDialogs"]] == [request["id"]]  # type: ignore[index]
        assert answers == []

        # Whoever attaches next finds the role free and the question waiting.
        returned = await SocketClient.connect(info.socket_path)
        snapshot = (await returned.request({"type": "attach"}))["data"]
        assert snapshot["role"] == "controller"  # type: ignore[index]
        assert [dialog["id"] for dialog in snapshot["pendingDialogs"]] == [request["id"]]  # type: ignore[index]
        await returned.send(
            {"type": "extension_ui_response", "id": request["id"], "confirmed": True}
        )
        await returned.read_until(lambda record: record["type"] == "agent_settled")
        resolved = await watcher.read_until(
            lambda record: record["type"] == "extension_ui_resolved"
        )
        assert resolved["id"] == request["id"]
        await returned.aclose()
        await watcher.aclose()

    assert answers == [True]
    assert len(session.messages) == 4


@pytest.mark.anyio
async def test_told_to_cancel_a_dialog_ends_with_its_controller_whoever_else_watches(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    options = ServeOptions(socket_path=short_tmp / "s.sock", detached_dialogs="cancel")

    async with serving(session, options) as info:
        driver = await SocketClient.connect(info.socket_path)
        watcher = await SocketClient.connect(info.socket_path)
        assert (await watcher.request({"type": "attach"}))["data"]["role"] == "observer"  # type: ignore[index]
        await driver.send({"type": "prompt", "message": "hi", "id": "p"})
        request = await watcher.read_until(is_dialog)

        # An observer cannot answer, so its being there keeps nothing open.
        await watcher.send(
            {"type": "extension_ui_response", "id": request["id"], "confirmed": True}
        )
        refused = await watcher.read_until(
            lambda record: record.get("command") == "extension_ui_response"
        )
        assert refused["success"] is False
        await driver.aclose()
        resolved = await watcher.read_until(
            lambda record: record["type"] == "extension_ui_resolved"
        )
        assert resolved["id"] == request["id"]
        await watcher.read_until(lambda record: record["type"] == "agent_settled")
        assert (await watcher.request({"type": "attach"}))["data"]["pendingDialogs"] == []  # type: ignore[index]

        # A dialog asked with nobody to answer is not shown at all.
        assert (await watcher.request({"type": "control", "action": "take"}))["success"]
        assert (await watcher.request({"type": "control", "action": "release"}))["success"]
        asked = len([record for record in watcher.records if is_dialog(record)])
        await watcher.aclose()

    assert asked == 1
    # As a headless run answers it.
    assert answers == [False]


@pytest.mark.anyio
async def test_stopping_does_not_wait_for_a_dialog_nobody_will_answer(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    options = ServeOptions(socket_path=short_tmp / "s.sock", detached_dialogs="wait")

    async with serving(session, options) as info:
        driver = await SocketClient.connect(info.socket_path)
        await driver.send({"type": "prompt", "message": "hi", "id": "p"})
        await driver.read_until(is_dialog)
        started = anyio.current_time()
    # Its prompt was waiting for the answer, and would have kept the
    # connection open for as long as closing waits for one.
    assert anyio.current_time() - started < rpc_serve._DRAIN_TIMEOUT_SECONDS / 2
    await driver.aclose()

    assert answers == [False]
    assert not (short_tmp / "s.sock").exists()
