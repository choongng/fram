"""`tau serve` on the binary wire: a `SessionClient` beside the JSONL socket."""

import asyncio
import os
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from rpc_helpers import GatedProvider  # noqa: E402 - sibling test module
from serve_helpers import SocketClient, serving, short_directory  # noqa: E402
from tau_agent import AssistantMessage  # noqa: E402
from tau_coding.rpc_serve import ServeOptions, wire_socket_path  # noqa: E402
from tau_coding.session_state import SessionStateFeed  # noqa: E402
from tau_coding.session_wire import RemoteSessionClient  # noqa: E402
from tau_coding.tui_attach import (  # noqa: E402
    AttachError,
    TauTuiApp,
    connect_served_session,
    run_attached_tui,
)
from test_rpc_attach import load_session  # noqa: E402
from test_rpc_serve import _one_reply, _session  # noqa: E402
from test_shared_session import _Asked  # noqa: E402


@pytest.fixture
def short_tmp() -> Iterator[Path]:
    with short_directory() as directory:
        yield directory


class _Events:
    def __init__(self) -> None:
        self.items: list[object] = []

    async def put(self, item: object) -> None:
        self.items.append(item)

    async def end(self, error: str | None = None) -> None:
        del error


async def _replies(client: RemoteSessionClient) -> list[str]:
    """What the assistant has said, as a client attaching now is told."""
    feed = SessionStateFeed()
    state = feed.start(await client.attach(feed))
    await client.detach(feed)
    return [m.text for m in state.messages if isinstance(m, AssistantMessage)]


@pytest.mark.anyio
async def test_the_wire_socket_is_beside_the_other_and_as_private(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        assert info.wire_socket_path == wire_socket_path(info.socket_path)
        assert info.wire_socket_path == short_tmp / "s.sock.wire"
        assert info.ready_record()["wireSocket"] == str(short_tmp / "s.sock.wire")
        mode = os.lstat(info.wire_socket_path).st_mode
        assert stat.S_ISSOCK(mode)
        assert stat.S_IMODE(mode) == 0o600

    assert not (short_tmp / "s.sock.wire").exists()


@pytest.mark.anyio
async def test_a_wire_client_runs_a_prompt_that_a_jsonl_client_then_reads(
    tmp_path: Path, short_tmp: Path
) -> None:
    session = await _session(tmp_path, "over the wire")

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        client = await connect_served_session(info.socket_path)
        feed = SessionStateFeed()
        state = feed.start(await client.attach(feed))
        assert state.session_id == "s1"

        events = _Events()
        await client.prompt("hi", events)
        assert events.items
        assert await _replies(client) == ["over the wire"]

        jsonl = await SocketClient.connect(info.socket_path)
        reply = await jsonl.request({"type": "get_messages"})
        assert reply["success"] is True
        assert "over the wire" in str(reply["data"])
        await jsonl.aclose()
        await client.aclose()


@pytest.mark.anyio
async def test_the_token_is_presented_when_connecting(tmp_path: Path, short_tmp: Path) -> None:
    session = await _session(tmp_path)
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")

    async with serving(session, options) as info:
        with pytest.raises(AttachError, match="token"):
            await connect_served_session(info.socket_path)
        wrong = short_tmp / "wrong"
        wrong.write_text("not the token\n")
        with pytest.raises(AttachError, match="token"):
            await connect_served_session(info.socket_path, token_file=wrong)

        client = await connect_served_session(info.socket_path, token_file=info.token_file)
        assert await _replies(client) == []
        await client.aclose()


@pytest.mark.anyio
async def test_no_server_and_no_token_file_are_said_plainly(short_tmp: Path) -> None:
    with pytest.raises(AttachError, match="No server is listening"):
        await connect_served_session(short_tmp / "none.sock")
    with pytest.raises(AttachError, match="Cannot read the token"):
        await connect_served_session(short_tmp / "none.sock", token_file=short_tmp / "none")


@pytest.mark.anyio
async def test_a_jsonl_prompt_during_a_wire_clients_turn_gets_the_protocols_error(
    tmp_path: Path, short_tmp: Path
) -> None:
    provider = GatedProvider([_one_reply("from the wire")])
    provider.hold_before(1)
    session = await load_session(tmp_path, provider)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        client = await connect_served_session(info.socket_path)
        running = asyncio.create_task(client.prompt("hi", _Events()))
        await provider.held.wait()

        jsonl = await SocketClient.connect(info.socket_path)
        reply = await jsonl.request({"type": "prompt", "message": "me too"})
        assert reply["success"] is False
        assert "streamingBehavior" in str(reply["error"])

        provider.release()
        await running
        await jsonl.aclose()
        await client.aclose()


@pytest.mark.anyio
async def test_a_wire_peer_that_is_not_this_user_is_dropped_unserved(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tau_coding.rpc_serve as rpc_serve

    monkeypatch.setattr(rpc_serve, "peer_uid", lambda connection: os.geteuid() + 1)
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        with pytest.raises(AttachError, match="lost"):
            await connect_served_session(info.socket_path)


@pytest.mark.anyio
async def test_stopping_the_server_cancels_a_run_that_a_wire_client_left_running(
    tmp_path: Path, short_tmp: Path
) -> None:
    provider = GatedProvider([_one_reply("never said")])
    provider.hold_before(1)
    session = await load_session(tmp_path, provider)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        client = await connect_served_session(info.socket_path)
        running = asyncio.create_task(client.prompt("hi", _Events()))
        await provider.held.wait()
        await client.aclose()
        await asyncio.wait({running}, timeout=5)
        assert running.done() and running.exception() is not None
        assert session.is_running

    # The run outlived its connection, and not the server.
    assert not session.is_running


@pytest.mark.anyio
async def test_a_server_that_never_answers_the_handshake_is_said_plainly(
    short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tau_coding.tui_attach as tui_attach

    connect = tui_attach.connect_session

    async def impatient(link: object, **options: object) -> RemoteSessionClient:
        return await connect(link, handshake_seconds=0.1, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(tui_attach, "connect_session", impatient)
    socket_path = short_tmp / "s.sock"
    held: list[asyncio.StreamWriter] = []

    async def silent(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        held.append(writer)

    server = await asyncio.start_unix_server(silent, path=str(wire_socket_path(socket_path)))
    try:
        with pytest.raises(AttachError, match="did not answer in time"):
            await connect_served_session(socket_path)
    finally:
        for writer in held:
            writer.close()
        server.close()
        await server.wait_closed()


@pytest.mark.anyio
async def test_an_error_the_session_raises_while_the_tui_starts_is_said_plainly(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tau_coding.local_session_client import LocalSessionClient

    async def unreadable(self: object) -> tuple[()]:
        raise ValueError("the themes directory is not a directory")

    monkeypatch.setattr(LocalSessionClient, "read_theme_files", unreadable)
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        with pytest.raises(AttachError, match="ValueError: the themes directory"):
            await run_attached_tui(info.socket_path)


@pytest.mark.anyio
async def test_a_run_goes_on_when_the_client_that_started_it_leaves(
    tmp_path: Path, short_tmp: Path
) -> None:
    provider = GatedProvider([_one_reply("finished without them")])
    provider.hold_before(1)
    session = await load_session(tmp_path, provider)
    options = ServeOptions(socket_path=short_tmp / "s.sock", linger=0.2)

    async with serving(session, options) as info:
        client = await connect_served_session(info.socket_path)
        running = asyncio.create_task(client.prompt("hi", _Events()))
        await provider.held.wait()
        await client.aclose()
        await asyncio.wait({running}, timeout=5)
        # The caller is told its connection went; the run is not.
        assert running.done() and running.exception() is not None

        # Nobody is connected, and the linger has passed: the run keeps the server.
        await asyncio.sleep(0.5)
        assert info.socket_path.exists()
        provider.release()

        later = await connect_served_session(info.socket_path)
        replies: list[str] = []
        for _ in range(100):
            replies = await _replies(later)
            if replies:
                break
            await asyncio.sleep(0.05)
        assert replies == ["finished without them"]
        await later.aclose()


@pytest.mark.anyio
async def test_the_attached_tui_is_started_on_the_served_session_and_says_when_it_is_cut_off(
    tmp_path: Path, short_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path)
    seen: list[str] = []
    cut_off = False

    async def run_async(app: TauTuiApp) -> None:
        # In place of a terminal: what the app was given, and how it is left.
        seen.append(app.session_state.session_id)
        if cut_off:
            connection = app.client.connection
            await connection.aclose()
            await asyncio.sleep(0.05)

    monkeypatch.setattr(TauTuiApp, "run_async", run_async)
    options = ServeOptions(socket_path=short_tmp / "s.sock", token_file=short_tmp / "token")

    async with serving(session, options) as info:
        await run_attached_tui(info.socket_path, token_file=info.token_file)
        assert seen == ["s1"]

        cut_off = True
        with pytest.raises(AttachError, match="connection to the session was lost"):
            await run_attached_tui(info.socket_path, token_file=info.token_file)


@pytest.mark.anyio
async def test_a_question_asked_with_no_frontend_there_is_put_to_the_one_that_attaches(
    tmp_path: Path, short_tmp: Path
) -> None:
    """The run went on after its frontend left, and now needs an answer."""
    session = await _session(tmp_path)

    async with serving(session, ServeOptions(socket_path=short_tmp / "s.sock")) as info:
        gone = await connect_served_session(info.socket_path)
        await gone.attach_frontend(_Asked())
        await gone.aclose()

        asking = asyncio.create_task(session.extension_runtime.ui.confirm("Sure?", "really"))
        await asyncio.sleep(0.1)
        assert not asking.done()  # `--detached-dialogs wait`: it is kept

        client = await connect_served_session(info.socket_path)
        frontend = _Asked()
        await client.attach_frontend(frontend)
        await asyncio.wait_for(frontend.asked.wait(), 5)
        frontend.answer.set_result(True)

        assert await asyncio.wait_for(asking, 5) is True
        await client.aclose()
