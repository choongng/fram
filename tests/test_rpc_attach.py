"""`attach`: a client that arrives, or comes back, ends up where the others are."""

from pathlib import Path

import anyio
import pytest

from pi_event_helpers import assistant_done, assistant_start
from rpc_helpers import GatedProvider, WireClient, reconstruct_transcript
from tau_agent import AssistantMessage
from tau_agent.messages import ToolCall
from tau_agent.provider_events import TextDeltaEvent, ToolCallEndEvent
from tau_agent.session import JsonlSessionStorage
from tau_coding import CodingSession, CodingSessionConfig, SessionManager
from tau_coding.paths import TauPaths
from tau_coding.rpc import RpcConnection, RpcCore


def tool_turn_streams() -> list[list[object]]:
    """Two requests: text and a tool call, then the closing text."""
    call = ToolCall(id="call-1", name="no_such_tool", arguments={})
    return [
        [
            assistant_start(model="fake"),
            TextDeltaEvent(content_index=0, delta="Loo", partial=AssistantMessage(content="Loo")),
            TextDeltaEvent(
                content_index=0, delta="king", partial=AssistantMessage(content="Looking")
            ),
            ToolCallEndEvent(
                content_index=1,
                tool_call=call,
                partial=AssistantMessage(content=[{"type": "text", "text": "Looking"}, call]),
            ),
            assistant_done(
                AssistantMessage(content=[{"type": "text", "text": "Looking"}, call], model="fake")
            ),
        ],
        [
            assistant_start(model="fake"),
            TextDeltaEvent(content_index=0, delta="Do", partial=AssistantMessage(content="Do")),
            TextDeltaEvent(content_index=0, delta="ne", partial=AssistantMessage(content="Done")),
            assistant_done(AssistantMessage(content="Done", model="fake")),
        ],
    ]


async def load_session(tmp_path: Path, provider: object) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=provider,  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            session_id="s1",
        )
    )


def _join(core: RpcCore, tasks: anyio.abc.TaskGroup, *, numbered: bool = True) -> WireClient:
    client = WireClient()
    tasks.start_soon(
        RpcConnection(core, client.read_line, client.write_line, numbered=numbered).run
    )
    return client


@pytest.mark.anyio
async def test_attach_while_idle_gives_the_state_and_the_messages(tmp_path: Path) -> None:
    provider = GatedProvider(tool_turn_streams())
    session = await load_session(tmp_path, provider)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        first = _join(core, tasks)
        await first.request({"type": "prompt", "message": "hi"})
        await first.wait_for(lambda record: record["type"] == "agent_settled")

        late = _join(core, tasks)
        attached = await late.request({"type": "attach"})
        messages = await late.request({"type": "get_messages"})
        state = await late.request({"type": "get_state"})
        first.close()
        late.close()

    snapshot = attached["data"]
    assert attached["success"] is True
    assert snapshot["mode"] == "snapshot"  # type: ignore[index]
    assert snapshot["seq"] == attached["seq"] == state["seq"]  # type: ignore[index]
    assert snapshot["state"] == state["data"]  # type: ignore[index]
    assert snapshot["state"]["isStreaming"] is False  # type: ignore[index]
    assert snapshot["messages"] == messages["data"]["messages"]  # type: ignore[index]
    assert len(snapshot["messages"]) == 4  # type: ignore[index]
    assert snapshot["partialMessage"] is None  # type: ignore[index]
    assert snapshot["pendingDialogs"] == []  # type: ignore[index]


@pytest.mark.anyio
async def test_attach_in_mid_stream_carries_the_partial_message(tmp_path: Path) -> None:
    provider = GatedProvider(tool_turn_streams())
    # Held before the second delta: "Loo" has been sent, "king" has not.
    provider.hold_before(2)
    session = await load_session(tmp_path, provider)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        first = _join(core, tasks)
        await first.request({"type": "prompt", "message": "hi"})
        with anyio.fail_after(5):
            await provider.held.wait()
        await first.wait_for(lambda record: record["type"] == "message_update")

        late = _join(core, tasks)
        attached = await late.request({"type": "attach"})
        snapshot = attached["data"]
        assert snapshot["state"]["isStreaming"] is True  # type: ignore[index]
        assert [message["role"] for message in snapshot["messages"]] == ["user"]  # type: ignore[index]
        partial = snapshot["partialMessage"]  # type: ignore[index]
        assert partial["role"] == "assistant"
        assert [block["text"] for block in partial["content"]] == ["Loo"]

        provider.release()
        await late.wait_for(lambda record: record["type"] == "agent_settled")
        final = await late.request({"type": "get_messages"})
        first.close()
        late.close()

    assert (
        reconstruct_transcript(snapshot, late.events)  # type: ignore[arg-type]
        == final["data"]["messages"]  # type: ignore[index]
    )
    assert len(final["data"]["messages"]) == 4  # type: ignore[index]


@pytest.mark.anyio
async def test_attach_works_for_a_client_without_numbers(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider([]))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        client = _join(core, tasks, numbered=False)
        attached = await client.request({"type": "attach"})
        client.close()

    assert "seq" not in attached
    # The one event so far said that this client drives.
    assert attached["data"]["seq"] == 1  # type: ignore[index]


@pytest.mark.anyio
async def test_attach_with_a_seq_replays_what_followed_it(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        first = _join(core, tasks)
        start = await first.request({"type": "attach"})
        await first.request({"type": "prompt", "message": "hi"})
        await first.wait_for(lambda record: record["type"] == "agent_settled")

        late = _join(core, tasks)
        stream = start["data"]["stream"]  # type: ignore[index]
        replay = await late.request({"type": "attach", "seq": 3, "stream": stream})
        late_events = list(late.events)
        elsewhere = await late.request({"type": "attach", "seq": 3, "stream": "another"})
        ahead = await late.request({"type": "attach", "seq": core.seq + 1, "stream": stream})
        end = core.seq
        first.close()
        late.close()

    assert replay["data"] == {
        "mode": "replay",
        "seq": 3,
        "stream": stream,
        "clientId": "c2",
        "role": "observer",
        "controller": "c1",
    }
    assert replay["seq"] == 3
    # The response comes first, and then exactly what the other client was sent.
    assert late.records[0] is replay
    assert late_events == [event for event in first.events if 3 < event["seq"] <= end]  # type: ignore[operator]
    assert [event["seq"] for event in late_events] == list(range(4, end + 1))
    # A seq from some other server's life, or one not reached yet, cannot be
    # resumed from.
    assert elsewhere["data"]["mode"] == "snapshot"  # type: ignore[index]
    assert ahead["data"]["mode"] == "snapshot"  # type: ignore[index]


@pytest.mark.anyio
async def test_attach_falls_back_to_a_snapshot_when_the_ring_no_longer_reaches(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session, ring_size=4)

    async with core.running(), anyio.create_task_group() as tasks:
        first = _join(core, tasks)
        await first.request({"type": "prompt", "message": "hi"})
        await first.wait_for(lambda record: record["type"] == "agent_settled")

        late = _join(core, tasks)
        inside = await late.request({"type": "attach", "seq": core.seq - 4})
        replayed = len(late.events)
        outside = await late.request({"type": "attach", "seq": core.seq - 5})
        first.close()
        late.close()

    assert inside["data"]["mode"] == "replay"  # type: ignore[index]
    assert replayed == 4
    assert outside["data"]["mode"] == "snapshot"  # type: ignore[index]
    assert len(outside["data"]["messages"]) == 4  # type: ignore[index]


@pytest.mark.anyio
async def test_replacing_the_messages_is_announced_to_numbered_clients_only(
    tmp_path: Path,
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=GatedProvider(tool_turn_streams()),  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
        )
    )
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        numbered = _join(core, tasks)
        pi_client = _join(core, tasks, numbered=False)
        await numbered.request({"type": "prompt", "message": "hi"})
        await numbered.wait_for(lambda record: record["type"] == "agent_settled")
        before = len(pi_client.records)
        created = await numbered.request({"type": "new_session"})
        assert created["success"] is True, created
        after = await numbered.request({"type": "attach"})
        pi_client.close()
        numbered.close()

    assert [event for event in numbered.events if event["seq"] <= after["seq"]][-1] == {  # type: ignore[operator]
        "type": "transcript_reset",
        "reason": "new_session",
        "seq": after["seq"],
    }
    assert pi_client.records[before:] == []
    assert after["data"]["messages"] == []  # type: ignore[index]
