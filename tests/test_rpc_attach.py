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
from tau_coding import CodingSession, CodingSessionConfig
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
    assert snapshot["seq"] == attached["seq"] == core.seq  # type: ignore[index]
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
    assert attached["data"]["seq"] == 0  # type: ignore[index]
