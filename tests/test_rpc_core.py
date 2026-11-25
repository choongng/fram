"""The RPC core apart from any transport: numbering, and later the event ring."""

import json
from io import StringIO
from pathlib import Path

import anyio
import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta
from rpc_helpers import WireClient
from tau_agent import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.rpc import RpcConnection, RpcCore, RpcServer


def _one_reply(text: str) -> list[object]:
    return [
        assistant_start(model="fake"),
        text_delta(text),
        assistant_done(AssistantMessage(content=text, model="fake")),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event", "rest"),
    [
        ({}, {}),
        ({"seq": "its own"}, {}),
        ({"type": "custom", "seq": 99, "data": {"seq": 7}}, {"type": "custom", "data": {"seq": 7}}),
        ({"type": "custom", "data": {"seq": 7}}, {"type": "custom", "data": {"seq": 7}}),
    ],
)
async def test_a_numbered_record_is_valid_json_with_one_seq(
    tmp_path: Path, event: dict[str, object], rest: dict[str, object]
) -> None:
    core = RpcCore(await _session(tmp_path, FakeProvider([])))
    lines: list[str] = []
    core.connect(lines.append, numbered=True)

    core.publish(event)

    pairs = json.loads(lines[-1], object_pairs_hook=list)
    assert [key for key, _ in pairs].count("seq") == 1
    assert json.loads(lines[-1]) == {**rest, "seq": core.seq}


async def _session(tmp_path: Path, provider: FakeProvider) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )


@pytest.mark.anyio
async def test_events_are_numbered_without_gaps_and_responses_carry_the_cursor(
    tmp_path: Path,
) -> None:
    session = await _session(tmp_path, FakeProvider([_one_reply("one"), _one_reply("two")]))
    core = RpcCore(session)
    client = WireClient()

    async with core.running(), anyio.create_task_group() as tasks:
        tasks.start_soon(
            RpcConnection(core, client.read_line, client.write_line, numbered=True).run
        )
        first = await client.request({"type": "get_state"})
        # The one event so far said that this client drives.
        assert first["seq"] == 1
        for _ in range(2):
            start = len(client.records)
            await client.request({"type": "prompt", "message": "hi"})
            await client.wait_for(lambda record: record["type"] == "agent_settled", start=start)
        last = await client.request({"type": "get_state"})
        client.close()

    seqs = [event["seq"] for event in client.events]
    assert seqs == list(range(2, len(seqs) + 2))
    # The last event told the client that, its input over, it drives no more.
    assert client.events[-1]["reason"] == "input_ended"
    assert last["seq"] == seqs[-2]
    # A response never runs ahead of the events around it.
    order = [record["seq"] for record in client.records]
    assert order == sorted(order)


@pytest.mark.anyio
async def test_stdio_records_carry_no_seq(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([_one_reply("one")]))
    stdout = StringIO()

    await RpcServer(
        session, stdin=StringIO('{"type":"prompt","message":"hi"}\n'), stdout=stdout
    ).run()

    records = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert records[-1] == {"type": "agent_settled"}
    assert not any("seq" in record for record in records)


@pytest.mark.anyio
async def test_the_ring_gives_back_the_events_a_client_missed(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    core = RpcCore(session, ring_size=3)
    client = WireClient()
    core.connect(client.write_line, numbered=True)

    # Connecting took number 1, which this client was not sent.
    assert core.events_after(1) == []
    for number in range(2, 7):
        core.publish({"type": "tick", "n": number})

    assert core.events_after(6) == []
    missed = core.events_after(3)
    assert missed is not None
    assert [seq for seq, _ in missed] == [4, 5, 6]
    # What is replayed is what was sent, apart from the number a client adds.
    assert [json.loads(line) for _, line in missed] == [
        {key: value for key, value in record.items() if key != "seq"}
        for record in client.records[2:]
    ]
    # Older than the ring, or from some other stream: the caller must resync.
    assert core.events_after(2) is None
    assert core.events_after(7) is None
    assert core.events_after(-1) is None


@pytest.mark.anyio
async def test_the_ring_drops_its_oldest_events_to_stay_within_a_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tau_coding.rpc.MAX_EVENT_RING_CHARS", 250)
    core = RpcCore(await _session(tmp_path, FakeProvider([])), ring_size=100)

    for number in range(1, 7):
        core.publish({"type": "big", "text": "x" * 70, "n": number})

    # Each is about 100 characters, so two fit and a third does not.
    assert core.seq == 6
    assert core.events_after(3) is None
    kept = core.events_after(4)
    assert kept is not None
    assert [(seq, json.loads(line)["n"]) for seq, line in kept] == [(5, 5), (6, 6)]

    # One too large for the budget is not kept, and nothing before it is.
    core.publish({"type": "huge", "text": "x" * 300})
    assert core.events_after(6) is None
    assert core.events_after(7) == []
    core.publish({"type": "small"})
    assert [seq for seq, _ in core.events_after(7) or []] == [8]


@pytest.mark.anyio
async def test_rpc_mode_keeps_no_events(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([_one_reply("hello")]))
    server = RpcServer(
        session, stdin=StringIO('{"type":"prompt","message":"hi"}\n'), stdout=StringIO()
    )

    await server.run()

    assert server._core.seq > 0
    assert server._core.events_after(0) is None


class _EventsOnly:
    """A session's client as one in another process is: no state to look at."""

    def __init__(self, session: CodingSession) -> None:
        self._inner = LocalSessionClient(session)

    def __getattr__(self, name: str) -> object:
        if name == "open_state":
            raise AttributeError(name)
        return getattr(self._inner, name)


@pytest.mark.anyio
async def test_the_core_serves_a_client_whose_state_it_only_hears_of(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([_one_reply("one")]))
    core = RpcCore(_EventsOnly(session))
    client = WireClient()

    async with core.running(), anyio.create_task_group() as tasks:
        tasks.start_soon(RpcConnection(core, client.read_line, client.write_line).run)
        before = await client.request({"type": "get_state"})
        await client.request({"type": "prompt", "message": "hi"})
        await client.wait_for(lambda record: record["type"] == "agent_settled")
        after = await client.request({"type": "get_state"})
        text = await client.request({"type": "get_last_assistant_text"})
        client.close()

    assert before["data"]["messageCount"] == 0
    assert before["data"]["model"]["id"] == "fake"
    assert after["data"]["messageCount"] == 2
    assert text["data"] == {"text": "one"}


@pytest.mark.anyio
async def test_a_prompt_given_up_before_its_first_event_does_not_keep_the_core(
    tmp_path: Path,
) -> None:
    """A server told to stop while a prompt is still before its first event."""
    session = await _session(tmp_path, FakeProvider([_one_reply("never said")]))
    reached = anyio.Event()
    prompt = session.prompt

    async def slow(content: str, **options: object):  # type: ignore[no-untyped-def]
        # As a slow `input` hook, or compaction before the prompt.
        reached.set()
        await anyio.sleep_forever()
        async for event in prompt(content, **options):  # type: ignore[arg-type]
            yield event

    session.prompt = slow  # type: ignore[method-assign]
    core = RpcCore(session)
    client = core.connect(lambda line: None, numbered=True)

    with anyio.fail_after(5):
        async with core.running():
            with anyio.CancelScope() as command:
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(core.handle, client, {"type": "prompt", "message": "hi"})
                    await reached.wait()
                    command.cancel()

    assert not core.streaming


@pytest.mark.anyio
async def test_cycle_thinking_level_answers_the_bare_level_as_pi_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    levels = ("off", "high")
    monkeypatch.setattr(type(session), "available_thinking_levels", property(lambda self: levels))
    core = RpcCore(session)
    client = WireClient()

    async with core.running(), anyio.create_task_group() as tasks:
        tasks.start_soon(RpcConnection(core, client.read_line, client.write_line).run)
        reply = await client.request({"type": "cycle_thinking_level"})
        client.close()

    # Pi: `{"level": "high"}`, and not a sentence about it.
    assert reply["data"] == {"level": session.thinking_level}
    assert reply["data"]["level"] in levels
