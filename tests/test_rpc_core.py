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
        assert first["seq"] == 0
        for _ in range(2):
            start = len(client.records)
            await client.request({"type": "prompt", "message": "hi"})
            await client.wait_for(lambda record: record["type"] == "agent_settled", start=start)
        last = await client.request({"type": "get_state"})
        client.close()

    seqs = [event["seq"] for event in client.events]
    assert seqs == list(range(1, len(seqs) + 1))
    assert last["seq"] == seqs[-1] == core.seq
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
