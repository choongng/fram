"""Delegation: jobs of a per-call type, started in the background and reported."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start, text_delta, tool_call_end
from tau_agent.messages import AssistantMessage, TextContent, ToolCall
from tau_agent.provider_events import AssistantMessageEvent
from tau_agent.tools import AgentTool, AgentToolResult, ToolReportedError
from tau_agent.types import JSONValue
from tau_coding.adapters.delegation import (
    Caller,
    DelegateType,
    DelegationManager,
    Job,
)
from tau_coding.adapters.instances import CodingInstances
from tau_coding.tool_proxy import tool_result
from tau_exec.adapters import text_outcome

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _say(text: str) -> list[AssistantMessageEvent]:
    return [
        assistant_start(),
        text_delta(text),
        assistant_done(AssistantMessage(content=[TextContent(text=text)])),
    ]


def _call(name: str, arguments: dict[str, object], call_id: str) -> list[AssistantMessageEvent]:
    call = ToolCall(id=call_id, name=name, arguments=arguments)  # type: ignore[arg-type]
    return [
        assistant_start(),
        tool_call_end(call),
        assistant_done(AssistantMessage(content=[call])),
    ]


class GatedProvider:
    """Replays streams; a stream given a gate waits for it before it starts."""

    def __init__(self, streams: list[list[AssistantMessageEvent]]) -> None:
        self._streams = streams
        self.gates: dict[int, asyncio.Event] = {}
        self.calls: list[tuple[str, list[object], list[AgentTool]]] = []

    def stream_response(
        self, *, model: str, system: str, messages: list, tools: list, signal=None, session_id=None
    ) -> AsyncIterator[AssistantMessageEvent]:
        del model, signal, session_id
        index = len(self.calls)
        self.calls.append((system, list(messages), list(tools)))
        stream = self._streams.pop(0) if self._streams else []
        gate = self.gates.get(index)

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            if gate is not None:
                await gate.wait()
            for event in stream:
                yield event

        return iterator()


def _tool(name: str) -> AgentTool:
    async def execute(
        tool_call_id: str, arguments: Mapping[str, JSONValue], signal=None, on_update=None
    ) -> AgentToolResult:
        return tool_result(text_outcome(f"{name} ran"))

    return AgentTool(
        name=name,
        label=name,
        description=name,
        parameters={"type": "object", "properties": {}},
        execute_fn=execute,
    )


CALLER = Caller("shared", "desk")


def _manager(
    tmp_path: Path, provider: GatedProvider, **coder: object
) -> tuple[DelegationManager, list[Job]]:
    factory = CodingInstances(provider, "fake", cwd=tmp_path)  # type: ignore[arg-type]
    kind = DelegateType(
        "coder",
        factory,
        system="You code.",
        tools=(_tool("ws_write"),),
        **coder,  # type: ignore[arg-type]
    )
    manager = DelegationManager(tmp_path, {"coder": kind})
    reports: list[Job] = []

    async def reporter(job: Job) -> None:
        reports.append(job)

    manager.bind(reporter)
    return manager, reports


async def _use(tool: AgentTool, arguments: dict[str, JSONValue]) -> str:
    try:
        result = await tool.execute("t", arguments)
    except ToolReportedError as error:
        return "refused: " + str(error.result.content[0].text)  # type: ignore[union-attr]
    return str(result.content[0].text)  # type: ignore[union-attr]


def _by_name(tools: list[AgentTool]) -> dict[str, AgentTool]:
    return {tool.name: tool for tool in tools}


async def test_a_type_not_listed_is_refused(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path, GatedProvider([]))
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    said = await _use(tools["delegate"], {"to": "writer", "task": "x"})
    assert said.startswith("refused:") and "coder" in said


async def test_a_job_has_its_type_s_tools_and_reports_to_its_caller(tmp_path: Path) -> None:
    provider = GatedProvider([_call("ws_write", {}, "w1"), _say("Wrote it.")])
    manager, reports = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))

    said = await _use(tools["delegate"], {"to": "coder", "task": "Write <hello>."})
    assert said.startswith("Started job j1")
    await manager.wait_idle()

    assert [job.summary() for job in reports] == ["[job j1] coder finished: Wrote it."]
    system, messages, job_tools = provider.calls[0]
    assert "You code." in system
    # Its own tools, nothing of the caller's.
    assert [tool.name for tool in job_tools] == ["ws_write"]
    assert "Write &lt;hello&gt;." in str(messages[0])
    assert (tmp_path / "delegates" / "j1" / "messages.jsonl").is_file()
    table = json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))
    assert table["jobs"]["j1"]["status"] == "finished" and table["jobs"]["j1"]["reported"]


async def test_max_running_queues_the_next_job(tmp_path: Path) -> None:
    provider = GatedProvider([_say("First."), _say("Second.")])
    gate = asyncio.Event()
    provider.gates[0] = gate
    manager, reports = _manager(tmp_path, provider, max_running=1)
    tools = _by_name(manager.tools(CALLER, ["coder"]))

    assert (await _use(tools["delegate"], {"to": "coder", "task": "one"})).startswith("Started")
    said = await _use(tools["delegate"], {"to": "coder", "task": "two"})
    assert said.startswith("Queued job j2")
    await asyncio.sleep(0)
    assert "queued, 0 ahead" in await _use(tools["delegation_status"], {"job": "j2"})
    assert "running" in await _use(tools["delegation_status"], {"job": "j1"})

    gate.set()
    await manager.wait_idle()
    assert [job.summary() for job in reports] == [
        "[job j1] coder finished: First.",
        "[job j2] coder finished: Second.",
    ]


async def test_past_max_queued_a_delegation_is_refused(tmp_path: Path) -> None:
    provider = GatedProvider([_say("a"), _say("b")])
    gate = asyncio.Event()
    provider.gates[0] = gate
    manager, _ = _manager(tmp_path, provider, max_running=1, max_queued=1)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    await _use(tools["delegate"], {"to": "coder", "task": "one"})
    await _use(tools["delegate"], {"to": "coder", "task": "two"})
    said = await _use(tools["delegate"], {"to": "coder", "task": "three"})
    assert said.startswith("refused:") and "waiting" in said
    gate.set()
    await manager.wait_idle()


async def test_a_job_id_not_given_is_refused(tmp_path: Path) -> None:
    provider = GatedProvider([_say("Done.")])
    manager, _ = _manager(tmp_path, provider)
    mine = _by_name(manager.tools(CALLER, ["coder"]))
    theirs = _by_name(manager.tools(Caller("scope", "cards", "7"), ["coder"]))
    await _use(mine["delegate"], {"to": "coder", "task": "one"})
    await manager.wait_idle()
    for name in ("delegation_status", "stop_delegate"):
        assert (await _use(theirs[name], {"job": "j1"})).startswith("refused:")
    said = await _use(theirs["steer_delegate"], {"job": "j1", "text": "hi"})
    assert said.startswith("refused:")


async def test_a_job_past_its_time_limit_is_stopped(tmp_path: Path) -> None:
    provider = GatedProvider([_say("never")])
    provider.gates[0] = asyncio.Event()
    manager, reports = _manager(tmp_path, provider, timeout=0.05)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    await _use(tools["delegate"], {"to": "coder", "task": "one"})
    await manager.wait_idle()
    assert [job.status for job in reports] == ["timed out"]
    assert "0.05 seconds" in reports[0].summary()


async def test_a_waiting_delegation_returns_the_report(tmp_path: Path) -> None:
    provider = GatedProvider([_say("Here it is.")])
    manager, reports = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    said = await _use(tools["delegate"], {"to": "coder", "task": "one", "wait": True})
    assert said == "[job j1] coder finished: Here it is."
    await manager.wait_idle()
    # The caller had it as the tool's result, not again in its inbox.
    assert reports == []


async def test_a_running_job_is_steered_and_stopped(tmp_path: Path) -> None:
    provider = GatedProvider([_call("ws_write", {}, "w1"), _say("Done.")])
    gate = asyncio.Event()
    provider.gates[0] = gate
    manager, reports = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    await _use(tools["delegate"], {"to": "coder", "task": "one"})
    for _ in range(20):
        await asyncio.sleep(0)
    assert await _use(tools["steer_delegate"], {"job": "j1", "text": "Use <b>."}) == "Sent to j1."
    gate.set()
    await manager.wait_idle()
    assert "Use &lt;b&gt;." in str(provider.calls[1][1])

    provider._streams.append(_say("x"))
    provider.gates[2] = asyncio.Event()
    await _use(tools["delegate"], {"to": "coder", "task": "two"})
    await asyncio.sleep(0)
    assert await _use(tools["stop_delegate"], {"job": "j2"}) == "Stopped j2."
    await manager.wait_idle()
    assert manager.job("j2").status == "stopped"  # type: ignore[union-attr]
    # A stop the caller asked for is not reported back to it.
    assert [job.id for job in reports] == ["j1"]


async def test_a_run_stopped_mid_job_reports_it_cut_short(tmp_path: Path) -> None:
    provider = GatedProvider([_say("never")])
    provider.gates[0] = asyncio.Event()
    manager, _ = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    await _use(tools["delegate"], {"to": "coder", "task": "one"})
    await asyncio.sleep(0)
    await manager.aclose()

    again, reports = _manager(tmp_path, GatedProvider([]))
    await again.resume()
    assert [(job.id, job.status) for job in reports] == [("j1", "cut short")]
    assert reports[0].caller == CALLER
    # Ids go on from the last run's.
    assert again.start(CALLER, "coder", "two").id == "j2"
    await again.aclose()


async def test_a_job_stopped_before_it_runs_frees_its_place(tmp_path: Path) -> None:
    provider = GatedProvider([_say("Second.")])
    manager, reports = _manager(tmp_path, provider, max_running=1)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    await _use(tools["delegate"], {"to": "coder", "task": "one"})
    # In the same step: the job's task has not had a step of its own yet.
    assert await _use(tools["stop_delegate"], {"job": "j1"}) == "Stopped j1."
    async with asyncio.timeout(5):
        said = await _use(tools["delegate"], {"to": "coder", "task": "two", "wait": True})
    assert said == "[job j2] coder finished: Second."
    assert manager.job("j1").status == "stopped"  # type: ignore[union-attr]
    await manager.wait_idle()
    assert reports == []


async def test_a_job_that_ends_stops_the_job_it_waited_on(tmp_path: Path) -> None:
    provider = GatedProvider(
        [_call("delegate", {"to": "sub", "task": "deep"}, "d1"), _say("never")]
    )
    provider.gates[1] = asyncio.Event()
    factory = CodingInstances(provider, "fake", cwd=tmp_path)  # type: ignore[arg-type]
    manager = DelegationManager(
        tmp_path,
        {
            "coder": DelegateType("coder", factory, timeout=0.2, delegates=("sub",)),
            "sub": DelegateType("sub", factory),
        },
    )
    reports: list[Job] = []

    async def reporter(job: Job) -> None:
        reports.append(job)

    manager.bind(reporter)
    manager.start(CALLER, "coder", "one")
    await manager.wait_idle()
    assert manager.job("j1").status == "timed out"  # type: ignore[union-attr]
    assert manager.job("j2").status == "stopped"  # type: ignore[union-attr]
    assert [job.id for job in reports] == ["j1"]


async def test_a_cancelled_wait_sends_the_report_to_the_inbox(tmp_path: Path) -> None:
    provider = GatedProvider([_say("Late.")])
    gate = asyncio.Event()
    provider.gates[0] = gate
    manager, reports = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))
    waiting = asyncio.ensure_future(
        _use(tools["delegate"], {"to": "coder", "task": "one", "wait": True})
    )
    for _ in range(5):
        await asyncio.sleep(0)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    gate.set()
    await manager.wait_idle()
    assert [job.summary() for job in reports] == ["[job j1] coder finished: Late."]


async def test_a_cancelled_tool_call_stops_waiting(tmp_path: Path) -> None:
    provider = GatedProvider([_say("Late.")])
    gate = asyncio.Event()
    provider.gates[0] = gate
    manager, reports = _manager(tmp_path, provider)
    tools = _by_name(manager.tools(CALLER, ["coder"]))

    class Token:
        cancelled = False

        def is_cancelled(self) -> bool:
            return self.cancelled

    token = Token()
    waiting = asyncio.ensure_future(
        tools["delegate"].execute("t", {"to": "coder", "task": "one", "wait": True}, token)
    )
    await asyncio.sleep(0.05)
    token.cancelled = True
    with pytest.raises(ToolReportedError):
        await waiting
    gate.set()
    await manager.wait_idle()
    assert [job.id for job in reports] == ["j1"]


async def test_a_timeout_from_within_a_job_is_a_failure(tmp_path: Path) -> None:
    class Failing(CodingInstances):
        async def open_session(self, **options: object):  # type: ignore[override]
            raise TimeoutError("the server did not answer")

    factory = Failing(GatedProvider([]), "fake", cwd=tmp_path)  # type: ignore[arg-type]
    manager = DelegationManager(tmp_path, {"coder": DelegateType("coder", factory)})
    reports: list[Job] = []

    async def reporter(job: Job) -> None:
        reports.append(job)

    manager.bind(reporter)
    manager.start(CALLER, "coder", "one")
    await manager.wait_idle()
    assert [job.summary() for job in reports] == [
        "[job j1] coder failed: the server did not answer"
    ]


async def test_a_new_job_does_not_take_an_old_transcript(tmp_path: Path) -> None:
    (tmp_path / "delegates" / "j1").mkdir(parents=True)
    manager, _ = _manager(tmp_path, GatedProvider([_say("x")]))
    assert manager.start(CALLER, "coder", "one").id == "j2"
    await manager.wait_idle()


async def test_a_report_that_cannot_be_handed_over_is_tried_once(tmp_path: Path) -> None:
    provider = GatedProvider([_say("never")])
    provider.gates[0] = asyncio.Event()
    manager, _ = _manager(tmp_path, provider)
    manager.start(CALLER, "coder", "one")
    await asyncio.sleep(0)
    await manager.aclose()

    tries: list[str] = []

    async def broken(job: Job) -> None:
        tries.append(job.id)
        raise KeyError("desk")

    again, _ = _manager(tmp_path, GatedProvider([]))
    again.bind(broken)
    await again.resume()
    third, reports = _manager(tmp_path, GatedProvider([]))
    await third.resume()
    assert tries == ["j1"] and reports == []
    table = json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))
    assert table["jobs"] == {} and table["next"] == 2
