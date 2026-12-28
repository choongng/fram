"""The repeat breaker refuses tool calls that keep giving the same result."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import AgentTool, AgentToolResult, AssistantMessage, TextContent, ToolCall
from tau_agent.messages import assistant_content
from tau_agent.provider_events import AssistantDoneEvent
from tau_agent.session import JsonlSessionStorage
from tau_agent.types import JSONValue
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.guards import (
    REPEATED_CALL_STEP,
    REPEATED_CALL_STOP,
    REPEATED_OUTPUT_STEP,
    REPEATED_WAIT_LIMIT,
    REPEATED_WAIT_STEP,
    ToolCallGuards,
    call_key,
    command_heads,
)
from tau_exec import WsPath
from tau_exec.testing import FakeWorkspace

Args = dict[str, JSONValue]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _tool(
    name: str, ran: list[str], *, changes_workspace: bool = False, text: str | None = None
) -> AgentTool:
    async def execute(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        ran.append(name)
        return AgentToolResult(
            content=[TextContent(text=f"{name}: same" if text is None else text)]
        )

    return AgentTool(
        name=name,
        label=name,
        description=f"{name} something.",
        parameters={"type": "object"},
        execute_fn=execute,
        changes_workspace=changes_workspace,
    )


def _changing_tool(name: str, ran: list[str]) -> AgentTool:
    async def execute(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        ran.append(name)
        return AgentToolResult(content=[TextContent(text=f"found {len(ran)}")])

    return AgentTool(
        name=name,
        label=name,
        description="Look.",
        parameters={"type": "object"},
        execute_fn=execute,
    )


def _turns(calls: list[tuple[str, Args]]) -> list[list[object]]:
    turns: list[list[object]] = [
        [
            assistant_start(model="fake"),
            assistant_done(
                message=AssistantMessage(
                    content=assistant_content(
                        "Calling.", [ToolCall(id=f"call-{i}", name=name, arguments=args)]
                    ),
                    stop_reason="toolUse",
                )
            ),
        ]
        for i, (name, args) in enumerate(calls)
    ]
    done = [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Done"))]
    return [*turns, done]


async def _run(
    tmp_path: Path, tools: list[AgentTool], calls: list[tuple[str, Args]]
) -> tuple[CodingSession, FakeProvider]:
    provider = FakeProvider(_turns(calls))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=tools,
        )
    )
    async for _ in session.prompt("Go."):
        pass
    return session, provider


def _results(session: CodingSession) -> list[str]:
    return [m.text for m in session.messages if m.role == "toolResult"]


@pytest.mark.anyio
async def test_refuses_a_call_repeated_with_the_same_result(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "logs"}
    other: Args = {"where": "tests"}

    session, _ = await _run(
        tmp_path,
        [_tool("look", ran)],
        [("look", same), ("look", same), ("look", same), ("look", other), ("look", same)],
    )

    # The third is refused, and a different call in between does not reset it.
    assert len(ran) == 3
    results = _results(session)
    assert results[2].startswith("Not run: this `look` call ran 2 times in the last 2")
    assert results[4].startswith("Not run: this `look` call ran 2 times in the last 3")
    assert session.messages[-1].text == "Done"


@pytest.mark.anyio
async def test_refuses_two_calls_taken_in_turn(tmp_path: Path) -> None:
    ran: list[str] = []
    a: Args = {"where": "a"}
    b: Args = {"where": "b"}

    session, _ = await _run(tmp_path, [_tool("look", ran)], [("look", a), ("look", b)] * 3)

    assert len(ran) == 4
    assert all(text.startswith("Not run:") for text in _results(session)[4:])


@pytest.mark.anyio
async def test_runs_a_repeated_call_whose_result_changes(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "next"}

    await _run(tmp_path, [_changing_tool("look", ran)], [("look", same)] * 4)

    assert len(ran) == 4


@pytest.mark.anyio
async def test_a_workspace_change_forgets_earlier_results(tmp_path: Path) -> None:
    ran: list[str] = []
    build: Args = {"command": "make"}
    change: Args = {"path": "a.py"}
    calls = [("check", build), ("check", build), ("change", change), ("check", build)]
    calls += [("check", build), ("check", build)]

    session, _ = await _run(
        tmp_path, [_tool("check", ran), _tool("change", ran, changes_workspace=True)], calls
    )

    # Only the third call after the change, with the same result twice since
    # the change, is a repeat.
    assert ran == ["check", "check", "change", "check", "check"]
    assert _results(session)[5].startswith("Not run: this `check` call ran 2 times")


@pytest.mark.anyio
@pytest.mark.parametrize("shell", ["bash", "ipython"])
async def test_a_new_bash_result_forgets_earlier_results(tmp_path: Path, shell: str) -> None:
    ran: list[str] = []
    test: Args = {"command": "pytest -q"}
    fixes: list[Args] = [{"command": f"sed -i 's/a/b/' f{n}.py"} for n in range(3)]
    calls = [("check", test)]
    for fix in fixes:
        calls += [(shell, fix), ("check", test)]
    counter = iter(range(100))
    bash = _tool(shell, ran)

    async def execute(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        ran.append("bash")
        return AgentToolResult(content=[TextContent(text=f"fix {next(counter)}")])

    session, _ = await _run(
        tmp_path, [_tool("check", ran), replace(bash, execute_fn=execute)], calls
    )

    # Each fix through bash gave a result of its own, so the same failing
    # test after it is run again.
    assert ran.count("check") == 4
    assert not any(text.startswith("Not run:") for text in _results(session))


@pytest.mark.anyio
async def test_two_bash_commands_taken_in_turn_are_still_caught(tmp_path: Path) -> None:
    ran: list[str] = []
    a: Args = {"command": "cat a.txt"}
    b: Args = {"command": "cat b.txt"}

    session, _ = await _run(tmp_path, [_tool("bash", ran)], [("bash", a), ("bash", b)] * 4)

    # The first run of each is new, so the pair is caught one round later
    # than two calls that change nothing.
    assert len(ran) == 5
    assert all(text.startswith("Not run:") for text in _results(session)[5:])


@pytest.mark.anyio
async def test_a_repeated_change_is_still_caught_and_told_to_check_it(tmp_path: Path) -> None:
    ran: list[str] = []
    change: Args = {"path": "a.py"}

    session, _ = await _run(
        tmp_path, [_tool("change", ran, changes_workspace=True)], [("change", change)] * 3
    )

    assert ran == ["change", "change"]
    assert "That change is already made" in _results(session)[2]


@pytest.mark.anyio
async def test_a_change_made_again_after_another_change_runs(tmp_path: Path) -> None:
    # Writing a.py back to an earlier content after a different write is a real
    # change, so it is not refused as one already made.
    ran: list[str] = []
    first: Args = {"path": "a.py", "content": "one"}
    second: Args = {"path": "a.py", "content": "two"}

    session, _ = await _run(
        tmp_path,
        [_tool("change", ran, changes_workspace=True)],
        [("change", first), ("change", first), ("change", second), ("change", first)],
    )

    assert ran == ["change"] * 4
    assert not any(text.startswith("Not run:") for text in _results(session))


@pytest.mark.anyio
async def test_a_change_repeated_between_test_runs_is_still_caught(tmp_path: Path) -> None:
    # A test run's output moves with its timing, but it changes nothing, so the
    # same write made between runs is still a change already made.
    ran: list[str] = []
    write: Args = {"path": "a.py", "content": "one"}
    test: Args = {"command": "pytest -q"}
    counter = iter(range(100))
    bash = _tool("bash", ran)

    async def execute(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        ran.append("bash")
        return AgentToolResult(content=[TextContent(text=f"1 failed in 0.{next(counter)}s")])

    session, _ = await _run(
        tmp_path,
        [_tool("change", ran, changes_workspace=True), replace(bash, execute_fn=execute)],
        [("change", write), ("bash", test)] * 3,
    )

    assert ran.count("change") == 2
    assert _results(session)[4].startswith("Not run:")


@pytest.mark.anyio
async def test_a_repeated_failed_change_quotes_the_failure(tmp_path: Path) -> None:
    ran: list[str] = []
    change: Args = {"path": "a.py"}

    async def fail(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        ran.append("change")
        raise ValueError("old text not found")

    tool = AgentTool(
        name="change",
        label="change",
        description="Change something.",
        parameters={"type": "object"},
        execute_fn=fail,
        changes_workspace=True,
    )

    session, _ = await _run(tmp_path, [tool], [("change", change)] * 3)

    assert ran == ["change", "change"]
    assert "It said: old text not found" in _results(session)[2]
    assert "already made" not in _results(session)[2]


@pytest.mark.anyio
async def test_a_repeated_error_is_asked_to_be_acted_on(tmp_path: Path) -> None:
    async def fail(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        raise ValueError("no such table: users")

    tool = AgentTool(
        name="query",
        label="query",
        description="Query something.",
        parameters={"type": "object"},
        execute_fn=fail,
    )

    session, _ = await _run(tmp_path, [tool], [("query", {"sql": "x"})] * 3)

    assert "It said: no such table: users Do what that result asks" in _results(session)[2]
    assert "answer now" not in _results(session)[2]


@pytest.mark.anyio
async def test_a_repeated_empty_result_asks_for_a_different_step(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "logs"}

    session, _ = await _run(tmp_path, [_tool("look", ran, text="")], [("look", same)] * 3)

    assert "It gave no output each time" in _results(session)[2]
    assert "It said:" not in _results(session)[2]


@pytest.mark.anyio
async def test_refusal_quotes_the_earlier_result_once(tmp_path: Path) -> None:
    head = "save: nothing written because that name is not allowed here. " * 6
    ran: list[str] = []
    args: Args = {"names": ["x", "y"]}

    session, _ = await _run(
        tmp_path, [_tool("save", ran, text=f"{head}\nLeave it out.")], [("save", args)] * 4
    )

    assert ran == ["save", "save"]
    results = _results(session)
    assert f"It said: {head.strip()[:300]}" in results[2]
    assert head.strip()[:301] not in results[2] and "Leave it out." not in results[2]
    assert "It said:" not in results[3]
    assert "quoted in this call's first refusal" in results[3]


@pytest.mark.anyio
async def test_refusal_quotes_the_sentence_holding_the_requested_call(tmp_path: Path) -> None:
    why = "apply: not changed because nothing differs from the file on disk. " * 5
    ask = 'Send apply target="a" mode="full" to go on.'
    ran: list[str] = []
    args: Args = {"target": "a"}

    session, _ = await _run(
        tmp_path, [_tool("apply", ran, text=f"{why}{ask}\nThen stop.")], [("apply", args)] * 3
    )

    assert f"It said: {ask} Do what that result asks" in _results(session)[2]
    assert why.strip()[:300] not in _results(session)[2]


@pytest.mark.anyio
async def test_refuses_a_tool_run_through_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # util-linux ships a `look` program; this test's `look` is only a tool.
    which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda name, *a, **k: None if name == "look" else which(name, *a, **k)
    )
    ran: list[str] = []
    calls: list[tuple[str, Args]] = [
        ("bash", {"command": "cd /tmp && look"}),
        ("bash", {"command": "ls && echo hi"}),
    ]

    session, _ = await _run(tmp_path, [_tool("bash", ran), _tool("look", [])], calls)

    assert ran == ["bash"]
    assert _results(session)[0].startswith("Not run: `look` is one of your tools")


@pytest.mark.anyio
async def test_whether_a_tool_name_is_a_program_is_the_workspaces_to_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This machine has neither program. The workspace the command would run in
    # has `look` and not `peek`.
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    workspace = FakeWorkspace(programs={"look": "/usr/bin/look"})
    ran: list[str] = []
    tools = [_tool("bash", ran), _tool("look", []), _tool("peek", [])]
    provider = FakeProvider(_turns([("bash", {"command": "look"}), ("bash", {"command": "peek"})]))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=tools,
            workspace=workspace,
        )
    )

    async for _ in session.prompt("Go."):
        pass

    assert ran == ["bash"]
    assert _results(session)[1].startswith("Not run: `peek` is one of your tools")
    await session.aclose()


@pytest.mark.anyio
async def test_a_workspace_that_cannot_say_does_not_stop_the_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Unreachable(FakeWorkspace):
        async def which(self, names: Sequence[str]) -> Mapping[str, WsPath | None]:
            raise RuntimeError("connection lost")

    ran: list[str] = []
    tools = [_tool("bash", ran), _tool("look", [])]
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider(_turns([("bash", {"command": "look"})])),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=tools,
            workspace=Unreachable(),
        )
    )

    with caplog.at_level("WARNING", logger="tau_coding.session"):
        async for _ in session.prompt("Go."):
            pass

    # Nothing was learned, so the command is left alone and runs.
    assert ran == ["bash"]
    assert "could not ask the workspace for ['look']" in caplog.text
    await session.aclose()


def test_a_tool_name_nobody_has_looked_up_is_left_alone() -> None:
    tools = [_tool("bash", []), _tool("look", [])]
    guards = ToolCallGuards(tools=lambda: tools, stop_run=lambda: None)
    call = ToolCall(id="c", name="bash", arguments={"command": "cd /tmp && look"})

    assert guards.programs_to_look_up(call) == ["look"]
    assert guards.problem(call) is None

    guards.learn_programs({"look": False})

    assert "`look` is one of your tools" in (guards.problem(call) or "")
    # The answer outlasts a run, and is asked for again: a program can be installed.
    guards.reset()
    assert "`look` is one of your tools" in (guards.problem(call) or "")
    assert guards.programs_to_look_up(call) == ["look"]

    guards.learn_programs({"look": True})

    assert guards.problem(call) is None
    # A program that was found is not asked about again.
    assert guards.programs_to_look_up(call) == []


@pytest.mark.parametrize("command", ["history | tail", "echo x | read v"])
def test_a_shell_builtin_named_like_a_tool_is_left_alone(command: str) -> None:
    tools = [_tool("bash", []), _tool("read", []), _tool("history", [])]
    guards = ToolCallGuards(tools=lambda: tools, stop_run=lambda: None)

    assert guards.problem(ToolCall(id="c", name="bash", arguments={"command": command})) is None


def test_a_repeat_of_a_cut_read_quotes_the_offset_to_go_on_from() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})
    result = AgentToolResult(content=[TextContent(text="first line\nsecond line")])
    note = "[Read cut: lines 1-2. Use offset=3 to continue.]"
    shown = AgentToolResult(content=[TextContent(text=f"first line\n{note}")])

    guards.record(call, result, shown, False)
    guards.record(call, result, shown, False)

    problem = guards.problem(call)
    assert problem is not None and f"It said: {note}" in problem


@pytest.mark.parametrize(
    ("command", "heads"),
    [
        ("cd /tmp && look", ["cd", "look"]),
        # A commit message's lines do not run, whatever word they begin with.
        ("git commit -F - <<'EOF'\nfix: x\n\nlook at it\nEOF\nlook", ["git", "look"]),
        ("cat <<-END\n\tlook\n\tEND\necho ok", ["cat", "echo"]),
        ('git commit -m "first\nlook again" && ls', ["git", "ls"]),
        ("echo 'a; look'; ls | grep x", ["echo", "ls", "grep"]),
        ("cat <<< look", ["cat"]),
    ],
)
def test_command_heads_skip_heredoc_bodies_and_quotes(command: str, heads: list[str]) -> None:
    assert command_heads(command) == heads


def test_call_key_ignores_duplicate_list_entries() -> None:
    def key(arguments: Args, name: str = "apply") -> str:
        return call_key(ToolCall(id="c", name=name, arguments=arguments))

    base = key({"target": "a", "paths": ["a.py", "b.py"]})
    assert key({"target": "a", "paths": ["a.py", "b.py", "a.py", "a.py"]}) == base
    assert key({"target": "a", "paths": ["a.py", "a.py", "b.py", "b.py"]}) == base
    nested = key({"opts": {"paths": ["x", "y"]}})
    assert key({"opts": {"paths": ["x", "x", "y", "x"]}}) == nested

    assert key({"target": "a", "paths": ["b.py", "a.py"]}) != base
    assert key({"target": "a", "paths": ["a.py"]}) != base
    assert key({"target": "b", "paths": ["a.py", "b.py"]}) != base
    assert key({"flags": [1, True]}) != key({"flags": [1]})
    assert key({"target": "a", "paths": ["a.py", "b.py"]}, name="save") != base


@pytest.mark.anyio
async def test_a_run_that_keeps_repeating_ends_aborted_with_the_reason(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "logs"}

    session, provider = await _run(tmp_path, [_tool("look", ran)], [("look", same)] * 20)

    # Two run, eight are refused, and no request follows the eighth refusal.
    assert len(ran) == 2
    assert len(provider.calls) == 10
    final = session.messages[-1]
    assert isinstance(final, AssistantMessage)
    assert final.stop_reason == "aborted"
    assert final.error_message == (
        "Not run, and the run is stopped: 8 tool calls were refused this run, with too few "
        "new results between them."
    )


@pytest.mark.anyio
async def test_a_call_cut_off_at_the_output_limit_does_not_count_as_run(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "logs"}
    turns: list[list[object]] = [
        [
            assistant_start(model="fake"),
            AssistantDoneEvent(
                reason="length",
                message=AssistantMessage(
                    content=assistant_content(
                        "Calling.", [ToolCall(id=f"call-{i}", name="look", arguments=same)]
                    ),
                    stop_reason="length",
                ),
            ),
        ]
        for i in range(3)
    ]
    done = [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Done"))]
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([*turns, done]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=[_tool("look", ran)],
        )
    )

    async for _ in session.prompt("Go."):
        pass

    assert ran == []
    assert not any("call ran" in text for text in _results(session))


@pytest.mark.anyio
async def test_each_run_starts_with_a_clean_record(tmp_path: Path) -> None:
    ran: list[str] = []
    same: Args = {"where": "logs"}
    provider = FakeProvider([*_turns([("look", same)] * 2), *_turns([("look", same)] * 2)])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=[_tool("look", ran)],
        )
    )

    for prompt in ("First.", "Second."):
        async for _ in session.prompt(prompt):
            pass

    assert len(ran) == 4


def test_the_refusal_countdown_reads_as_a_sentence() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})

    notes = [guards.verdict(call, "it repeats.")[1] for _ in range(REPEATED_CALL_STOP - 1)]

    assert notes[-2] is not None and notes[-2].endswith("2 more refused calls stop the run.")
    assert notes[-1] is not None and notes[-1].endswith("1 more refused call stops the run.")


def test_a_refused_search_is_refused_again_after_a_new_command_clears_the_record() -> None:
    # New bash commands clear the record of earlier calls, so a model could
    # slip a couple in between repeats and run a refused grep twice more.
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    grep = ToolCall(id="g", name="bash", arguments={"command": "grep -n execute a.py"})
    other = ToolCall(id="o", name="bash", arguments={"command": "grep -n other b.py"})
    out = AgentToolResult(content=[TextContent(text="12: execute()")])
    guards.record(grep, out, out, False)
    guards.record(grep, out, out, False)
    assert guards.check(grep)[0]

    guards.record(other, out, out, False)
    assert guards.problem(grep) is None  # the new command may have changed a.py
    guards.record(grep, out, out, False)

    problem = guards.problem(grep)
    assert problem is not None
    assert "was refused as a repeat before, and ran again with the same result" in problem


def test_a_refused_search_that_now_gives_something_new_is_not_refused() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    grep = ToolCall(id="g", name="bash", arguments={"command": "grep -n execute a.py"})
    other = ToolCall(id="o", name="bash", arguments={"command": "sed -i s/x/execute/ a.py"})
    out = AgentToolResult(content=[TextContent(text="12: execute()")])
    new = AgentToolResult(content=[TextContent(text="3: execute\n12: execute()")])
    guards.record(grep, out, out, False)
    guards.record(grep, out, out, False)
    assert guards.check(grep)[0]

    guards.record(other, out, out, False)
    guards.record(grep, new, new, False)

    assert guards.problem(grep) is None


def _out(text: str) -> AgentToolResult:
    return AgentToolResult(content=[TextContent(text=text)])


def _step(guards: ToolCallGuards, call: ToolCall, result: AgentToolResult) -> bool:
    """Offer `call` to the guards, as a session does; run it if let through.

    Returns whether it was refused.
    """
    refused, _ = guards.check(call)
    if not refused and guards.take_cleared(call):
        guards.record(call, result, result, False)
    return refused


def _grep_loop(guards: ToolCallGuards, new_calls_per_refusal: int, cycles: int) -> int:
    """Re-run one grep, each time after new commands with new output.

    Each new command clears the record of earlier reads, so the grep runs
    once and is then refused. Returns the refusals.
    """
    grep = ToolCall(id="g", name="bash", arguments={"command": "grep -n execute a.py"})
    same = _out("12: execute()")
    refusals = sum(_step(guards, grep, same) for _ in range(3))
    for i in range(cycles):
        for j in range(new_calls_per_refusal):
            ls = ToolCall(id=f"l{i}.{j}", name="bash", arguments={"command": f"ls d{i}.{j}"})
            _step(guards, ls, _out(f"file{i}.{j}"))
        refusals += sum(_step(guards, grep, same) for _ in range(2))
    return refusals


def test_a_run_that_slips_a_new_call_between_repeats_is_stopped() -> None:
    stopped: list[bool] = []
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: stopped.append(True))

    _grep_loop(guards, new_calls_per_refusal=1, cycles=200)

    assert stopped


def test_refusals_taken_in_turn_with_new_results_are_stopped() -> None:
    stopped: list[bool] = []
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: stopped.append(True))
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})

    for i in range(200):
        guards.verdict(call, "it repeats.")
        read = ToolCall(id=f"r{i}", name="read", arguments={"path": f"b{i}.py"})
        assert not _step(guards, read, _out(f"b{i}"))

    assert stopped


def test_a_run_whose_calls_mostly_give_new_results_is_not_stopped() -> None:
    stopped: list[bool] = []
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: stopped.append(True))

    refusals = _grep_loop(guards, new_calls_per_refusal=2, cycles=200)

    assert refusals > REPEATED_CALL_STOP
    assert not stopped


def test_a_result_seen_before_takes_nothing_off_the_count() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})
    other = ToolCall(id="o", name="read", arguments={"path": "b.py"})
    _step(guards, other, _out("b"))

    for _ in range(3):
        guards.verdict(call, "it repeats.")
    _step(guards, other, _out("b"))
    note = guards.verdict(call, "it repeats.")[1]

    assert note is not None and note.endswith(
        f"{REPEATED_CALL_STOP - 4} more refused calls stop the run."
    )


def test_the_stop_reports_every_refusal_of_the_run() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    notes: list[str | None] = []
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})

    for i in range(3 * REPEATED_CALL_STOP):
        _step(guards, ToolCall(id=f"n{i}", name="read", arguments={"path": f"{i}"}), _out(f"{i}"))
        notes.append(guards.verdict(call, "it repeats.")[1])

    last = next(note for note in notes if note is not None and "the run is stopped" in note)
    total = notes.index(last) + 1
    assert total > REPEATED_CALL_STOP
    assert f"{total} tool calls were refused this run" in last


def test_a_call_whose_result_changed_since_its_refusal_is_not_refused() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    read = ToolCall(id="r", name="read", arguments={"path": "a.py"})
    clear = ToolCall(id="b", name="bash", arguments={"command": "make"})
    old, new = _out("def f(): pass"), _out("def f(): return 1")
    guards.record(read, old, old, False)
    guards.record(read, old, old, False)
    assert guards.problem(read) is not None
    guards.problem(read)  # the refusal

    guards.record(clear, _out("built"), _out("built"), False)
    guards.record(read, new, new, False)
    guards.record(read, old, old, False)

    assert guards.problem(read) is None


def test_only_the_latest_refusals_are_remembered() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    reads = [ToolCall(id=f"r{i}", name="read", arguments={"path": f"{i}.py"}) for i in range(12)]
    same = _out("same")
    for read in reads:
        guards.record(read, same, same, False)
        guards.record(read, same, same, False)
        assert guards.problem(read) is not None
    guards.record(
        ToolCall(id="b", name="bash", arguments={"command": "make"}), _out("x"), _out("x"), False
    )

    guards.record(reads[0], same, same, False)
    guards.record(reads[-1], same, same, False)

    assert guards.problem(reads[0]) is None
    assert guards.problem(reads[-1]) is not None


@pytest.mark.parametrize("failed", [False, True])
def test_a_repeated_search_is_told_to_use_its_output(failed: bool) -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    grep = ToolCall(id="g", name="bash", arguments={"command": "grep -n execute a.py"})
    out = _out("12: execute()")
    guards.record(grep, out, out, failed)
    guards.record(grep, out, out, failed)

    problem = guards.problem(grep)

    assert problem is not None and problem.endswith(
        f"It said: 12: execute() {REPEATED_OUTPUT_STEP}"
    )


def test_output_naming_a_tool_below_its_quote_is_still_plain_output() -> None:
    tools = [_tool("read", [])]
    guards = ToolCallGuards(tools=lambda: tools, stop_run=lambda: None)
    grep = ToolCall(id="g", name="bash", arguments={"command": "grep -n data a.py"})
    out = _out("12: data = 1\n40: data = read(path)")
    guards.record(grep, out, out, False)
    guards.record(grep, out, out, False)

    problem = guards.problem(grep)

    assert problem is not None and problem.endswith(REPEATED_OUTPUT_STEP)


def test_a_repeat_of_a_cut_read_is_asked_to_go_on_from_the_cut() -> None:
    guards = ToolCallGuards(tools=lambda: [], stop_run=lambda: None)
    call = ToolCall(id="c", name="read", arguments={"path": "a.py"})
    result = _out("first line\nsecond line")
    shown = _out("first line\n[Read cut: lines 1-1. Use offset=2 to continue.]")
    guards.record(call, result, shown, False)
    guards.record(call, result, shown, False)

    problem = guards.problem(call)

    assert problem is not None and problem.endswith(REPEATED_CALL_STEP)


async def _repeat_refusal(tmp_path: Path, text: str) -> str:
    """The refusal of a third identical `read` whose result is `text`."""

    async def execute(
        tool_call_id: object, arguments: object, signal: object = None, on_update: object = None
    ) -> AgentToolResult:
        return AgentToolResult(content=[TextContent(text=text)])

    read = AgentTool(
        name="read",
        label="read",
        description="Read a file.",
        parameters={"type": "object"},
        execute_fn=execute,
        output_window="head",
    )
    call = ToolCall(id="call", name="read", arguments={"path": "data.txt"})
    turns: list[list[object]] = [
        [
            assistant_start(model="fake"),
            assistant_done(
                message=AssistantMessage(
                    content=assistant_content(
                        "Reading.", [call.model_copy(update={"id": f"call-{i}"})]
                    ),
                    stop_reason="toolUse",
                )
            ),
        ]
        for i in range(3)
    ]
    turns.append(
        [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Done"))]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider(turns),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            tools=[read],
        )
    )
    async for _ in session.prompt("Go."):
        pass
    refusal = [m for m in session.messages if m.role == "toolResult"][2].text
    assert refusal.startswith("Not run: this `read` call ran 2 times")
    return refusal


@pytest.mark.anyio
async def test_repeat_refusal_quotes_the_read_cut_continuation(tmp_path: Path) -> None:
    # A refused re-read of a cut file quotes where to continue from, not the
    # file's first line.
    text = "\n".join(f"line {i}" for i in range(20_000))
    refusal = await _repeat_refusal(tmp_path, text)
    said = refusal.split("It said: ", 1)[1]
    assert said.startswith("[Read cut: lines 1-")
    assert "continue with offset=" in said
    assert "line 0" not in said


@pytest.mark.anyio
async def test_repeat_refusal_head_is_first_line_for_an_uncut_result(tmp_path: Path) -> None:
    refusal = await _repeat_refusal(tmp_path, "\nfirst line\nlater lines")
    assert "It said: first line Running it again shows you the same output." in refusal
    assert "answer now" in refusal
    assert "Read cut" not in refusal


def _bash(command: str) -> ToolCall:
    return ToolCall(id="c", name="bash", arguments={"command": command})


def _guards() -> ToolCallGuards:
    return ToolCallGuards(tools=lambda: [], stop_run=lambda: None)


@pytest.mark.parametrize(
    "command",
    [
        "sleep 10; tail job.log",
        "tail job.log && sleep 10",
        "for i in 1 2 3; do sleep 5; tail job.log; done",
    ],
)
def test_a_job_that_goes_on_can_be_waited_for_but_not_for_ever(command: str) -> None:
    guards = _guards()

    refused = [_step(guards, _bash(command), _out("building")) for _ in range(7)]

    assert refused == [False] * REPEATED_WAIT_LIMIT + [True] * 2
    problem = guards.problem(_bash(command))
    assert problem is not None and problem.endswith(REPEATED_WAIT_STEP)


def test_a_look_at_a_job_after_a_wait_of_its_own_is_no_repeat() -> None:
    guards = _guards()
    wait, look = _bash("sleep 30"), _bash("tail job.log")

    refused = []
    # The look's first result is new, which forgets the first wait.
    for _ in range(REPEATED_WAIT_LIMIT + 1):
        refused += [_step(guards, wait, _out("")), _step(guards, look, _out("building"))]

    assert refused == [False] * 2 * (REPEATED_WAIT_LIMIT + 1)
    # The wait is refused in the end, and with no wait between them so are the looks.
    assert _step(guards, wait, _out("")) is True
    assert _step(guards, look, _out("building")) is False
    assert _step(guards, look, _out("building")) is True


def test_two_waits_taken_in_turn_are_still_caught() -> None:
    guards = _guards()
    calls = [_bash("sleep 9; tail a.log"), _bash("sleep 9; tail b.log")]

    refused = [_step(guards, call, _out("building")) for call in calls * 8]

    assert any(refused)


def test_waits_of_different_lengths_taken_in_turn_come_to_an_end() -> None:
    guards = _guards()
    calls = [_bash(f"sleep {n}; tail job.log") for n in (10, 20, 30)]

    refused = [_step(guards, call, _out("building")) for call in calls * 8]

    assert not any(refused[:9])
    assert all(refused[12:])


def test_changing_waits_do_not_let_another_call_repeat_for_ever() -> None:
    guards = _guards()
    look = _bash("cat a.py")

    refused = []
    for n in range(20):
        refused.append(_step(guards, look, _out("same")))
        _step(guards, _bash(f"sleep {n % 3}"), _out(""))

    assert not any(refused[:9])
    assert all(refused[-4:])


def test_a_new_result_lets_a_job_be_waited_for_again() -> None:
    guards = _guards()
    poll = _bash("sleep 10; tail job.log")

    refused = [
        _step(guards, poll, _out(f"step {step}"))
        for step in range(8)
        for _ in range(REPEATED_WAIT_LIMIT - 1)
    ]

    assert not any(refused)


@pytest.mark.parametrize(
    "command",
    ["time sleep 5", "timeout 60 sleep 5; tail job.log", "/bin/sleep 5 && tail job.log"],
)
def test_a_sleep_behind_another_word_is_a_wait(command: str) -> None:
    guards = _guards()

    refused = [_step(guards, _bash(command), _out("building")) for _ in range(4)]

    assert not any(refused)


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn sleep src",
        "echo 'a; sleep 3'",
        "cat > run.sh <<'EOF'\nsleep 5\nEOF",
    ],
)
def test_a_command_that_only_names_sleep_does_not_wait(command: str) -> None:
    guards = _guards()

    refused = [_step(guards, _bash(command), _out("a.py:1")) for _ in range(3)]

    assert refused == [False, False, True]


def test_the_same_check_runs_again_after_each_quiet_edit_in_the_shell() -> None:
    guards = _guards()

    refused = []
    for n in range(4):
        refused.append(_step(guards, _bash(f"sed -i s/{n}/x/ a.py"), _out("")))
        refused.append(_step(guards, _bash("pytest -q"), _out("1 failed")))

    assert refused == [False] * 8
