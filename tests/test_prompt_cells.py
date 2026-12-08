"""Custom messages kept out of context, those an `input` hook adds, `run_tool`, and `%`."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import UserMessage
from tau_agent.events import MessageEndEvent, MessageStartEvent
from tau_agent.loop import provider_context
from tau_agent.messages import CustomMessage
from tau_agent.session import JsonlSessionStorage
from tau_agent.session.entries import CustomMessageEntry
from tau_agent.tools import ToolReportedError
from tau_agent.types import JSONValue
from tau_ai import FakeProvider
from tau_ai.events import AssistantMessageEvent
from tau_coding import CodingSession, CodingSessionConfig, SessionManager, TauPaths, tool_proxy
from tau_coding.extensions import CustomMessageView, MessageRenderOptions
from tau_coding.extensions import runtime as runtime_module
from tau_coding.extensions.loader import unload_extension_modules
from tau_coding.ipython_extension import (
    CELL_MESSAGE_TYPE,
    cell_message,
    render_cell,
)
from tau_coding.resources import TauResourcePaths

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _fresh_extension_modules() -> None:
    """Each test finds the module of its own extension in `sys.modules`."""
    unload_extension_modules()


# -- the core: messages kept out of context --------------------------------------


def test_excluded_custom_message_is_not_sent_to_the_model() -> None:
    kept = CustomMessage(custom_type="note", content="for the model")
    excluded = CustomMessage(custom_type="note", content="for me", exclude_from_context=True)
    question = UserMessage(content="hi")

    assert provider_context([kept, excluded, question]) == [kept, question]


def test_exclude_from_context_is_written_only_when_set() -> None:
    plain = CustomMessage(custom_type="note", content="x")
    excluded = CustomMessage(custom_type="note", content="x", exclude_from_context=True)

    assert "excludeFromContext" not in plain.model_dump(exclude_none=True)
    assert excluded.model_dump(exclude_none=True)["excludeFromContext"] is True
    entry = CustomMessageEntry.model_validate(
        {
            "type": "custom_message",
            "id": "a",
            "parent_id": None,
            "timestamp": 1.0,
            "custom_type": "note",
            "content": "x",
            "display": True,
            "exclude_from_context": True,
        }
    )
    assert entry.exclude_from_context is True


# -- a session: what an input hook adds, without a turn ---------------------------

ADDING_EXTENSION = """
from tau_coding.extensions import InputHookResult


def setup_loop(tau):
    async def on_input(event, context):
        if event.text.startswith("add "):
            tau.send_custom_message(
                event.text[4:], custom_type="cell", details={"n": 1}, trigger_turn=False
            )
            return InputHookResult(action="handled")
        if event.text.startswith("mine "):
            tau.send_custom_message(
                event.text[5:], custom_type="cell", trigger_turn=False,
                exclude_from_context=True,
            )
            return InputHookResult(action="handled")
        return None

    tau.on("input", on_input)
"""


def _paths(tmp_path: Path) -> TauResourcePaths:
    return TauResourcePaths(
        root=tmp_path / "home-tau",
        cwd=tmp_path / "project",
        agents_root=tmp_path / "home-agents",
    )


def _config(tmp_path: Path, provider: FakeProvider, body: str) -> CodingSessionConfig:
    paths = _paths(tmp_path)
    extensions = paths.root / "extensions"
    extensions.mkdir(parents=True, exist_ok=True)
    (extensions / "integration.py").write_text(body, encoding="utf-8")
    assert paths.cwd is not None
    paths.cwd.mkdir(parents=True, exist_ok=True)
    return CodingSessionConfig(
        provider=provider,
        model="fake",
        storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
        cwd=paths.cwd,
        resource_paths=paths,
    )


def _reply(text: str) -> list[AssistantMessageEvent]:
    return [assistant_start(), assistant_done({"content": text})]


def _details(message: CustomMessage) -> dict[str, JSONValue]:
    assert isinstance(message.details, dict)
    return message.details


def _custom(messages: object) -> list[CustomMessage]:
    return [
        message for message in cast(list[object], messages) if isinstance(message, CustomMessage)
    ]


async def test_a_handled_prompt_adds_its_messages_at_once_without_a_turn(tmp_path: Path) -> None:
    provider = FakeProvider([[*_reply("ok")]])
    config = _config(tmp_path, provider, ADDING_EXTENSION)
    session = await CodingSession.load(config)

    first = [event async for event in session.prompt("add seen by the model")]
    second = [event async for event in session.prompt("mine not seen")]

    assert provider.calls == []
    for events, text in ((first, "seen by the model"), (second, "not seen")):
        assert [type(event) for event in events] == [MessageStartEvent, MessageEndEvent]
        end = events[1]
        assert isinstance(end, MessageEndEvent)
        assert isinstance(end.message, CustomMessage) and end.message.text == text
    assert [message.text for message in _custom(session.messages)] == [
        "seen by the model",
        "not seen",
    ]

    _ = [event async for event in session.prompt("hello")]

    sent = provider.calls[0][2]
    texts = [getattr(message, "text", "") for message in sent]
    assert "seen by the model" in texts
    assert "not seen" not in texts
    await session.aclose()

    reloaded = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=config.cwd,
            resource_paths=config.resource_paths,
        )
    )
    restored = _custom(reloaded.messages)
    assert [(message.text, message.exclude_from_context) for message in restored] == [
        ("seen by the model", None),
        ("not seen", True),
    ]
    assert restored[0].details == {"n": 1}
    await reloaded.aclose()


async def test_append_custom_message_refuses_a_running_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), ADDING_EXTENSION))
    monkeypatch.setattr(type(session._harness), "is_running", property(lambda self: True))

    with pytest.raises(RuntimeError):
        session.append_custom_message("x", custom_type="cell")
    monkeypatch.undo()
    await session.aclose()


async def test_a_message_added_just_before_closing_is_saved(tmp_path: Path) -> None:
    config = _config(tmp_path, FakeProvider([]), ADDING_EXTENSION)
    session = await CodingSession.load(config)
    session.append_custom_message("last words", custom_type="cell")
    await session.aclose()

    reloaded = await CodingSession.load(replace(config, provider=FakeProvider([])))
    assert [message.text for message in _custom(reloaded.messages)] == ["last words"]
    await reloaded.aclose()


async def test_compaction_does_not_send_what_the_model_never_saw(tmp_path: Path) -> None:
    turns = [f"question {n} " + "context " * 2_000 for n in range(4)]
    provider = FakeProvider([*(_reply(f"answer {n}") for n in range(4)), _reply("## Summary")])
    config = replace(
        _config(tmp_path, provider, ADDING_EXTENSION), auto_compact_token_threshold=40_000
    )
    session = await CodingSession.load(config)
    for text in ("mine secret note", "add public note", *turns):
        _ = [event async for event in session.prompt(text)]

    await session.compact()

    summary_request = provider.calls[-1][2]
    sent = "\n".join(getattr(message, "text", "") for message in summary_request)
    assert "public note" in sent
    assert "secret note" not in sent

    history = next(tool for tool in session.tools if tool.name == "history")
    for query, found in (("public note", True), ("secret note", False)):
        result = await history.execute("call", {"query": query})
        text = "\n".join(getattr(part, "text", "") for part in result.content)
        assert (query in text) is found, text
    await session.aclose()


async def test_a_branch_summary_does_not_send_what_the_model_never_saw(
    tmp_path: Path,
) -> None:
    provider = FakeProvider([_reply("first answer"), _reply("abandoned answer")])
    session = await CodingSession.load(_config(tmp_path, provider, ADDING_EXTENSION))
    _ = [event async for event in session.prompt("first")]
    root_id = session._last_parent_id
    assert root_id is not None
    for text in ("mine secret note", "add public note", "later"):
        _ = [event async for event in session.prompt(text)]

    # No reply is queued, so the summary falls back to the deterministic one.
    await session.branch_to_entry(root_id, summarize=True)
    entries = await JsonlSessionStorage(tmp_path / "session.jsonl").read_all()
    fallback = entries[-1]
    assert fallback.type == "branch_summary"
    assert "public note" in fallback.summary
    assert "secret note" not in fallback.summary
    await session.aclose()

    provider = FakeProvider([_reply("## Summary")])
    session = await CodingSession.load(_config(tmp_path, provider, ADDING_EXTENSION))
    leaf = next(entry.id for entry in reversed(entries) if entry.type == "message")
    await session.branch_to_entry(leaf)
    await session.branch_to_entry(root_id, summarize=True)
    sent = "\n".join(str(getattr(message, "content", "")) for message in provider.calls[-1][2])
    assert "public note" in sent
    assert "secret note" not in sent
    await session.aclose()


async def test_a_message_kept_out_of_context_is_not_counted_in_it(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), ADDING_EXTENSION))
    before = session.context_token_estimate

    session.append_custom_message("x " * 4_000, custom_type="cell", exclude_from_context=True)
    assert session.context_token_estimate == before
    session.append_custom_message("x " * 4_000, custom_type="cell")
    assert session.context_token_estimate > before
    await session.aclose()


async def test_a_new_session_does_not_show_what_the_old_one_added(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    manager = SessionManager(TauPaths(home=paths.root, agents_home=tmp_path / "agents-home"))
    assert paths.cwd is not None
    record = manager.create_session(cwd=paths.cwd, model="fake")
    config = replace(
        _config(tmp_path, FakeProvider([]), ADDING_EXTENSION),
        storage=JsonlSessionStorage(record.path),
        session_id=record.id,
        session_manager=manager,
    )
    session = await CodingSession.load(config)
    session.append_custom_message("old note", custom_type="cell")

    await session.new_session()
    events = [event async for event in session.prompt("add new note")]

    shown = [event.message for event in events if isinstance(event, MessageEndEvent)]
    assert [getattr(message, "text", "") for message in shown] == ["new note"]
    await session.aclose()


# -- run_tool ---------------------------------------------------------------------

TOOL_EXTENSION = """
from tau_exec import TextPart, ToolOutcome, ToolSpec

RESULTS = []


def setup_executor(tau):
    async def echo(args, ctx):
        text = str(args.get("text", ""))
        return ToolOutcome(content=[TextPart(text)], is_error=text == "fail")

    tau.register_tool(
        ToolSpec(
            name="echo",
            label="Echo",
            description="Echo text.",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        ),
        echo,
    )


def setup_loop(tau):
    async def on_input(event, context):
        if event.text.startswith("echo "):
            try:
                result = await context.run_tool("echo", {"text": event.text[5:]})
                RESULTS.append(("ok", result.content[0].text))
            except Exception as error:
                RESULTS.append((type(error).__name__, str(error)))
            try:
                await context.run_tool("nothing", {})
            except KeyError:
                RESULTS.append(("KeyError", "nothing"))
            from tau_coding.extensions import InputHookResult
            return InputHookResult(action="handled")
        return None

    tau.on("input", on_input)
"""


async def test_run_tool_runs_an_extension_tool_for_the_person(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), TOOL_EXTENSION))

    _ = [event async for event in session.prompt("echo hi")]
    _ = [event async for event in session.prompt("echo fail")]

    module = next(
        module
        for name, module in __import__("sys").modules.items()
        if name.startswith("tau_extension_integration") and hasattr(module, "RESULTS")
    )
    assert [
        ("ok", "hi"),
        ("KeyError", "nothing"),
        (ToolReportedError.__name__, "fail"),
        ("KeyError", "nothing"),
    ] == module.RESULTS
    assert session.messages == ()
    await session.aclose()


HOOKED_EXTENSION = """
import asyncio

from tau_agent.tools import AgentTool, AgentToolResult
from tau_coding.extensions import InputHookResult, ToolCallHookResult
from tau_exec import TextPart, ToolOutcome, ToolSpec

SEEN = []
STATE = {}
TEXT = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


def setup_executor(tau):
    async def shout(args, ctx):
        return ToolOutcome(content=[TextPart(str(args["text"]))])

    tau.register_tool(
        ToolSpec(name="shout", label="Shout", description="Shout.", parameters=TEXT),
        shout,
        prepare_arguments=lambda args: {"text": str(args.get("text", "")).upper()},
    )

    async def proxied_wait(args, ctx):
        STATE["proxied"] = "running"
        await ctx.cancel.wait()
        STATE["proxied"] = "signalled"
        return ToolOutcome(content=[TextPart("stopped")])

    tau.register_tool(
        ToolSpec(name="proxied_wait", label="Wait", description="Wait.", parameters={}),
        proxied_wait,
    )


def setup_loop(tau):
    async def stubborn(call_id, args, signal=None, on_update=None):
        STATE["loop"] = "running"
        for _ in range(2):
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                STATE["loop"] = "ignored a cancel"
        return AgentToolResult(content=[])

    tau.register_tool(
        AgentTool(
            name="stubborn",
            label="Stubborn",
            description="Ignores being asked to stop.",
            parameters=TEXT,
            execute_fn=stubborn,
        )
    )

    async def on_input(event, context):
        STATE["context"] = context
        return InputHookResult(action="handled")

    async def on_call(event, context):
        SEEN.append(("call", event.tool_name, dict(event.arguments)))
        if event.arguments.get("text") == "NO":
            return ToolCallHookResult(block=True, reason="not that")
        return None

    async def on_result(event, context):
        SEEN.append(("result", event.tool_name, event.result.text))
        return None

    tau.on("input", on_input)
    tau.on("tool_call", on_call)
    tau.on("tool_result", on_result)
"""


async def _hooked(tmp_path: Path) -> tuple[CodingSession, Any]:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), HOOKED_EXTENSION))
    _ = [event async for event in session.prompt("anything")]
    module = next(
        module
        for name, module in sys.modules.items()
        if name.startswith("tau_extension_integration") and hasattr(module, "SEEN")
    )
    return session, module


async def test_run_tool_takes_the_steps_a_turns_call_takes(tmp_path: Path) -> None:
    session, module = await _hooked(tmp_path)
    context = module.STATE["context"]

    result = await context.run_tool("shout", {"text": "hi"})
    assert result.text == "HI"
    with pytest.raises(ToolReportedError, match="Tool call blocked: not that"):
        await context.run_tool("shout", {"text": "no"})
    with pytest.raises(ToolReportedError, match="text"):
        await context.run_tool("stubborn", {"text": 1})
    assert "stubborn" not in module.STATE

    assert module.SEEN == [
        ("call", "shout", {"text": "HI"}),
        ("result", "shout", "HI"),
        ("call", "shout", {"text": "NO"}),
    ]
    await session.aclose()


@pytest.mark.parametrize("tool", ["stubborn", "proxied_wait"])
async def test_cancelling_run_tool_waits_a_bounded_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    monkeypatch.setattr(runtime_module, "CANCEL_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(tool_proxy, "CANCEL_GRACE_SECONDS", 0.05)
    session, module = await _hooked(tmp_path)
    kind = "loop" if tool == "stubborn" else "proxied"

    call = asyncio.ensure_future(module.STATE["context"].run_tool(tool, {"text": "x"}))
    while module.STATE.get(kind) != "running":
        await asyncio.sleep(0.01)
    call.cancel()
    done, _ = await asyncio.wait({call}, timeout=1.0)

    assert done and call.cancelled()
    assert module.STATE[kind] == ("ignored a cancel" if kind == "loop" else "signalled")
    await session.aclose()


# -- % and %% ----------------------------------------------------------------------


def test_cell_message_cuts_long_output() -> None:
    message = cell_message("print('x' * 10**6)", "x" * 10**6)
    assert len(message) < 25_000
    assert "characters cut" in message


def test_render_cell() -> None:
    view = CustomMessageView(
        custom_type=CELL_MESSAGE_TYPE,
        content="",
        details={
            "code": "[bold]",
            "output": "\n".join(str(n) for n in range(40)),
            "ok": True,
            "images": 0,
            "added_to_context": False,
        },
    )
    short = render_cell(view, MessageRenderOptions(expanded=False))
    assert short.splitlines()[0].endswith("python · not sent to the model")
    assert "\\[bold]" in short
    assert "28 more lines" in short
    assert "39" in render_cell(view, MessageRenderOptions(expanded=True))


IPYTHON_EXTENSION = "from tau_coding.ipython_extension import setup_executor, setup_loop\n"


async def test_percent_runs_python_in_the_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_IPYTHON_PYTHON", sys.executable)  # The tests' Python has IPython.
    provider = FakeProvider([[*_reply("ok")]])
    session = await CodingSession.load(_config(tmp_path, provider, IPYTHON_EXTENSION))
    try:
        assert [prefix.completes for prefix in session.prompt_prefixes if prefix.prefix == "%"] == [
            True
        ]
        results = [
            await session.run_prompt_prefix("%", "x = 41", private=False),
            await session.run_prompt_prefix("%", "x + 1", private=False),
            await session.run_prompt_prefix("%", "print('secret', x)", private=True),
            await session.run_prompt_prefix("%", "1/0", private=False),
        ]
        timed = await session.run_prompt_prefix("%", "%timeit -n1 -r1 x", private=True)
        code = "  x.bit_l"
        completion = await session.complete_prompt_prefix("%", code, len(code))

        assert all(result.ok and len(result.messages) == 1 for result in results)
        assert "per loop" in str(_details(_custom(timed.messages)[0])["output"])
        # The kernel completes the text after `%`, white space and all.
        assert completion is not None
        assert "  x.bit_length" in {
            code[: completion.start] + match.text + code[completion.end :]
            for match in completion.matches
        }

        cells = _custom(session.messages)
        assert [_details(cell)["code"] for cell in cells] == [
            "x = 41",
            "x + 1",
            "print('secret', x)",
            "1/0",
            "%timeit -n1 -r1 x",
        ]
        assert "42" in cells[1].text
        assert cells[2].exclude_from_context is True
        assert "secret 41" in str(_details(cells[2])["output"])
        assert _details(cells[3])["ok"] is False
        assert "ZeroDivisionError" in cells[3].text
        assert provider.calls == []

        _ = [event async for event in session.prompt("what is x?")]
        sent = "\n".join(getattr(message, "text", "") for message in provider.calls[0][2])
        assert "x + 1" in sent
        assert "secret" not in sent
    finally:
        await session.aclose()
