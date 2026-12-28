"""A shared instance: every scope of its adapters in one session, by handle."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pi_event_helpers import (
    assistant_done,
    assistant_error,
    assistant_start,
    text_delta,
    tool_call_end,
)
from tau_agent.events import MessageEndEvent
from tau_agent.messages import AssistantMessage, CustomMessage, TextContent, ToolCall
from tau_agent.provider_events import AssistantMessageEvent
from tau_ai.fake import FakeProvider
from tau_coding.adapters import AdapterHost, Record, Route, ScopeState, ScopeStore, SessionPlan
from tau_coding.adapters.envelope import ENVELOPE_TYPE
from tau_coding.adapters.instances import CodingInstances
from tau_coding.adapters.policy import Wake, WakeMode
from tau_coding.adapters.shared import (
    FROM_OWNER,
    PREAMBLE,
    REMINDER_TYPE,
    SharedAdapter,
    SharedInstance,
)
from tau_exec import ToolOutcome, ToolSpec
from tau_exec.adapters import (
    AdapterRegistry,
    Audience,
    Grant,
    InboundEvent,
    Line,
    ScopeCallContext,
    ScopeHost,
    ScopeRef,
    ScopeRefused,
    ScopeTools,
    Sender,
    require_str,
    text_outcome,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


PRINCIPALS = """
[[principal]]
id = "me"
roles = ["owner"]
links = [{ adapter = "chat", user = "U0" }]

[[principal]]
id = "sam"
links = [{ adapter = "chat", user = "U1" }]

[[principal]]
id = "pat"
links = [{ adapter = "chat", user = "U2" }]
"""

_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


@dataclass
class FakeSource:
    """A chat (scopes list their members) or a board (they do not)."""

    name: str
    tool: str
    members: Mapping[str, frozenset[str]] | None = None
    """Each thread's members, for a chat; None for a board."""
    credentialed: bool = False
    pending: list[InboundEvent] = field(default_factory=list)
    outbox: list[tuple[str, str]] = field(default_factory=list)
    refuse: set[str] = field(default_factory=set)
    closed: int = 0

    def say(self, key: str, text: str, *, kind: str = "message", user: str = "U1") -> None:
        self.pending.append(
            InboundEvent(
                scope=ScopeRef(self.name, key),
                kind=kind,
                text=text,
                sender=Sender(user, user.lower()),
                title=f"{self.name} {key}",
            )
        )

    async def poll(self, cursor: str | None) -> tuple[Sequence[InboundEvent], str | None]:
        events, self.pending = self.pending, []
        return events, str(int(cursor or 0) + len(events))

    def _tools(self, ref: ScopeRef) -> ScopeTools:
        if self.members is None:
            audience = Audience("board")
        else:
            audience = Audience(f"thread:{ref.key}", self.members.get(ref.key, frozenset()))
        tools = ScopeTools(ref, audience)

        async def act(arguments: Mapping[str, object], ctx: ScopeCallContext) -> ToolOutcome:
            del ctx
            self.outbox.append((ref.key, require_str(arguments, "text")))
            return text_outcome("done")

        tools.add(self.tool, f"Do {self.tool}.", _SCHEMA, act)

        async def close() -> None:
            self.closed += 1

        tools.on_close(close)
        return tools

    def scope_tool_specs(self) -> Sequence[ToolSpec]:
        return self._tools(ScopeRef(self.name, "")).tool_specs()

    async def open_scope(self, ref: ScopeRef, grant: Grant) -> ScopeHost:
        del grant
        if ref.key in self.refuse:
            raise ScopeRefused(ref.key)
        return self._tools(ref)


@dataclass
class BoardWithTools(FakeSource):
    """A board with its own `comment`, which needs no card."""

    def adapter_tool_specs(self) -> Sequence[ToolSpec]:
        return [ToolSpec(self.tool, self.tool, "Comment on the board.", _SCHEMA)]

    async def call_adapter_tool(
        self, name: str, arguments: Mapping[str, object], ctx: ScopeCallContext
    ) -> ToolOutcome:
        del ctx
        assert name == self.tool
        text = require_str(arguments, "text")
        if text == "full":
            return text_outcome("the board is full", is_error=True)
        self.outbox.append(("board", text))
        return text_outcome("noted")


class Everything:
    """Wakes for every event but a note, which it records."""

    def route(self, event: InboundEvent, scope: ScopeState) -> Route:
        del scope
        return Record() if event.kind == "note" else Wake("engaged")

    def plan(self, scope: ScopeState, mode: WakeMode) -> SessionPlan:
        return SessionPlan()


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


@dataclass
class Run:
    host: AdapterHost
    instance: SharedInstance
    provider: FakeProvider


def _run(
    tmp_path: Path,
    sources: Sequence[FakeSource],
    streams: list[list[AssistantMessageEvent]],
    *,
    members: frozenset[str] = frozenset({"owner", "sam"}),
    queue_cap: int = 20,
    settle: float = 0.0,
    guidance: Mapping[str, str] | None = None,
    speaks: Mapping[str, str] | None = None,
    **factory: object,
) -> Run:
    principals = tmp_path / "principals.toml"
    principals.write_text(PRINCIPALS, encoding="utf-8")
    registry = AdapterRegistry(allow_credentialed=False)
    for source in sources:
        registry.add(source)
    provider = FakeProvider(streams)
    store = ScopeStore(tmp_path / "adapters")
    instances = CodingInstances(provider, "fake", **factory)  # type: ignore[arg-type]
    instance = SharedInstance(
        "desk",
        root=tmp_path / "sessions" / "desk",
        store=store,
        factory=instances,
        adapters={
            source.name: SharedAdapter(
                source,
                visible_to=frozenset({"owner"}) if source.members is None else None,
                mergeable=frozenset({"edited"}),
                settle=settle,
                guidance=(guidance or {}).get(source.name, ""),
                speaks=(speaks or {}).get(source.name, ""),
            )
            for source in sources
        },
        members=members,
        principals_path=principals,
        system="Help the team.",
        queue_cap=queue_cap,
    )
    host = AdapterHost(
        registry,
        {source.name: Everything() for source in sources},
        store,
        instances=instances,
        principals_path=principals,
        shared={source.name: instance for source in sources},
    )
    return Run(host, instance, provider)


def _chat() -> FakeSource:
    return FakeSource(
        "chat",
        "reply",
        members={"t1": frozenset({"U1"}), "t2": frozenset({"U0", "U1"}), "t3": frozenset({"U2"})},
    )


def _board() -> FakeSource:
    return FakeSource("kanban", "comment")


def _envelopes(messages: Sequence[object]) -> list[str]:
    return [
        m.text for m in messages if isinstance(m, CustomMessage) and m.custom_type == ENVELOPE_TYPE
    ]


def _tool_results(messages: Sequence[object]) -> list[str]:
    return [str(m) for m in messages if type(m).__name__ == "ToolResultMessage"]


async def _settle(run: Run) -> None:
    await run.host.poll_once()
    await run.host.wait_idle()


async def test_two_adapters_share_one_transcript_by_handle(tmp_path: Path) -> None:
    chat, board = _chat(), _board()
    run = _run(
        tmp_path,
        [chat, board],
        [
            _call("chat_reply", {"handle": "c1", "text": "on it"}, "a"),
            _call("kanban_comment", {"handle": "k2", "text": "started"}, "b"),
            _say("done"),
        ],
        guidance={"chat": "In chat, be brief."},
    )
    chat.say("t1", "the build is red")
    board.say("card-9", "fix login", kind="claimed")
    await _settle(run)

    assert run.host.failures == [] and run.instance.failures == []
    [first] = _envelopes(run.provider.calls[0][2])
    assert 'handle="c1"' in first and 'handle="k2"' in first
    assert "the build is red" in first and "fix login" in first
    assert chat.outbox == [("t1", "on it")]
    assert board.outbox == [("card-9", "started")]
    # The tools take `handle`; the system prompt explains handles, then each
    # adapter's guidance, then the type's own.
    tools = {tool.name: tool for tool in run.instance.tools}
    assert set(tools) == {"chat_reply", "kanban_comment"}
    assert tools["chat_reply"].parameters["required"] == ["text", "handle"]
    system = str(run.provider.calls[0][1])
    assert system == f"{PREAMBLE}\n\nIn chat, be brief.\n\nHelp the team."
    # One transcript; every backlog delivered and every scope finished.
    assert (tmp_path / "sessions" / "desk" / "messages.jsonl").exists()
    for ref in (ScopeRef("chat", "t1"), ScopeRef("kanban", "card-9")):
        assert run.host.store.backlog(ref) == []
        assert not run.host.store.load(ref).unfinished
    # A scope host lasts one prompt.
    assert (chat.closed, board.closed) == (1, 1)


async def test_a_handle_not_given_is_refused(tmp_path: Path) -> None:
    chat, board = _chat(), _board()
    run = _run(
        tmp_path,
        [chat, board],
        [
            _call("chat_reply", {"handle": "c9", "text": "x"}, "a"),
            _call("chat_reply", {"handle": "k2", "text": "x"}, "b"),
            _say("ok"),
        ],
    )
    chat.say("t1", "hello")
    board.say("card-9", "a card", kind="claimed")
    await _settle(run)

    results = _tool_results(run.provider.calls[2][2])
    assert any("'c9' is not a handle" in text for text in results)
    assert any("'k2' is not a handle you were given for chat" in text for text in results)
    # The refusal names the handles that would work.
    assert all("The chat handles open now: c1 (chat t1)." in text for text in results)
    assert chat.outbox == []


async def test_an_adapter_s_own_tool_takes_no_handle(tmp_path: Path) -> None:
    board = BoardWithTools("kanban", "comment")
    run = _run(
        tmp_path,
        [board],
        [
            _call("kanban_comment", {"text": "a new card"}, "a"),
            _call("kanban_comment", {"text": "full"}, "b"),
            _say("ok"),
        ],
    )
    board.say("card-1", "a card", kind="claimed")
    await _settle(run)

    # It takes the place of the scope tool of its name, and needs no card.
    tools = {tool.name: tool for tool in run.instance.tools}
    assert set(tools) == {"kanban_comment"}
    assert "handle" not in tools["kanban_comment"].parameters["properties"]
    assert board.outbox == [("board", "a new card")]
    results = _tool_results(run.provider.calls[2][2])
    assert any("the board is full" in text and "is_error=True" in text for text in results)


async def test_a_refusal_says_when_no_handle_is_open(tmp_path: Path) -> None:
    chat, board = _chat(), BoardWithTools("kanban", "comment")
    run = _run(
        tmp_path,
        [chat, board],
        [_call("chat_reply", {"handle": "backlog", "text": "x"}, "a"), _say("ok")],
    )
    board.say("card-1", "a card", kind="claimed")
    await _settle(run)

    [refusal] = _tool_results(run.provider.calls[1][2])
    assert "'backlog' is not a handle you were given for chat." in refusal
    assert "No chat handle is open now." in refusal


async def test_a_scope_seen_beyond_the_members_is_refused(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("ok")])
    # Pat is no member; t9 has someone the principals file does not know.
    chat.say("t3", "pat's thread", user="U2")
    chat.members = {**(chat.members or {}), "t9": frozenset({"U1", "U7"})}
    chat.say("t9", "a stranger's thread")
    await _settle(run)

    assert run.provider.calls == []
    assert len(run.instance.failures) == 2
    assert run.host.store.backlog(ScopeRef("chat", "t3")) == []
    assert not run.host.store.load(ScopeRef("chat", "t3")).unfinished

    # Owner and sam are both members.
    chat.say("t2", "ours")
    await _settle(run)
    assert len(run.provider.calls) == 1


async def test_repeats_merge_and_recorded_events_ride_along(tmp_path: Path) -> None:
    board = _board()
    run = _run(tmp_path, [board], [_say("ok")])
    board.say("card-9", "a note", kind="note")
    board.say("card-9", "edit one", kind="edited")
    board.say("card-9", "edit two", kind="edited")
    await _settle(run)

    [first] = _envelopes(run.provider.calls[0][2])
    assert "a note" in first and "edit two" in first and "edit one" not in first
    assert run.host.store.backlog(ScopeRef("kanban", "card-9")) == []


async def test_the_cap_holds_and_a_busy_adapter_starves_no_other(tmp_path: Path) -> None:
    chat, board = _chat(), _board()
    chat.members = {f"t{n}": frozenset({"U1"}) for n in range(5)}
    run = _run(tmp_path, [chat, board], [_say("ok")], queue_cap=2)
    for n in range(5):
        chat.say(f"t{n}", f"message {n}")
    board.say("card-9", "a card", kind="claimed")
    await _settle(run)

    [first] = _envelopes(run.provider.calls[0][2])
    assert "message 3" in first and "message 4" in first and "message 2" not in first
    assert "a card" in first
    assert "3 earlier event(s) from chat were dropped" in first
    # A dropped event leaves its backlog, and its scope is not left unfinished.
    assert run.host.store.backlog(ScopeRef("chat", "t0")) == []
    assert not run.host.store.load(ScopeRef("chat", "t0")).unfinished


async def test_a_resume_keeps_the_handles(tmp_path: Path) -> None:
    chat, board = _chat(), _board()
    run = _run(tmp_path, [chat, board], [_say("ok"), [assistant_error("down")]])
    board.say("card-9", "a card", kind="claimed")
    await _settle(run)
    chat.say("t1", "hello")
    await _settle(run)
    # The model failed after the event was saved: the instance is unfinished.
    assert run.instance.failures
    assert (tmp_path / "sessions" / "desk" / "unfinished").exists()
    await run.host.aclose()

    again = _run(
        tmp_path,
        [chat, board],
        [_call("chat_reply", {"handle": "c2", "text": "back"}, "a"), _say("ok")],
    )
    await again.host.resume_unfinished()
    await again.host.wait_idle()

    assert again.instance.failures == []
    # The transcript has the event; the resume says the last prompt stopped.
    *before, resumed = _envelopes(again.provider.calls[0][2])
    assert 'handle="c2"' in before[-1] and "hello" in before[-1]
    assert "stopped before it finished" in resumed
    assert not (tmp_path / "sessions" / "desk" / "unfinished").exists()
    assert chat.outbox == [("t1", "back")]
    assert not again.host.store.load(ScopeRef("chat", "t1")).unfinished


class _Summarizing(FakeProvider):
    """Answers each compaction request with a summary, whatever their number."""

    def stream_response(self, **kwargs):  # type: ignore[no-untyped-def,override]
        messages = kwargs["messages"]
        if messages and str(getattr(messages[-1], "text", "")).startswith("[Context compaction"):
            self._streams.insert(0, _say("Summary: two threads came in."))
        return super().stream_response(**kwargs)


async def test_after_compaction_the_open_handles_are_listed(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(
        tmp_path,
        [chat],
        [
            # Long enough that what a compaction keeps leaves the first
            # envelope to summarize.
            # Varied: a reply that repeats itself is cut as a loop.
            _say(" ".join(f"word{n}" for n in range(3000))),
            _call("chat_reply", {"handle": "c2", "text": "x"}, "a"),
            _call("chat_reply", {"handle": "c1", "text": "still here"}, "b"),
            _say("done"),
        ],
        auto_compact_threshold=1,
    )
    run.provider.__class__ = _Summarizing
    chat.say("t1", "first")
    chat.say("t2", "second")
    await _settle(run)
    # t2 goes away: opening it again is refused.
    chat.refuse.add("t2")
    chat.say("t1", "third")
    await _settle(run)

    assert run.instance.failures == []
    calls = [c for c in run.provider.calls if any("third" in e for e in _envelopes(c[2]))]
    prompt = _envelopes(calls[0][2])[-1]
    assert prompt.startswith("The handles you may use:\nc1: chat t1 (chat)\nc2: chat t2 (chat)")
    assert "third" in prompt
    results = _tool_results(run.provider.calls[-1][2])
    assert any("c2 is closed" in text for text in results)
    assert chat.outbox == [("t1", "still here")]
    assert "c2" not in run.instance.handle_list()


async def test_an_event_during_a_prompt_is_steered_into_it(tmp_path: Path) -> None:
    chat = _chat()
    gate = asyncio.Event()
    replying = asyncio.Event()
    run = _run(
        tmp_path,
        [chat],
        [_call("chat_reply", {"handle": "c1", "text": "looking"}, "a"), _say("seen both")],
    )
    original = chat._tools

    def gated(ref: ScopeRef) -> ScopeTools:
        tools = original(ref)
        inner = tools.call_tool

        async def call(name: str, arguments: Mapping[str, object], ctx: ScopeCallContext):  # type: ignore[no-untyped-def]
            replying.set()
            await gate.wait()
            return await inner(name, arguments, ctx)

        tools.call_tool = call  # type: ignore[method-assign]
        return tools

    chat._tools = gated  # type: ignore[method-assign]
    chat.say("t1", "the build is red")
    await run.host.poll_once()
    await replying.wait()
    chat.say("t2", "and the docs")
    await run.host.poll_once()
    gate.set()
    await run.host.wait_idle()

    assert len(run.provider.calls) == 2
    steered = _envelopes(run.provider.calls[1][2])
    assert len(steered) == 2 and "and the docs" in steered[1] and 'handle="c2"' in steered[1]
    assert run.host.store.backlog(ScopeRef("chat", "t2")) == []


async def test_a_job_report_is_delivered_and_kept_until_saved(tmp_path: Path) -> None:
    run = _run(tmp_path, [_chat()], [_say("Noted.")])
    await run.instance.report("j1", "[job j1] coder finished: <done>")
    await run.host.wait_idle()

    (envelope,) = _envelopes(run.provider.calls[0][2])
    assert 'kind="job_report" job="j1"' in envelope and "&lt;done&gt;" in envelope
    reports = tmp_path / "sessions" / "desk" / "reports.json"
    assert reports.read_text(encoding="utf-8").strip() == "[]"
    assert run.instance.failures == []


async def test_a_scope_that_failed_to_open_is_checked_again(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("ok")])
    original = chat.open_scope
    failing = [True]

    async def flaky(ref: ScopeRef, grant: Grant) -> ScopeHost:
        if failing.pop() if failing else False:
            raise RuntimeError("network down")
        return await original(ref, grant)

    chat.open_scope = flaky  # type: ignore[method-assign]
    # Pat's thread: not within the members, which the failed open never checked.
    chat.say("t3", "secret", user="U2")
    await _settle(run)
    assert run.provider.calls == []
    assert [type(f.error) for f in run.instance.failures] == [RuntimeError]
    chat.say("t3", "secret again", user="U2")
    await _settle(run)
    assert run.provider.calls == []
    assert type(run.instance.failures[-1].error).__name__ == "ScopeNotAdmitted"


async def test_a_scope_that_lists_no_one_is_refused(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("ok")])
    chat.say("t9", "who sees this?")
    await _settle(run)
    assert run.provider.calls == []
    assert type(run.instance.failures[-1].error).__name__ == "ScopeNotAdmitted"


class _GatedFirst(FakeProvider):
    """The first request waits for `gate`, then fails."""

    gate: asyncio.Event
    started: asyncio.Event

    def stream_response(self, **kwargs):  # type: ignore[no-untyped-def,override]
        first = not self.calls
        stream = super().stream_response(**kwargs)
        if not first:
            return stream

        async def iterator():  # type: ignore[no-untyped-def]
            self.started.set()
            await self.gate.wait()
            async for event in stream:
                yield event

        return iterator()


async def test_an_unread_event_keeps_its_scope_open_and_pending(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [[assistant_error("down")], _say("both now")])
    run.provider.__class__ = _GatedFirst
    run.provider.gate, run.provider.started = asyncio.Event(), asyncio.Event()  # type: ignore[attr-defined]
    chat.say("t1", "first")
    await run.host.poll_once()
    await run.provider.started.wait()  # type: ignore[attr-defined]
    # Steered in, but the prompt fails before it is read.
    chat.say("t2", "second")
    await run.host.poll_once()
    run.provider.gate.set()  # type: ignore[attr-defined]
    await run.host.wait_idle()

    assert len(run.instance.failures) == 1
    # t1's event was saved; t2's waits, its host still open: a card would
    # not have gone back to the backlog.
    assert run.host.store.backlog(ScopeRef("chat", "t1")) == []
    assert [e.text for e in run.host.store.backlog(ScopeRef("chat", "t2"))] == ["second"]
    assert chat.closed == 1

    chat.say("t1", "third")
    await _settle(run)
    (envelope,) = _envelopes(run.provider.calls[-1][2])[-1:]
    assert "second" in envelope and "third" in envelope
    # t2's host closes once its event is saved. (t1, already admitted, opened
    # none.)
    assert chat.closed == 2


async def test_what_the_owner_says_is_delivered_and_heard(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("Hello."), _say("Both seen."), _say("x")])
    heard: list[object] = []
    stop = run.instance.listen(heard.append)
    run.instance.say("   ")
    run.instance.say("hi there")
    await run.instance.wait_idle()
    # Alone, the owner's words are sent as they were typed.
    assert run.provider.calls[0][2][-1].text == "hi there"

    chat.say("t1", "the build is red")
    run.instance.say("look at the build")
    await _settle(run)
    (_, second) = _envelopes(run.provider.calls[1][2])
    assert "the build is red" in second
    assert second.endswith(f"{FROM_OWNER}\nlook at the build")
    ends = [e for e in heard if isinstance(e, MessageEndEvent)]
    assert any(
        isinstance(e.message, AssistantMessage) and e.message.text == "Both seen." for e in ends
    )

    stop()
    count = len(heard)
    run.instance.say("again")
    await run.instance.wait_idle()
    assert len(heard) == count


@dataclass
class TalkingChat(FakeSource):
    """A chat answered by what a run says last (`RunReplies`)."""

    told: list[tuple[str, str, str, bool]] = field(default_factory=list)

    async def run_started(self, ref: ScopeRef) -> None:
        self.told.append(("started", ref.key, "", False))

    async def run_ended(self, ref: ScopeRef, text: str, *, failed: bool) -> None:
        self.told.append(("ended", ref.key, text, failed))


def _talking() -> TalkingChat:
    return TalkingChat("chat", "reply", members={"t1": frozenset({"U1"}), "t2": frozenset({"U1"})})


async def test_a_replying_scope_gets_the_run_s_last_text(tmp_path: Path) -> None:
    chat = _talking()
    run = _run(
        tmp_path,
        [chat],
        [_call("chat_reply", {"handle": "c1", "text": "one sec"}, "a"), _say("Hack the planet.")],
    )
    chat.say("t1", "who are you?")
    await _settle(run)

    assert run.instance.failures == []
    assert chat.told == [
        ("started", "t1", "", False),
        ("ended", "t1", "Hack the planet.", False),
    ]
    # The tool still works, for the adapter to count as a reply.
    assert chat.outbox == [("t1", "one sec")]


async def test_each_replying_scope_runs_alone(tmp_path: Path) -> None:
    chat, board = _talking(), _board()
    run = _run(tmp_path, [chat, board], [_say("to t1"), _say("to t2"), _say("board and owner")])
    chat.say("t1", "first")
    chat.say("t2", "second")
    board.say("card-9", "a card", kind="claimed")
    run.instance.say("keep it short")
    await _settle(run)

    first, second, third = (_envelopes(call[2])[-1] for call in run.provider.calls)
    assert "first" in first and "second" not in first and "a card" not in first
    assert "second" in second and "keep it short" not in second
    assert "a card" in third and "keep it short" in third
    assert [t for t in chat.told if t[0] == "ended"] == [
        ("ended", "t1", "to t1", False),
        ("ended", "t2", "to t2", False),
    ]


async def test_a_failed_reply_run_is_told_as_failed(tmp_path: Path) -> None:
    chat = _talking()
    run = _run(tmp_path, [chat], [[assistant_error("down")]])
    chat.say("t1", "hello?")
    await _settle(run)

    assert chat.told == [("started", "t1", "", False), ("ended", "t1", "", True)]


async def test_recorded_context_is_capped(tmp_path: Path) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("ok")], queue_cap=3)
    for n in range(6):
        chat.say("t1", f"chatter {n}", kind="note")
    await run.host.poll_once()
    kept = [event.text for event in run.host.store.backlog(ScopeRef("chat", "t1"))]
    assert kept == ["chatter 3", "chatter 4", "chatter 5"]

    chat.say("t1", "a question")
    await _settle(run)
    [first] = _envelopes(run.provider.calls[0][2])
    assert "chatter 3" in first and "a question" in first and "chatter 2" not in first


@pytest.mark.parametrize(("settle", "prompts"), [(0.0, 2), (0.3, 1)])
async def test_a_settling_adapter_s_burst_goes_in_one_delivery(
    tmp_path: Path, settle: float, prompts: int
) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [_say("ok"), _say("ok")], settle=settle)
    chat.say("t1", "one")
    await run.host.poll_once()
    await asyncio.sleep(0.1)
    chat.say("t1", "two")
    await run.host.poll_once()
    await run.host.wait_idle()

    assert run.instance.failures == []
    assert len(run.provider.calls) == prompts
    if prompts == 1:
        [envelope] = _envelopes(run.provider.calls[0][2])
        assert "one" in envelope and "two" in envelope


def _reminders(messages: Sequence[object]) -> list[str]:
    return [
        m.text for m in messages if isinstance(m, CustomMessage) and m.custom_type == REMINDER_TYPE
    ]


async def test_a_run_that_ends_in_words_no_one_hears_is_told_once(tmp_path: Path) -> None:
    chat, board = _chat(), _board()
    run = _run(
        tmp_path,
        [chat, board],
        [
            _say("hey ada!"),
            _call("chat_reply", {"handle": "c1", "text": "hey ada!"}, "a"),
            _say("done"),
        ],
        speaks={"chat": "reply"},
    )
    chat.say("t1", "hi")
    await _settle(run)

    assert run.instance.failures == []
    assert chat.outbox == [("t1", "hey ada!")]
    assert len(run.provider.calls) == 3
    [reminder] = _reminders(run.provider.calls[1][2])
    assert '`chat_reply` (handle "c1")' in reminder and "were not posted" in reminder


async def test_a_place_left_unanswered_is_reminded_of_after_a_post_elsewhere(
    tmp_path: Path,
) -> None:
    """A post in one place does not answer another, given in the same run."""
    chat = _chat()
    run = _run(
        tmp_path,
        [chat],
        [
            _call("chat_reply", {"handle": "c1", "text": "hey ada!"}, "a"),
            _say("The core message is patience."),
            _call("chat_reply", {"handle": "c2", "text": "The core message is patience."}, "b"),
            _say("done"),
        ],
        speaks={"chat": "reply"},
    )
    chat.say("t1", "hi")
    chat.say("t2", "what's the core message?")
    await _settle(run)

    assert run.instance.failures == []
    assert chat.outbox == [("t1", "hey ada!"), ("t2", "The core message is patience.")]
    assert len(run.provider.calls) == 4
    [reminder] = _reminders(run.provider.calls[2][2])
    assert '`chat_reply` (handle "c2")' in reminder and '"c1"' not in reminder


@pytest.mark.parametrize(
    ("streams", "prompts"),
    [
        # It ended its turn as told, in any dress.
        ([_say('"Done."')], 1),
        ([_say("Nothing here needs me. **done**")], 1),
        # It posted.
        ([_call("chat_reply", {"handle": "c1", "text": "hi"}, "a"), _say("posted it")], 2),
        # Its post was refused: it is reminded.
        (
            [
                _call("chat_reply", {"handle": "general", "text": "hi"}, "a"),
                _say("posted it"),
                _say("done"),
            ],
            3,
        ),
        # Told once, it still did not post: it is not told again.
        ([_say("hey"), _say("hey again")], 2),
    ],
    ids=["done", "done-after-words", "posted", "refused", "once"],
)
async def test_a_run_is_reminded_at_most_once_and_only_with_cause(
    tmp_path: Path, streams: list[list[AssistantMessageEvent]], prompts: int
) -> None:
    chat = _chat()
    run = _run(tmp_path, [chat], [*streams, _say("extra")], speaks={"chat": "reply"})
    chat.say("t1", "hi")
    await _settle(run)

    assert run.instance.failures == []
    assert len(run.provider.calls) == prompts


async def test_an_answer_to_the_owner_is_not_reminded(tmp_path: Path) -> None:
    # The owner reads the text a turn ends with.
    chat = _chat()
    run = _run(
        tmp_path, [chat], [_say("The build is red."), _say("extra")], speaks={"chat": "reply"}
    )
    chat.say("t1", "the build is red")
    run.instance.say("what's new?")
    await _settle(run)

    assert run.instance.failures == []
    assert len(run.provider.calls) == 1


async def test_events_steered_into_a_run_are_reminded_of(tmp_path: Path) -> None:
    board, chat = _board(), _chat()
    gate = asyncio.Event()
    commenting = asyncio.Event()
    run = _run(
        tmp_path,
        [board, chat],
        [
            _call("kanban_comment", {"handle": "k1", "text": "started"}, "a"),
            _say("hey, on it"),
            _say("done"),
        ],
        speaks={"chat": "reply"},
    )
    original = board._tools

    def gated(ref: ScopeRef) -> ScopeTools:
        tools = original(ref)
        inner = tools.call_tool

        async def call(name: str, arguments: Mapping[str, object], ctx: ScopeCallContext):  # type: ignore[no-untyped-def]
            commenting.set()
            await gate.wait()
            return await inner(name, arguments, ctx)

        tools.call_tool = call  # type: ignore[method-assign]
        return tools

    board._tools = gated  # type: ignore[method-assign]
    board.say("card-9", "fix login", kind="claimed")
    await run.host.poll_once()
    await commenting.wait()
    chat.say("t1", "who has login?")
    await run.host.poll_once()
    gate.set()
    await run.host.wait_idle()

    assert run.instance.failures == []
    assert len(run.provider.calls) == 3
    [reminder] = _reminders(run.provider.calls[2][2])
    assert '`chat_reply` (handle "c2")' in reminder and "kanban" not in reminder


@dataclass
class ConversingChat(FakeSource):
    """A chat that shows what was said before an event (`Converses`)."""

    def earlier(self, event: InboundEvent) -> Sequence[Line]:
        if event.scope.key != "t1":
            return []
        return [Line("sam", "anyone around?"), Line("", "always")]


async def test_a_conversing_adapter_s_events_come_as_the_next_part_of_a_conversation(
    tmp_path: Path,
) -> None:
    members = {"t1": frozenset({"U1"}), "t2": frozenset({"U1"})}
    chat = ConversingChat("chat", "reply", members=members)
    run = _run(tmp_path, [chat], [_say("done")])
    chat.say("t1", "what's new", kind="mention")
    chat.say("t2", "elsewhere")
    chat.say("t1", "lol <b>")
    await _settle(run)

    [envelope] = _envelopes(run.provider.calls[0][2])
    first, second = envelope.split("\n\n")
    assert first == "\n".join(
        [
            '<conversation adapter="chat" handle="c1" scope="chat t1">',
            "before:",
            "sam: anyone around?",
            "you: always",
            "new:",
            "u1 [mention]: what's new",
            "u1 [message]: lol &lt;b&gt;",
            "</conversation>",
        ]
    )
    assert "before:" not in second and "u1 [message]: elsewhere" in second
    # The details list the events in the order shown, each with its handle.
    [message] = [
        m
        for m in run.provider.calls[0][2]
        if isinstance(m, CustomMessage) and m.custom_type == ENVELOPE_TYPE
    ]
    details = message.details
    assert isinstance(details, dict)
    assert details["handles"] == ["c1", "c1", "c2"]
    assert [event["text"] for event in details["events"]] == ["what's new", "lol <b>", "elsewhere"]
