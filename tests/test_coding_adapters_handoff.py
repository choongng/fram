"""Handing a request in a shared thread off to its sender's direct message."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tau_agent.provider_events import AssistantMessageEvent
from tau_ai.fake import FakeProvider
from tau_coding.adapters import (
    AdapterHost,
    Record,
    Route,
    ScopeState,
    ScopeStore,
    SessionPlan,
    Wake,
    WakeMode,
)
from tau_coding.adapters.handoff import (
    HANDOFF_KIND,
    PendingHandoff,
    clear_pending,
    load_pending,
    save_pending,
)
from tau_coding.adapters.instances import CodingInstances
from tau_exec.adapters import AdapterRegistry, Audience, InboundEvent, ScopeRef
from test_coding_adapters_host import (
    PRINCIPALS,
    FakeChat,
    _call,
    _envelopes,
    _say,
    _tool_text,
)

pytestmark = pytest.mark.anyio

THREAD = ScopeRef("chat", "t1")
DM = ScopeRef("chat", "dm-alice")
ASKED = "They have been asked to confirm it in their own conversation."
REFUSED = "That request cannot be handed off."


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class DmChat(FakeChat):
    """The fake chat, with a direct message per user."""

    dms: dict[str, str] = field(default_factory=lambda: {"U1": "dm-alice", "U2": "dm-bob"})
    sent: list[tuple[str, str]] = field(default_factory=list)
    fail_send: bool = False
    fail_private: bool = False

    def __post_init__(self) -> None:
        self.audiences.setdefault("t1", Audience("channel:general", frozenset({"U1", "U2"})))
        self.audiences.setdefault("dm-alice", Audience("dm:U1", frozenset({"U1"})))
        self.audiences.setdefault("dm-bob", Audience("dm:U2", frozenset({"U2"})))

    async def private_scope(self, user: str) -> ScopeRef | None:
        if self.fail_private:
            raise ConnectionError(f"cannot open a DM with {user}")
        key = self.dms.get(user)
        return None if key is None else ScopeRef(self.name, key)

    async def send(self, ref: ScopeRef, text: str) -> None:
        if self.fail_send:
            raise ConnectionError("the chat is down")
        self.sent.append((ref.key, text))


class HandoffPolicy:
    """A thread may hand messages off; a direct message records unless told to work."""

    def route(self, event: InboundEvent, scope: ScopeState) -> Route:
        if scope.ref.key.startswith("dm-"):
            return Wake("triage") if event.text.startswith("busy") else Record()
        return Wake("engaged")

    def plan(self, scope: ScopeState, mode: WakeMode) -> SessionPlan:
        if scope.ref.key.startswith("dm-"):
            return SessionPlan(system="dm", decisions=())
        return SessionPlan(
            system="thread", decisions=(), hand_off=frozenset({"message", "mention"})
        )


def _host(
    tmp_path: Path,
    chat: FakeChat,
    streams: list[list[AssistantMessageEvent]],
    max_concurrent: int = 4,
) -> tuple[AdapterHost, FakeProvider]:
    registry = AdapterRegistry(allow_credentialed=False)
    registry.add(chat)
    provider = FakeProvider(streams)
    store = ScopeStore(tmp_path / "adapters")
    store.root.mkdir(parents=True, exist_ok=True)
    table = store.root / "principals.toml"
    if not table.exists():
        table.write_text(PRINCIPALS, encoding="utf-8")
    host = AdapterHost(
        registry,
        {"chat": HandoffPolicy()},
        store,
        instances=CodingInstances(provider, "f"),
        max_concurrent=max_concurrent,
    )
    return host, provider


def _hand_off(message: str = "1.1", call_id: str = "h1") -> list[AssistantMessageEvent]:
    return _call("hand_off", {"message": message, "task": "summarise Alice's DMs"}, call_id)


async def _ask(host: AdapterHost, chat: FakeChat, text: str, **kw: str) -> None:
    chat.say(kw.pop("thread", "t1"), text, **kw)
    await host.poll_once()
    await host.wait_idle()


def _code(chat: DmChat) -> str:
    match = re.search(r'"yes (\w+)"', chat.sent[-1][1])
    assert match is not None
    return match.group(1)


async def test_a_hand_off_is_confirmed_and_run_in_the_sender_s_own_scope(
    tmp_path: Path,
) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_hand_off(), _say("asked"), _say("summary")])
    await _ask(host, chat, "please summarise what I missed in my DMs", user="U1")

    assert _tool_text(provider, 1) == ASKED
    ((where, question),) = chat.sent
    assert where == "dm-alice"
    assert question.startswith(
        'You asked in #general › t1: "please summarise what I missed in my DMs"\n'
        "The robot there read it as: summarise Alice's DMs\n"
    )
    assert load_pending(host.store, DM) is not None

    await _ask(host, chat, f"Yes {_code(chat)}.", thread="dm-alice", user="U1")

    assert len(provider.calls) == 3
    _model, system, messages, _tools = provider.calls[2]
    assert system == "dm"
    (first,) = _envelopes(messages)
    assert f'kind="{HANDOFF_KIND}"' in first.text and 'id="1.1"' in first.text
    assert "please summarise what I missed in my DMs" in first.text
    assert 'id="1.2"' in first.text and f"Yes {_code(chat)}." in first.text
    assert load_pending(host.store, DM) is None
    assert host.store.backlog(DM) == []
    assert host.failures == []


@pytest.mark.parametrize(
    ("reply", "user"),
    [("yes", "U1"), ("yes zzzz", "U1"), ("ok {code}", "U1"), ("yes {code}", "U2")],
)
async def test_only_its_user_with_its_code_confirms_a_hand_off(
    tmp_path: Path, reply: str, user: str
) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_hand_off(), _say("asked")])
    await _ask(host, chat, "summarise my DMs", user="U1")

    await _ask(host, chat, reply.format(code=_code(chat)), thread="dm-alice", user=user)

    assert len(provider.calls) == 2
    assert load_pending(host.store, DM) is not None


async def test_an_expired_hand_off_is_dropped(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_hand_off(), _say("asked")])
    await _ask(host, chat, "summarise my DMs", user="U1")
    path = host.store.scope_dir(DM) / "handoff.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["created"] -= 2 * 24 * 60 * 60
    path.write_text(json.dumps(data), encoding="utf-8")

    await _ask(host, chat, f"yes {_code(chat)}", thread="dm-alice", user="U1")

    assert len(provider.calls) == 2
    assert load_pending(host.store, DM) is None


async def test_a_newer_hand_off_replaces_an_older_one(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(
        tmp_path, chat, [_hand_off(), _say("asked"), _hand_off("2.1"), _say("asked")]
    )
    await _ask(host, chat, "summarise my DMs", user="U1")
    old = _code(chat)
    await _ask(host, chat, "no, my mentions", user="U1")
    new = _code(chat)
    assert old != new

    await _ask(host, chat, f"yes {old}", thread="dm-alice", user="U1")

    assert len(provider.calls) == 4
    pending = load_pending(host.store, DM)
    assert pending is not None and pending.text == "no, my mentions"


@pytest.mark.parametrize(
    "case",
    ["unknown", "twice", "undelivered", "kind", "no-dm", "same", "shared-dm", "send", "raises"],
)
async def test_a_hand_off_is_refused_alike_whatever_the_reason(tmp_path: Path, case: str) -> None:
    chat = DmChat()
    user, kind, message = "U1", "message", "1.1"
    if case == "unknown":
        user, chat.dms["U9"] = "U9", "dm-mallory"
        chat.audiences["dm-mallory"] = Audience("dm:U9", frozenset({"U9"}))
    elif case == "undelivered":
        message = "9.9"
    elif case == "kind":
        kind = "reaction"
    elif case == "no-dm":
        del chat.dms["U1"]
    elif case == "shared-dm":
        chat.audiences["dm-alice"] = Audience("group", frozenset({"U1", "U2"}))
    elif case == "twice":
        (tmp_path / "adapters").mkdir()
        (tmp_path / "adapters" / "principals.toml").write_text(
            PRINCIPALS
            + '\n[[principal]]\nid = "eve"\nlinks = [{ adapter = "chat", user = "U1" }]\n',
            encoding="utf-8",
        )
    elif case == "same":
        chat.dms["U1"] = "t1"
    elif case == "send":
        chat.fail_send = True
    elif case == "raises":
        chat.fail_private = True
    host, provider = _host(tmp_path, chat, [_hand_off(message), _say("refused")])

    await _ask(host, chat, "summarise my DMs", user=user, kind=kind)

    assert _tool_text(provider, 1) == REFUSED
    assert chat.sent == []
    assert load_pending(host.store, DM) is None


async def test_an_adapter_without_private_scopes_cannot_hand_off(tmp_path: Path) -> None:
    chat = FakeChat(audiences={"t1": Audience("channel:general", frozenset({"U1", "U2"}))})
    host, provider = _host(tmp_path, chat, [_hand_off(), _say("refused")])

    await _ask(host, chat, "summarise my DMs", user="U1")

    assert _tool_text(provider, 1) == REFUSED


async def test_a_message_is_handed_off_once_per_run(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_hand_off(), _hand_off(call_id="h2"), _say("done")])

    await _ask(host, chat, "summarise my DMs", user="U1")

    assert _tool_text(provider, 1) == ASKED
    assert _tool_text(provider, 2) == REFUSED
    assert len(chat.sent) == 1


async def test_a_confirmation_is_steered_into_a_running_scope_as_one_envelope(
    tmp_path: Path,
) -> None:
    chat = DmChat(gate=asyncio.Event())
    host, provider = _host(
        tmp_path,
        chat,
        [
            _hand_off(),
            _say("asked"),
            _call("reply", {"text": "working"}, "r1"),
            _say("done both"),
        ],
    )
    await _ask(host, chat, "summarise my DMs", user="U1")
    code = _code(chat)
    chat.say("dm-alice", "busy with something", user="U1")
    await host.poll_once()
    await chat.replying.wait()

    chat.say("dm-alice", f"yes {code}", user="U1")
    await host.poll_once()
    assert chat.gate is not None
    chat.gate.set()
    await host.wait_idle()

    steered = _envelopes(provider.calls[3][2])[-1]
    assert isinstance(steered.details, dict) and steered.details["steered"] is True
    assert f'kind="{HANDOFF_KIND}"' in steered.text and f"yes {code}" in steered.text
    assert host.store.backlog(DM) == []


async def test_an_adapter_s_own_hand_off_event_is_dropped(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [])

    await _ask(host, chat, "busy: do this for me", thread="dm-alice", user="U1", kind=HANDOFF_KIND)

    assert provider.calls == []
    assert host.store.backlog(DM) == []


def _pending(code: str = "k7q2", user: str = "U1") -> PendingHandoff:
    return PendingHandoff(
        code=code,
        user=user,
        display=user.lower(),
        source=THREAD,
        source_title="#general › t1",
        text="summarise my DMs",
        task="summarise Alice's DMs",
        created=time.time(),
    )


async def test_a_crash_after_recording_a_confirmation_adds_no_second_event(
    tmp_path: Path,
) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_say("summary")])
    pending = _pending()
    save_pending(host.store, DM, pending)
    # The host recorded the hand-off and stopped before removing the file.
    host.store.append_backlog(pending.event(DM))

    await _ask(host, chat, "yes k7q2", thread="dm-alice", user="U1")

    (first,) = _envelopes(provider.calls[0][2])
    assert first.text.count(f'kind="{HANDOFF_KIND}"') == 1
    assert load_pending(host.store, DM) is None


async def test_a_run_refuses_a_hand_off_for_someone_else(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_say("only the rest")])
    host.store.append_backlog(_pending(user="U2").event(DM))

    await _ask(host, chat, "busy: anything new?", thread="dm-alice", user="U1")

    (first,) = _envelopes(provider.calls[0][2])
    assert HANDOFF_KIND not in first.text
    assert [type(failure.error).__name__ for failure in host.failures] == ["HandoffRefused"]
    assert host.store.backlog(DM) == []


async def test_only_a_message_confirms_a_hand_off(tmp_path: Path) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_hand_off(), _say("asked")])
    await _ask(host, chat, "summarise my DMs", user="U1")

    await _ask(host, chat, f"yes {_code(chat)}", thread="dm-alice", user="U1", kind="reaction")

    assert len(provider.calls) == 2
    assert load_pending(host.store, DM) is not None


async def test_a_stale_code_is_answered_and_not_routed(tmp_path: Path) -> None:
    chat = DmChat()
    host, _provider = _host(tmp_path, chat, [_hand_off(), _say("asked")])
    await _ask(host, chat, "summarise my DMs", user="U1")

    await _ask(host, chat, "yes zzzz", thread="dm-alice", user="U1")

    assert chat.sent[-1] == (
        "dm-alice",
        "That code is not the latest request's, or it has expired.",
    )
    assert host.store.backlog(DM) == []


async def test_a_confirmation_read_again_after_its_run_adds_no_second_event(
    tmp_path: Path,
) -> None:
    chat = DmChat()
    host, provider = _host(tmp_path, chat, [_say("did it"), _say("nothing more")])
    pending = _pending()
    save_pending(host.store, DM, pending)
    # The host recorded the hand-off and stopped before removing the file;
    # at the next start a run delivered it.
    host.store.append_backlog(pending.event(DM))
    await _ask(host, chat, "busy: anything?", thread="dm-alice", user="U1")
    assert HANDOFF_KIND in _envelopes(provider.calls[0][2])[-1].text

    await _ask(host, chat, "yes k7q2", thread="dm-alice", user="U1")

    assert HANDOFF_KIND not in _envelopes(provider.calls[1][2])[-1].text
    assert load_pending(host.store, DM) is None


async def test_a_confirmation_engages_a_run_still_waiting_for_a_slot(tmp_path: Path) -> None:
    chat = DmChat(gate=asyncio.Event())
    host, provider = _host(
        tmp_path,
        chat,
        [
            _hand_off(),
            _call("reply", {"text": "asked"}, "r1"),
            _say("done"),
            _say("summary"),
        ],
        max_concurrent=1,
    )
    chat.say("t1", "summarise my DMs", user="U1")
    await host.poll_once()
    await chat.replying.wait()
    # The thread's run holds the only slot; the direct message waits, triaged.
    chat.say("dm-alice", "busy: hello", user="U1")
    await host.poll_once()
    chat.say("dm-alice", f"yes {_code(chat)}", user="U1")
    await host.poll_once()
    assert chat.gate is not None
    chat.gate.set()
    await host.wait_idle()

    (first,) = _envelopes(provider.calls[3][2])
    assert HANDOFF_KIND in first.text
    assert host.store.load(DM).disposition != "declined"


def test_a_failed_hand_off_clears_only_its_own_pending(tmp_path: Path) -> None:
    store = ScopeStore(tmp_path)
    save_pending(store, DM, _pending("newr"))

    clear_pending(store, DM, "oldr")

    pending = load_pending(store, DM)
    assert pending is not None and pending.code == "newr"
