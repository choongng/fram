"""`SessionClient` over the wire: the server, the remote client, and what travels."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tau_coding.session_wire as session_wire
from conftest import isolate_home
from model_default_helpers import model_default_session
from pi_event_helpers import assistant_done, assistant_start
from tau_agent.messages import UserMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import provider_admin
from tau_coding.catalog_loader import save_user_catalog_entries, user_catalog_path
from tau_coding.command_args import CommandArgs
from tau_coding.credentials import FileCredentialStore, OAuthCredential, credentials_path
from tau_coding.extensions.builtins.llama_cpp.state import LLAMA_CPP_CREDENTIAL_PREFIX
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.paths import TauPaths
from tau_coding.provider_admin import ProviderEdit, ProviderInfo, ServedModel
from tau_coding.provider_catalog import ProviderCatalogEntry
from tau_coding.provider_config import ProviderConfigError, load_provider_settings
from tau_coding.provider_login import (
    CustomProviderLogin,
    LogoutResult,
    custom_provider_problem,
    save_custom_provider,
)
from tau_coding.resources import TauResourcePaths
from tau_coding.session import CodingSession, CodingSessionConfig
from tau_coding.session_client import (
    ModelInfo,
    SessionClient,
    SessionEvent,
    SessionStateChanged,
    TranscriptReplaced,
)
from tau_coding.session_state import SessionState
from tau_coding.session_types import ModelChoice, PromptCompletion, PromptCompletionMatch
from tau_coding.session_wire import (
    LoginsNotSupportedError,
    RemoteSessionClient,
    RemoteSessionError,
    connect_session,
    serve_session_wire,
    snapshot_from_json,
    snapshot_to_json,
)
from tau_coding.shared_session import SharedSession
from tau_wire import Acceptor, RemoteError, Served, WireError, interface
from test_session_client import _Collector, _RecordingFrontend, _Session
from wire_support import LINKS, eventually, make_links, no_stray_tasks


@asynccontextmanager
async def served(
    client: SessionClient | SharedSession,
    kind: str = "memory",
    *,
    runs: set[asyncio.Task[None]] | None = None,
) -> AsyncIterator[RemoteSessionClient]:
    """A remote client of `client`, over a link of the given kind."""
    near, far = await make_links(kind)
    acceptor = serve_session_wire(client, runs=runs)
    accepting = asyncio.create_task(acceptor.accept(far))
    remote = await connect_session(near)
    await accepting
    try:
        yield remote
    finally:
        await remote.aclose()
        await acceptor.aclose()
        await no_stray_tasks()


async def _coding_session(tmp_path: Path, provider: FakeProvider) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )


def test_the_remote_client_is_a_session_client() -> None:
    assert isinstance(RemoteSessionClient(None), SessionClient)  # type: ignore[arg-type]


def test_every_call_of_the_interface_is_one_the_server_answers() -> None:
    for name in session_wire.SESSION.methods:
        assert callable(getattr(session_wire.SessionServer, name)), name
    for name in session_wire.FRONTEND.methods:
        assert callable(getattr(session_wire._FrontendServer, name)), name


@pytest.mark.anyio
async def test_a_snapshot_travels_with_its_tools_and_commands_as_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_home(monkeypatch, tmp_path)
    session = await _coding_session(tmp_path, FakeProvider([]))
    client = LocalSessionClient(session)
    sent = (await client.attach(_Collector())).snapshot

    received = snapshot_from_json(snapshot_to_json(sent))

    assert sent.tools and sent.command_registry is not None
    assert received.command_registry is not None
    assert [tool.name for tool in received.tools] == [tool.name for tool in sent.tools]
    assert [tool.parameters for tool in received.tools] == [
        dict(tool.parameters) for tool in sent.tools
    ]
    assert [
        (c.name, c.aliases, c.usage, c.args) for c in received.command_registry.list_commands()
    ] == [(c.name, c.aliases, c.usage, c.args) for c in sent.command_registry.list_commands()]
    autocompact = received.command_registry.get("autocompact")
    assert autocompact is not None and "timed" in (autocompact.args or CommandArgs()).subcommands
    assert received.cwd == sent.cwd
    assert isinstance(received.cwd, Path)
    assert received.capabilities == sent.capabilities
    assert isinstance(received.capabilities, frozenset)
    assert received.session_stats == sent.session_stats
    assert received.session_file == sent.session_file
    # What is not a tool or the registry arrives equal to what was sent.
    for name in ("model", "thinking_level", "available_model_choices", "skills", "context_files"):
        assert getattr(received, name) == getattr(sent, name), name
    with pytest.raises(RuntimeError, match="session's process"):
        await received.tools[0].execute_fn("id", {})
    await client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", LINKS)
async def test_a_coding_session_runs_through_a_remote_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider = FakeProvider([[assistant_start(), assistant_done({"content": "hi there"})]])
    session = await _coding_session(tmp_path, provider)
    local = LocalSessionClient(session)
    async with served(local, kind) as remote:
        changes: _Collector[SessionEvent] = _Collector()
        attachment = await remote.attach(changes)
        state = SessionState(attachment)
        events: _Collector[Any] = _Collector()

        await remote.prompt("hello", events)
        await eventually(lambda: any(isinstance(c, TranscriptReplaced) for c in changes.items))
        for change in changes.items:
            state.apply(change)

        assert attachment.messages == ()
        assert attachment.snapshot.session_id == session.session_id
        assert events.ended == [None]
        assert [event.type for event in events.items][-1] == "agent_settled"
        assert state.is_running is False
        assert state.session_stats.turn_count == 1
        assert [message.role for message in state.messages] == ["user", "assistant"]
        assert remote.workspace is None
        assert remote.frontend_host is None
        entries = await remote.session_entries()
        assert entries == await local.session_entries()

        await remote.detach(changes)
        assert changes.ended == [None]
    # Leaving does not close the session: it belongs to whoever serves it.
    assert [each.sink for each in local._attached] == []
    assert len((await local.attach(_Collector())).messages) == 2
    await local.aclose()


@pytest.mark.anyio
async def test_a_long_transcript_travels_in_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_wire, "CHUNK_BYTES", 64)
    session = _Session(tmp_path)
    session.messages = tuple(UserMessage(content=f"message {n} " + "x" * 50) for n in range(20))
    async with served(LocalSessionClient(session)) as remote:
        attachment = await remote.attach(_Collector())

        assert attachment.messages == session.messages
        assert attachment.snapshot.cwd == tmp_path


@pytest.mark.anyio
async def test_state_that_changes_reaches_an_attached_frontend(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    local = LocalSessionClient(session)
    async with served(local) as remote:
        changes: _Collector[SessionEvent] = _Collector()
        state = SessionState(await remote.attach(changes))

        await remote.select_model(ModelChoice("acme", "large"), commit=True)
        await eventually(lambda: bool(changes.items))
        for change in changes.items:
            state.apply(change)

        assert session.model == "large"
        assert state.model == "large"
        assert all(isinstance(change, SessionStateChanged) for change in changes.items)


@pytest.mark.anyio
async def test_a_command_is_handled_by_the_session_and_its_result_comes_back(
    tmp_path: Path,
) -> None:
    async with served(LocalSessionClient(_Session(tmp_path))) as remote:
        result = await remote.handle_command("/thing")

        assert result.handled is True
        assert result.message == "ran /thing"
        assert result.pending_message is None
        assert await remote.resume("session-9") == "Resumed session-9"


class _Completing(_Session):
    async def complete_prompt_prefix(
        self, prefix: str, text: str, cursor: int
    ) -> PromptCompletion | None:
        if prefix != "%":
            return None
        return PromptCompletion(0, cursor, (PromptCompletionMatch(text + "x", "name"),))


@pytest.mark.anyio
async def test_a_prompt_completion_crosses_the_wire(tmp_path: Path) -> None:
    async with served(LocalSessionClient(_Completing(tmp_path))) as remote:
        answer = await remote.complete_prompt_prefix("%", "ab", 2)
        nothing = await remote.complete_prompt_prefix("&", "ab", 2)

    assert answer == PromptCompletion(0, 2, (PromptCompletionMatch("abx", "name"),))
    assert nothing is None


@dataclass
class _Failing(_Session):
    error: BaseException | None = None

    async def resume(self, session_id: str) -> str:
        assert self.error is not None
        raise self.error


class _Odd(Exception):
    pass


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("raised", "arrives"),
    [
        (FileNotFoundError("no such session"), FileNotFoundError),
        (ValueError("not a session id"), ValueError),
        (RuntimeError("a run is in progress"), RuntimeError),
        (KeyError("session-9"), KeyError),
        (_Odd("something of the session's own"), RemoteSessionError),
    ],
)
async def test_an_error_arrives_with_its_type_where_it_has_one_and_always_its_text(
    tmp_path: Path, raised: BaseException, arrives: type[BaseException]
) -> None:
    session = _Failing(tmp_path, error=raised)
    async with served(LocalSessionClient(session)) as remote:
        with pytest.raises(arrives) as caught:
            await remote.resume("session-9")

        assert type(caught.value) is arrives
        assert str(raised) in str(caught.value)


class _LabelledFrontend(_RecordingFrontend):
    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        self.calls.append(("confirm", title, confirm_label, destructive))
        return True


@pytest.mark.anyio
@pytest.mark.parametrize("kind", LINKS)
async def test_a_confirms_label_and_destructive_cross_the_wire(tmp_path: Path, kind: str) -> None:
    from tau_coding.extensions.runtime import ExtensionRuntime

    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    async with served(LocalSessionClient(session), kind) as remote:
        frontend = _LabelledFrontend()
        await remote.attach_frontend(frontend)
        ui = runtime.ui
        assert await ui.confirm("Delete?", "", confirm_label="Delete", destructive=True)
        assert await ui.confirm("Sure?", "")
        assert frontend.calls == [
            ("confirm", "Delete?", "Delete", True),
            ("confirm", "Sure?", None, False),
        ]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", LINKS)
async def test_a_remote_frontend_is_asked_what_the_sessions_extensions_ask(
    tmp_path: Path, kind: str
) -> None:
    from tau_coding.extensions.runtime import ExtensionRuntime

    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    async with served(LocalSessionClient(session), kind) as remote:
        frontend = _RecordingFrontend()
        await remote.attach_frontend(frontend)
        ui = runtime.ui

        assert ui.has_ui is True
        ui.notify("careful", "warning")
        ui.set_status("lint", "3 problems")
        assert await ui.select("Pick", ["a", "b"], timeout=1.5) == "b"
        assert await ui.confirm("Sure?", "really") is True
        assert await ui.input("Name", "hint") == "typed"
        assert await ui.editor("Message", "draft", timeout=2) == "draft!"
        ui.set_status("lint", None)
        ui.set_widget("todo", ["one"], placement="below_prompt")
        ui.set_title("review")
        ui.set_editor_text("/commit ")
        await eventually(lambda: len(frontend.calls) == 10)
        # What was told arrives in the order it was said, questions among it.
        assert frontend.calls == [
            ("notify", "careful", "warning"),
            ("set_status", "lint", "3 problems"),
            ("select", "Pick", ("a", "b"), 1.5),
            ("confirm", "Sure?", "really", None),
            ("input", "Name", "hint", None),
            ("editor", "Message", "draft", 2),
            ("set_status", "lint", None),
            ("set_widget", "todo", ["one"], "below_prompt"),
            ("set_title", "review"),
            ("set_editor_text", "/commit "),
        ]

        await remote.attach_frontend(None)
        assert runtime.ui.has_ui is False


@pytest.mark.anyio
async def test_a_frontend_that_leaves_is_detached_and_its_questions_get_no_answer(
    tmp_path: Path,
) -> None:
    from tau_coding.extensions.runtime import ExtensionRuntime

    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    local = LocalSessionClient(session)
    async with served(local) as remote:
        await remote.attach(_Collector())
        await remote.attach_frontend(_RecordingFrontend())
        assert runtime.ui.has_ui is True

        await remote.aclose()
        await eventually(lambda: runtime.ui.has_ui is False)
        await eventually(lambda: [each.sink for each in local._attached] == [])

        assert await runtime.ui.confirm("Sure?", "really") is False


@dataclass
class _Held(_Session):
    """A session whose run waits until it is let go."""

    started: asyncio.Event | None = None
    go: asyncio.Event | None = None
    cancelled: bool = False

    async def prompt(self, content: str, **options: Any) -> AsyncIterator[Any]:
        assert self.started is not None and self.go is not None
        self.is_running = True
        self.started.set()
        try:
            await self.go.wait()
            yield assistant_done({"content": "done"})
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.is_running = False
            self.closed.append(content)


@pytest.mark.anyio
@pytest.mark.parametrize("kept", [True, False])
async def test_a_run_outlives_the_connection_that_started_it_only_where_runs_are_kept(
    tmp_path: Path, kept: bool
) -> None:
    session = _Held(tmp_path, started=asyncio.Event(), go=asyncio.Event())
    runs: set[asyncio.Task[None]] = set()
    async with served(LocalSessionClient(session), runs=runs if kept else None) as remote:
        events: _Collector[Any] = _Collector()
        prompting = asyncio.create_task(remote.prompt("hello", events))
        await session.started.wait()  # type: ignore[union-attr]
        assert len(runs) == (1 if kept else 0)

        await remote.aclose()
        with pytest.raises((WireError, asyncio.CancelledError)):
            await prompting
        assert len(events.ended) == 1 and events.ended[0] is not None

        if kept:
            await asyncio.sleep(0.05)
            assert session.closed == []
            session.go.set()  # type: ignore[union-attr]
        await eventually(lambda: session.closed == ["hello"])
        await eventually(lambda: not runs)
        assert session.cancelled is (not kept)


@pytest.mark.anyio
async def test_cancelling_a_prompt_call_ends_a_run_that_is_not_kept(tmp_path: Path) -> None:
    session = _Held(tmp_path, started=asyncio.Event(), go=asyncio.Event())
    async with served(LocalSessionClient(session)) as remote:
        events: _Collector[Any] = _Collector()
        prompting = asyncio.create_task(remote.prompt("hello", events))
        await session.started.wait()  # type: ignore[union-attr]

        prompting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompting

        await eventually(lambda: session.closed == ["hello"])
        assert session.cancelled is True
        assert await remote.resume("session-1") == "Resumed session-1"


@pytest.mark.anyio
async def test_a_kept_run_goes_on_when_its_caller_stops_waiting(tmp_path: Path) -> None:
    """A frontend that leaves mid-turn cancels its call with the connection open."""
    session = _Held(tmp_path, started=asyncio.Event(), go=asyncio.Event())
    runs: set[asyncio.Task[None]] = set()
    async with served(LocalSessionClient(session), runs=runs) as remote:
        prompting = asyncio.create_task(remote.prompt("hello", _Collector()))
        await session.started.wait()  # type: ignore[union-attr]

        prompting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompting
        await asyncio.sleep(0.05)
        assert session.cancelled is False and len(runs) == 1

        session.go.set()  # type: ignore[union-attr]
        await eventually(lambda: session.closed == ["hello"])
        await eventually(lambda: not runs)
        assert session.cancelled is False


class _Stuck:
    """A sink that never finishes taking what it is given."""

    def __init__(self) -> None:
        self.ended: list[str | None] = []

    async def put(self, item: object) -> None:
        await asyncio.Event().wait()

    async def end(self, error: str | None = None) -> None:
        self.ended.append(error)


@pytest.mark.anyio
async def test_a_frontend_that_does_not_read_its_state_is_dropped_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_wire, "MAX_PENDING_STATES", 4)
    relay = session_wire._StateRelay(_Stuck())  # type: ignore[arg-type]
    session = _Session(tmp_path)
    local = LocalSessionClient(session)
    relay.start(await local.attach(relay))
    snapshot = (await local.attach(_Collector())).snapshot
    messages = (UserMessage(content="hi"),)

    # A newer state replaces one still waiting, so states alone never gather.
    for _ in range(50):
        await relay.put(SessionStateChanged(snapshot))
    with pytest.raises(RuntimeError, match="not reading"):
        for _ in range(4):
            await relay.put(SessionStateChanged(snapshot))
            await relay.put(TranscriptReplaced(messages))
    with pytest.raises(RuntimeError, match="not reading"):
        await relay.put(SessionStateChanged(snapshot))
    assert relay._pump is not None
    relay._pump.cancel()


@pytest.mark.anyio
async def test_each_connection_to_a_shared_session_holds_a_view_of_its_own(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    local = LocalSessionClient(session)
    shared = SharedSession(local)
    other: _Collector[SessionEvent] = _Collector()
    await shared.view().attach(other)
    async with served(shared) as remote:
        assert (await remote.attach(_Collector())).snapshot.model == "small"
        assert len(local._attached) == 2

        await remote.aclose()
        await eventually(lambda: [each.sink for each in local._attached] == [other])

    assert other.ended == []
    await shared.aclose()


@pytest.mark.anyio
async def test_a_server_of_another_build_refuses_the_connection(tmp_path: Path) -> None:
    near, far = await make_links("memory")
    acceptor = serve_session_wire(LocalSessionClient(_Session(tmp_path)), version="another")
    accepting = asyncio.create_task(acceptor.accept(far))

    with pytest.raises(RemoteError) as refused:
        await connect_session(near)

    assert refused.value.code == "version_mismatch"
    await asyncio.wait({accepting})
    await acceptor.aclose()
    await no_stray_tasks()


@pytest.mark.anyio
async def test_a_token_is_asked_for_where_the_server_has_one(tmp_path: Path) -> None:
    def right(auth: bytes | None) -> bool:
        return auth == b"sesame"

    for offered, admitted in ((b"sesame", True), (b"guess", False), (None, False)):
        near, far = await make_links("memory")
        acceptor = serve_session_wire(LocalSessionClient(_Session(tmp_path)), auth=right)
        accepting = asyncio.create_task(acceptor.accept(far))
        if admitted:
            remote = await connect_session(near, auth=offered)
            assert (await remote.attach(_Collector())).snapshot.model == "small"
            await remote.aclose()
            await accepting
        else:
            with pytest.raises(RemoteError):
                await connect_session(near, auth=offered)
            await asyncio.wait({accepting})
        await acceptor.aclose()
    await no_stray_tasks()


async def _session_with_home(tmp_path: Path, home: Path) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(paths=TauPaths(home=home)),
        )
    )


@pytest.mark.anyio
async def test_a_login_is_kept_in_the_served_sessions_home_not_the_attaching_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attaching_home = tmp_path / "attaching-home"
    monkeypatch.setenv("TAU_HOME", str(attaching_home))
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    served_store = FileCredentialStore(credentials_path(served_paths))
    oauth = OAuthCredential(
        access="access-token", refresh="refresh-token", expires=123, account_id="acct"
    )
    async with served(LocalSessionClient(session)) as remote:
        await remote.save_api_key_login("openrouter", "sk-router")
        await remote.save_oauth_login("openai-codex", oauth)
        await remote.save_custom_provider(
            CustomProviderLogin(
                provider_name="nebius",
                display_name="Nebius",
                base_url="https://api.example.test/v1/",
                api_key_env="NEBIUS_API_KEY",
                models=("m1",),
                default_model="m1",
                api_key="sk-nebius",
            )
        )
        assert set(await remote.stored_credential_names()) == {
            "nebius",
            "openai-codex",
            "openrouter",
        }
        assert served_store.get("openrouter") == "sk-router"
        assert served_store.get_oauth("openai-codex") == oauth
        settings = load_provider_settings(served_paths)
        assert settings.get_provider("openrouter").credential_name == "openrouter"
        assert settings.get_provider("nebius").base_url == "https://api.example.test/v1"
        assert 'name = "nebius"' in user_catalog_path(served_paths).read_text("utf-8")

        assert await remote.forget_login("openrouter") == LogoutResult(removed=True)
        assert await remote.forget_login("openrouter") == LogoutResult(removed=False)
        assert served_store.get("openrouter") is None
        with pytest.raises(ValueError, match="Unknown provider"):
            await remote.save_api_key_login("no-such-provider", "key")
    assert not attaching_home.exists()
    await session.aclose()


@pytest.mark.anyio
async def test_providers_are_managed_in_the_served_sessions_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attaching_home = tmp_path / "attaching-home"
    monkeypatch.setenv("TAU_HOME", str(attaching_home))
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)

    async def fetch(base_url: str, **_: object) -> dict[str, int | None]:
        return {"m1": None, "m2": 4096}

    monkeypatch.setattr(provider_admin, "fetch_served_models", fetch)
    async with served(LocalSessionClient(session)) as remote:
        await remote.save_custom_provider(
            CustomProviderLogin(
                provider_name="box",
                display_name="Box",
                base_url="http://box:8080/v1",
                api_key_env="BOX_KEY",
                models=("m1",),
                default_model="m1",
                api_key="sk-box",
            )
        )
        box = next(info for info in await remote.list_providers() if info.name == "box")
        assert box == ProviderInfo(
            name="box",
            display_name="Box",
            kind="openai-compatible",
            base_url="http://box:8080/v1",
            api_key_env="BOX_KEY",
            models=("m1",),
            default_model="m1",
            custom=True,
            has_key=True,
            takes_key=True,
            probeable=True,
        )
        probe = await remote.probe_provider_models("box")
        assert probe.new == ("m2",) and probe.served[1] == ServedModel("m2", 4096)
        await remote.add_provider_models("box", probe.served)
        await remote.save_provider_edit(
            ProviderEdit(
                name="box",
                display_name="Box",
                base_url="http://box:9090/v1",
                api_key_env="BOX_KEY",
                default_model="m2",
            )
        )
        settings = load_provider_settings(served_paths)
        provider = settings.get_provider("box")
        assert provider.models == ("m1", "m2") and provider.default_model == "m2"
        assert provider.base_url == "http://box:9090/v1"
    assert not attaching_home.exists()
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"api_key": "  "}, "API key is required"),
        ({"default_model": "m2"}, "Default model must be included"),
        ({"provider_name": "openai"}, "openai is a built-in provider"),
        ({"provider_name": "OpenAI"}, "OpenAI is a built-in provider"),
        ({"provider_name": " openai "}, "openai is a built-in provider"),
        ({"provider_name": ""}, "Provider name is required"),
        ({"provider_name": " \t"}, "Provider name is required"),
        ({"models": ()}, "At least one model id is required"),
        ({"models": ("m1", "  ")}, "At least one model id is required"),
        ({"models": ("m1", " m1")}, "Each model id may be listed only once"),
    ],
)
async def test_the_server_refuses_a_custom_provider_the_dialog_would_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], refusal: str
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    login = CustomProviderLogin(
        provider_name="nebius",
        display_name="Nebius",
        base_url="https://api.example.test/v1",
        api_key_env="NEBIUS_API_KEY",
        models=("m1",),
        default_model="m1",
        api_key="sk-nebius",
    )
    bad = dataclasses.replace(login, **change)
    assert custom_provider_problem(login) is None
    problem = custom_provider_problem(bad)
    assert problem is not None and refusal in problem.message
    async with served(LocalSessionClient(session)) as remote:
        with pytest.raises(ValueError, match=refusal):
            await remote.save_custom_provider(bad)
    assert not user_catalog_path(served_paths).exists()
    assert not credentials_path(served_paths).exists()
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("over_the_wire", [False, True])
async def test_a_custom_providers_key_is_forgotten_and_its_definition_kept(
    tmp_path: Path, over_the_wire: bool
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    store = FileCredentialStore(credentials_path(served_paths))

    async def forget(client: SessionClient) -> None:
        await client.save_custom_provider(
            CustomProviderLogin(
                provider_name="nebius",
                display_name="Nebius",
                base_url="https://api.example.test/v1",
                api_key_env="NEBIUS_API_KEY",
                models=("m1",),
                default_model="m1",
                api_key="sk-nebius",
            )
        )
        assert store.get("nebius") == "sk-nebius"
        assert await client.forget_login("nebius") == LogoutResult(removed=True)
        assert await client.forget_login("nebius") == LogoutResult(removed=False)
        assert await client.forget_login("no-such-provider") == LogoutResult(removed=False)

    local = LocalSessionClient(session)
    if over_the_wire:
        async with served(local) as remote:
            await forget(remote)
    else:
        await forget(local)
    assert store.get("nebius") is None
    assert load_provider_settings(served_paths).get_provider("nebius").default_model == "m1"
    assert 'name = "nebius"' in user_catalog_path(served_paths).read_text("utf-8")
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("over_the_wire", [False, True])
async def test_a_logout_forgets_a_key_by_the_name_the_picker_shows_it_under(
    tmp_path: Path, over_the_wire: bool
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    # A provider whose key is kept under another name, and a key whose
    # provider is gone: the picker lists both by the name they are stored under.
    save_user_catalog_entries(
        (
            ProviderCatalogEntry(
                name="acme",
                display_name="Acme",
                kind="openai-compatible",
                base_url="https://api.example.test/v1",
                api_key_env="ACME_API_KEY",
                credential_name="acme-key",
                models=("m1",),
                default_model="m1",
                docs_url="https://api.example.test/v1",
            ),
        ),
        served_paths,
    )
    store = FileCredentialStore(credentials_path(served_paths))
    store.set("acme-key", "sk-acme")
    store.set("orphan", "sk-orphan")

    async def forget(client: SessionClient) -> None:
        assert await client.forget_login("acme-key") == LogoutResult(removed=True)
        assert await client.forget_login("orphan") == LogoutResult(removed=True)
        store.set("acme-key", "sk-acme")
        assert await client.forget_login("acme") == LogoutResult(removed=True)

    local = LocalSessionClient(session)
    if over_the_wire:
        async with served(local) as remote:
            await forget(remote)
    else:
        await forget(local)
    assert store.names() == ()
    await session.aclose()


def _catalog_entry(name: str, credential_name: str | None) -> ProviderCatalogEntry:
    return ProviderCatalogEntry(
        name=name,
        display_name=name,
        kind="openai-compatible",
        base_url="https://api.example.test/v1",
        api_key_env=f"{name.upper()}_API_KEY",
        credential_name=credential_name,
        models=("m1",),
        default_model="m1",
        docs_url="https://api.example.test/v1",
    )


@pytest.mark.anyio
async def test_a_logout_forgets_the_key_stored_under_a_name_before_a_provider_of_that_name(
    tmp_path: Path,
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    # Acme keeps its key under "team", the name of a provider whose key is
    # kept under "team-key": the picker shows both keys by their own names.
    save_user_catalog_entries(
        (_catalog_entry("acme", "team"), _catalog_entry("team", "team-key")), served_paths
    )
    store = FileCredentialStore(credentials_path(served_paths))
    store.set("team", "sk-acme")
    store.set("team-key", "sk-team")
    async with served(LocalSessionClient(session)) as remote:
        assert set(await remote.stored_credential_names()) == {"team", "team-key"}
        assert await remote.forget_login("team") == LogoutResult(removed=True)
        assert store.names() == ("team-key",)
        # With nothing stored under it, the name is the provider's.
        assert await remote.forget_login("team") == LogoutResult(removed=True)
        assert store.names() == ()
    await session.aclose()


@pytest.mark.anyio
async def test_a_logout_forgets_a_key_the_catalog_cannot_name_by_the_name_given(
    tmp_path: Path,
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    store = FileCredentialStore(credentials_path(served_paths))
    async with served(LocalSessionClient(session)) as remote:
        # A provider that keeps no credential, with a key under its name.
        save_user_catalog_entries((_catalog_entry("envonly", None),), served_paths)
        store.set("envonly", "sk-env")
        assert await remote.forget_login("envonly") == LogoutResult(removed=True)
        assert await remote.forget_login("envonly") == LogoutResult(removed=False)
        # A catalog that does not load.
        user_catalog_path(served_paths).write_text("not = [toml", encoding="utf-8")
        store.set("orphan", "sk-orphan")
        assert await remote.forget_login("orphan") == LogoutResult(removed=True)
        assert await remote.forget_login("orphan") == LogoutResult(removed=False)
    assert store.names() == ()
    await session.aclose()


@pytest.mark.anyio
async def test_a_logout_neither_offers_nor_forgets_a_llama_cpp_servers_key(
    tmp_path: Path,
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    store = FileCredentialStore(credentials_path(TauPaths(home=served_home)))
    store.set(f"{LLAMA_CPP_CREDENTIAL_PREFIX}AbC-123", "local-key")
    store.set("openai", "sk-openai")
    async with served(LocalSessionClient(session)) as remote:
        assert tuple(await remote.stored_credential_names()) == ("openai",)
        with pytest.raises(ValueError, match="/local keeps it"):
            await remote.forget_login(f"{LLAMA_CPP_CREDENTIAL_PREFIX}AbC-123")
    assert store.get(f"{LLAMA_CPP_CREDENTIAL_PREFIX}AbC-123") == "local-key"
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("over_the_wire", [False, True])
async def test_a_session_that_saves_no_provider_settings_refuses_a_login_and_writes_nothing(
    tmp_path: Path, over_the_wire: bool
) -> None:
    home = tmp_path / "home"
    paths = TauPaths(home=home)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(paths=paths),
            persist_provider_settings=False,
        )
    )
    oauth = OAuthCredential(access="access", refresh="refresh", expires=123)
    custom = CustomProviderLogin(
        provider_name="nebius",
        display_name="Nebius",
        base_url="https://api.example.test/v1",
        api_key_env="NEBIUS_API_KEY",
        models=("m1",),
        default_model="m1",
        api_key="sk-nebius",
    )

    async def refused(client: SessionClient) -> None:
        for login in (
            client.save_api_key_login("openrouter", "sk-router"),
            client.save_oauth_login("openai-codex", oauth),
            client.save_custom_provider(custom),
        ):
            with pytest.raises(ValueError, match="does not save provider settings"):
                await login

    local = LocalSessionClient(session)
    if over_the_wire:
        async with served(local) as remote:
            # What a frontend asks before it starts a login's dialog.
            attached = await remote.attach(_Collector())
            assert attached.snapshot.saves_provider_settings is False
            await refused(remote)
    else:
        assert local.snapshot().saves_provider_settings is False
        await refused(local)
    assert not credentials_path(paths).exists()
    assert not (home / "providers.json").exists()
    assert not user_catalog_path(paths).exists()
    await session.aclose()


@dataclass
class _ReloadFails(_Session):
    """A session whose provider settings no longer load."""

    def reload_provider_settings(self) -> None:
        raise ProviderConfigError("providers.json names no such provider")


@pytest.mark.anyio
async def test_a_logout_whose_reload_fails_says_the_login_is_gone_and_what_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("TAU_HOME", str(home))
    store = FileCredentialStore(credentials_path(TauPaths(home=home)))
    store.set("openai", "sk-openai")
    client = LocalSessionClient(_ReloadFails(tmp_path))
    changes: _Collector[SessionEvent] = _Collector()
    await client.attach(changes)
    published: list[bool] = []
    real_publish = client.publish

    async def publish(*, transcript: bool = False) -> None:
        published.append(transcript)
        await real_publish(transcript=transcript)

    monkeypatch.setattr(client, "publish", publish)
    async with served(client) as remote:
        outcome = await remote.forget_login("openai")

    assert outcome == LogoutResult(
        removed=True, reload_error="providers.json names no such provider"
    )
    assert store.get("openai") is None
    assert published == [False]


async def _session_using_nebius(tmp_path: Path, home: Path) -> CodingSession:
    """A session that saves provider settings, its provider a custom one."""
    paths = TauPaths(home=home)
    save_custom_provider(
        CustomProviderLogin(
            provider_name="nebius",
            display_name="Nebius",
            base_url="https://api.example.test/v1",
            api_key_env="NEBIUS_API_KEY",
            models=("m1",),
            default_model="m1",
            api_key="sk-nebius",
        ),
        paths=paths,
    )
    settings = load_provider_settings(paths)
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="m1",
            provider_name="nebius",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("nebius"),
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(paths=paths),
        )
    )


@pytest.mark.anyio
async def test_a_login_over_the_wire_reloads_the_sessions_provider_settings(
    tmp_path: Path,
) -> None:
    session = await _session_using_nebius(tmp_path, tmp_path / "home")
    assert session.provider_settings is not None
    assert "acme" not in {provider.name for provider in session.provider_settings.providers}
    async with served(LocalSessionClient(session)) as remote:
        await remote.save_custom_provider(
            CustomProviderLogin(
                provider_name="acme",
                display_name="Acme",
                base_url="https://api.example.test/v1",
                api_key_env="ACME_API_KEY",
                models=("a1",),
                default_model="a1",
                api_key="sk-acme",
            )
        )
    assert session.provider_settings.get_provider("acme").default_model == "a1"
    assert session.provider_name == "nebius"
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("key_in_environment", [False, True])
async def test_a_logout_of_the_provider_in_use_says_whether_it_could_be_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_in_environment: bool
) -> None:
    if key_in_environment:
        monkeypatch.setenv("NEBIUS_API_KEY", "sk-from-env")
    else:
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    home = tmp_path / "home"
    session = await _session_using_nebius(tmp_path, home)
    async with served(LocalSessionClient(session)) as remote:
        outcome = await remote.forget_login("nebius")
    assert outcome.removed is True
    if key_in_environment:
        assert outcome.reload_error is None
    else:
        # Nothing is left to build the provider with, so the session keeps
        # the one it has, and the logout says why.
        assert outcome.reload_error is not None
        assert "NEBIUS_API_KEY" in outcome.reload_error
    assert session.provider_name == "nebius"
    assert FileCredentialStore(credentials_path(TauPaths(home=home))).names() == ()
    await session.aclose()


@pytest.mark.anyio
async def test_a_custom_provider_is_saved_as_it_was_checked_its_values_stripped(
    tmp_path: Path,
) -> None:
    served_home = tmp_path / "served-home"
    session = await _session_with_home(tmp_path, served_home)
    served_paths = TauPaths(home=served_home)
    padded = CustomProviderLogin(
        provider_name=" nebius ",
        display_name=" ",
        base_url=" https://api.example.test/v1/ ",
        api_key_env=" NEBIUS_API_KEY ",
        models=(" m1 ", "m2"),
        default_model="m1 ",
        api_key=" sk-nebius\n",
    )
    async with served(LocalSessionClient(session)) as remote:
        await remote.save_custom_provider(padded)
    store = FileCredentialStore(credentials_path(served_paths))
    assert store.names() == ("nebius",)
    assert store.get("nebius") == "sk-nebius"
    provider = load_provider_settings(served_paths).get_provider("nebius")
    assert provider.base_url == "https://api.example.test/v1"
    assert provider.api_key_env == "NEBIUS_API_KEY"
    assert provider.models == ("m1", "m2")
    assert provider.default_model == "m1"
    catalog = user_catalog_path(served_paths).read_text("utf-8")
    assert 'name = "nebius"' in catalog and 'display_name = "nebius"' in catalog
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("over_the_wire", [False, True])
async def test_a_session_that_saves_no_provider_settings_refuses_provider_edits(
    tmp_path: Path, over_the_wire: bool
) -> None:
    home = tmp_path / "home"
    paths = TauPaths(home=home)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(paths=paths),
            persist_provider_settings=False,
        )
    )
    local = LocalSessionClient(session)
    openai = next(info for info in await local.list_providers() if info.name == "openai")
    edit = ProviderEdit(
        name="openai",
        display_name=openai.display_name,
        base_url=openai.base_url,
        api_key_env=openai.api_key_env,
        default_model=openai.models[-1],
        api_key="sk-openai",
    )

    async def refused(client: SessionClient) -> None:
        for write in (
            client.save_provider_edit(edit),
            client.add_provider_models("openai", [ServedModel("m2")]),
        ):
            with pytest.raises(ValueError, match="does not save provider settings"):
                await write

    if over_the_wire:
        async with served(local) as remote:
            await refused(remote)
    else:
        await refused(local)
    assert not credentials_path(paths).exists()
    assert not (home / "providers.json").exists()
    assert not user_catalog_path(paths).exists()
    await session.aclose()


@pytest.mark.anyio
async def test_providers_are_not_edited_during_a_run(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    session.is_running = True
    local = LocalSessionClient(session)
    edit = ProviderEdit(
        name="box", display_name="Box", base_url="http://box/v1", api_key_env="K", default_model="m"
    )
    with pytest.raises(ValueError, match="only between runs"):
        await local.save_provider_edit(edit)
    with pytest.raises(ValueError, match="only between runs"):
        await local.add_provider_models("box", [ServedModel("m")])


@pytest.mark.anyio
async def test_a_server_without_the_provider_calls_says_so(tmp_path: Path) -> None:
    provider_calls = {
        "list_providers",
        "save_provider_edit",
        "probe_provider_models",
        "add_provider_models",
    }

    class OlderSessionCalls(session_wire.SessionCalls, Protocol):
        """The session's calls as a build before the provider calls had them."""

    older = interface(
        OlderSessionCalls,
        methods=tuple(name for name in session_wire._SESSION_METHODS if name not in provider_calls),
        name=session_wire.SESSION.name,
    )

    def root(connection: Any) -> Served[Any]:
        server = session_wire.SessionServer(
            LocalSessionClient(_Session(tmp_path)), connection=connection
        )
        return Served(server, older)

    near, far = await make_links("memory")
    acceptor = Acceptor(roots={older.name: root}, version=session_wire.session_wire_version())
    accepting = asyncio.create_task(acceptor.accept(far))
    remote = await connect_session(near)
    await accepting
    edit = ProviderEdit(
        name="box", display_name="Box", base_url="http://box/v1", api_key_env="K", default_model="m"
    )
    try:
        for call in (
            remote.list_providers(),
            remote.save_provider_edit(edit),
            remote.probe_provider_models("box"),
            remote.add_provider_models("box", [ServedModel("m")]),
        ):
            with pytest.raises(NotImplementedError, match="cannot manage providers"):
                await call
    finally:
        await remote.aclose()
        await acceptor.aclose()
        await no_stray_tasks()


@pytest.mark.anyio
async def test_a_server_without_the_login_calls_says_so_and_nothing_is_written_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attaching_home = tmp_path / "attaching-home"
    monkeypatch.setenv("TAU_HOME", str(attaching_home))
    logins = {
        "stored_credential_names",
        "save_api_key_login",
        "save_oauth_login",
        "save_custom_provider",
        "forget_login",
    }

    class OlderSessionCalls(session_wire.SessionCalls, Protocol):
        """The session's calls as a build before the login calls had them."""

    older = interface(
        OlderSessionCalls,
        methods=tuple(name for name in session_wire._SESSION_METHODS if name not in logins),
        name=session_wire.SESSION.name,
    )

    def root(connection: Any) -> Served[Any]:
        server = session_wire.SessionServer(
            LocalSessionClient(_Session(tmp_path)), connection=connection
        )
        return Served(server, older)

    near, far = await make_links("memory")
    acceptor = Acceptor(roots={older.name: root}, version=session_wire.session_wire_version())
    accepting = asyncio.create_task(acceptor.accept(far))
    remote = await connect_session(near)
    await accepting
    try:
        with pytest.raises(LoginsNotSupportedError, match="not supported by this server"):
            await remote.save_api_key_login("openrouter", "sk-router")
        with pytest.raises(LoginsNotSupportedError):
            await remote.forget_login("openrouter")
        with pytest.raises(LoginsNotSupportedError):
            await remote.stored_credential_names()
    finally:
        await remote.aclose()
        await acceptor.aclose()
        await no_stray_tasks()
    assert not attaching_home.exists()


def test_a_value_is_refused_once_its_chunks_pass_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_wire, "MAX_VALUE_BYTES", 10)
    assembler = session_wire._Assembler()

    assert assembler.take(session_wire.Chunk("event", b"12345678", False)) is None
    with pytest.raises(ValueError, match="more than 10 bytes"):
        assembler.take(session_wire.Chunk("event", b"123", True))
    # What was kept is let go, and the next value starts afresh.
    assert assembler.take(session_wire.Chunk("event", b"12", True)) == ("event", b"12")


@pytest.mark.anyio
async def test_a_question_whose_frontends_link_is_lost_goes_to_the_frontend_before(
    tmp_path: Path,
) -> None:
    from tau_coding.extensions.runtime import ExtensionRuntime
    from test_shared_session import _Asked

    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    acceptor = serve_session_wire(shared)
    remotes: list[RemoteSessionClient] = []
    links = []
    for _ in range(2):
        near, far = await make_links("socketpair")
        accepting = asyncio.create_task(acceptor.accept(far))
        remotes.append(await connect_session(near))
        await accepting
        links.append(near)
    first, second = _Asked(), _Asked()
    try:
        await remotes[0].attach_frontend(first)
        await remotes[1].attach_frontend(second)
        asking = asyncio.create_task(runtime.ui.confirm("Sure?", "really"))
        await asyncio.wait_for(second.asked.wait(), 5)

        # The link goes with the question unanswered: not an answer.
        await links[1].close()
        await asyncio.wait_for(first.asked.wait(), 5)
        assert not asking.done()
        first.answer.set_result(True)
        assert await asyncio.wait_for(asking, 5) is True
    finally:
        for remote in remotes:
            await remote.aclose()
        await acceptor.aclose()
        await shared.aclose()
        await no_stray_tasks()


@pytest.mark.anyio
async def test_a_models_thinking_default_is_described_and_saved_over_the_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, tau_paths = await model_default_session(tmp_path, monkeypatch)
    reasoner = ModelChoice("openai", "reasoner")
    async with served(LocalSessionClient(session)) as remote:
        await remote.set_thinking_default(reasoner, "high")
        (info,) = await remote.describe_models([reasoner])
        assert (info.thinking_levels, info.thinking_default) == (
            ("default", "low", "high"),
            "high",
        )
        assert (info.can_star, info.can_set_thinking_default) == (True, True)
        assert load_provider_settings(tau_paths).get_provider("openai").thinking_defaults == {
            "reasoner": "high"
        }

        # A `ProviderConfigError` there arrives as the `ValueError` it is.
        with pytest.raises(ValueError, match="not available"):
            await remote.set_thinking_default(reasoner, "medium")

        await remote.set_thinking_default(reasoner, None)
        (info,) = await remote.describe_models([reasoner])
        assert info.thinking_default is None
        assert session.model == "plain"
    await session.aclose()


@pytest.mark.anyio
async def test_a_session_that_cannot_save_thinking_defaults_says_so_over_the_wire(
    tmp_path: Path,
) -> None:
    async with served(LocalSessionClient(_Session(tmp_path))) as remote:
        with pytest.raises(NotImplementedError, match="cannot save thinking defaults"):
            await remote.set_thinking_default(ModelChoice("acme", "large"), "high")


def test_a_model_described_by_a_build_before_thinking_defaults_still_decodes() -> None:
    info = ModelInfo(
        provider_name="acme",
        model="large",
        name="Large",
        api="openai-completions",
        base_url="",
        reasoning=False,
        input=("text",),
        context_window=1000,
        max_tokens=100,
        cost={},
    )
    old = [
        {
            key: value
            for key, value in json.loads(session_wire._dump(ModelInfo, info)).items()
            if key
            not in {"thinking_levels", "thinking_default", "can_star", "can_set_thinking_default"}
        }
    ]

    (decoded,) = session_wire._load(tuple[ModelInfo, ...], json.dumps(old))

    assert decoded == info
    assert (decoded.thinking_levels, decoded.thinking_default, decoded.can_star) == (
        (),
        None,
        False,
    )
