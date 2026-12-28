"""What a llama.cpp server says of its models, and the settings made from it.

The server is a fake llama-swap: it loads a model when the model is first
used, and only then can tell what the model supports.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

import tau_ai.openai_compatible as compatible
from tau_agent import MessageEndEvent
from tau_agent.session import JsonlSessionStorage
from tau_coding import cli, tui_launch
from tau_coding.extensions.builtins.llama_cpp import service as llama_service
from tau_coding.extensions.builtins.llama_cpp.props import (
    ServedDetails,
    served_details,
    with_details,
)
from tau_coding.extensions.providers import DynamicProvider, ProviderModel
from tau_coding.paths import TauPaths
from tau_coding.provider_config import (
    ProviderConfigError,
    ProviderSettings,
    forget_dynamic_provider,
    load_provider_settings,
    save_default_dynamic_model,
    save_dynamic_thinking_level,
    startup_model_choice,
)
from tau_coding.session import CodingSession, CodingSessionConfig, ModelChoice
from tau_coding.session_manager import SessionManager

pytestmark = pytest.mark.anyio

PROVIDER = "llama.cpp-lab"
EFFORTS = {
    "chat_template": "{% if enable_thinking %}{% endif %}",
    "chat_template_caps": {
        "supports_reasoning_effort": True,
        "reasoning_effort_levels": ["none", "low", "high"],
        "reasoning_effort_rejected": [],
    },
    "default_generation_settings": {"n_ctx": 32768},
    "modalities": {"vision": True},
}
SWITCH = {
    "chat_template": "{% if enable_thinking %}{% endif %}",
    "chat_template_caps": {"supports_reasoning_effort": False},
    "default_generation_settings": {"n_ctx": 8192},
    "modalities": {"vision": False},
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Swap:
    """A llama-swap host of `thinker` and `switcher`, neither loaded at first."""

    def __init__(self) -> None:
        self.props: dict[str, dict[str, Any]] = {"thinker": EFFORTS, "switcher": SWITCH}
        self.loaded: set[str] = set()
        self.down = False
        self.paths: list[str] = []
        self.chats: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.paths.append(path)
        if self.down:
            raise httpx2.ConnectError("refused", request=request)
        if path == "/health":
            return httpx2.Response(200, text="OK")
        if path == "/v1/models":
            data = [{"id": name, "owned_by": "llama-swap"} for name in self.props]
            return httpx2.Response(200, json={"object": "list", "data": data})
        if path == "/running":
            running = [{"model": name, "state": "ready"} for name in sorted(self.loaded)]
            return httpx2.Response(200, json={"running": running})
        if path.startswith("/upstream/"):
            name = path.split("/")[2]
            assert name in self.loaded, f"asking {name} for its details would load it"
            return httpx2.Response(200, json=self.props[name])
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.chats.append(body)
            self.loaded.add(body["model"])
            return httpx2.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx2.Response(404)


@pytest.fixture
def swap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Swap:
    server = Swap()

    def client(*_args: object, **_kwargs: object) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(server))

    monkeypatch.setattr(llama_service, "create_async_client", client)
    monkeypatch.setattr(compatible, "create_async_client", client)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("TAU_OFFLINE", raising=False)
    return server


Start = Callable[..., Any]


@pytest.fixture
def start(swap: Swap, tmp_path: Path) -> Start:
    """Start a session the way a new process does, on the saved default if it asks for nothing."""

    async def start(
        provider: str | None = None, model: str | None = None, *, file: str = "a.jsonl"
    ) -> CodingSession:
        project = tmp_path / "project"
        project.mkdir(exist_ok=True)
        settings = load_provider_settings()
        provider, model = startup_model_choice(settings, provider_name=provider, model=model)
        return await CodingSession.load(
            CodingSessionConfig(
                provider=None,
                model=model or "",
                cwd=project,
                storage=JsonlSessionStorage(tmp_path / file),
                session_manager=SessionManager(),
                provider_name=provider or settings.default_provider,
                requested_provider=provider,
                requested_model=model,
                provider_settings=settings,
            )
        )

    return start


@pytest.fixture
async def added(swap: Swap) -> Swap:
    """The host, once it has been added in `/local` as `lab`."""
    from tau_coding.extensions import ExtensionRuntime
    from tau_coding.resources import TauResourcePaths

    runtime = ExtensionRuntime(environment={})
    runtime.load(TauResourcePaths(), include_resource_dirs=False, include_user_dir=False)
    result = await runtime.local_backend_registry.add_server(
        "llama.cpp", {"name": "lab", "endpoint": "http://lab.test:8080", "api_key": ""}
    )
    assert result.committed
    return swap


def _model(session: CodingSession, model: str) -> ProviderModel:
    effective = session._provider_registry.effective(PROVIDER)
    assert effective is not None and isinstance(effective.definition, DynamicProvider)
    return next(item for item in effective.definition.models if item.id == model)


async def _say(session: CodingSession, text: str = "hi") -> None:
    async for _event in session.prompt(text):
        pass


async def test_listing_models_loads_none_and_first_use_teaches_their_details(
    added: Swap, start: Start
) -> None:
    assert not added.loaded
    session = await start(PROVIDER, "thinker")
    assert _model(session, "thinker").thinking_levels is None
    assert session.available_thinking_levels == ()

    await _say(session)

    # What the model takes was unknown, so nothing was sent about thinking.
    assert "reasoning_effort" not in added.chats[0]
    learned = _model(session, "thinker")
    assert learned.context_window == 32768
    assert learned.input_modalities == ("text", "image")
    assert session.available_thinking_levels == ("default", "off", "low", "high")
    assert session.thinking_level == "default"
    assert session._image_support.supported is True
    assert _model(session, "switcher").context_window is None

    asked = added.paths.count("/running")
    await _say(session)
    assert added.paths.count("/running") == asked
    assert "reasoning_effort" not in added.chats[1]
    await session.aclose()

    # Another process knows it too, with the model unloaded again.
    added.loaded.clear()
    again = await start(PROVIDER, "thinker", file="b.jsonl")
    assert again.available_thinking_levels == ("default", "off", "low", "high")
    await again.aclose()


async def test_the_chosen_level_is_sent_and_remembered(added: Swap, start: Start) -> None:
    session = await start(PROVIDER, "thinker")
    await _say(session)
    for level, sent in (("off", "none"), ("high", "high"), ("default", None), ("low", "low")):
        await session.set_thinking_level(level)
        await _say(session)
        assert added.chats[-1].get("reasoning_effort") == sent, level
    await session.aclose()

    again = await start(PROVIDER, "thinker", file="b.jsonl")
    assert again.thinking_level == "low"
    await _say(again)
    assert added.chats[-1]["reasoning_effort"] == "low"

    # A model with only a switch is not sent a level it does not have.
    await again.select_provider_model(ModelChoice(PROVIDER, "switcher"))
    await _say(again)
    assert "reasoning_effort" not in added.chats[-1]
    assert again.available_thinking_levels == ("default", "off", "medium")
    await again.select_provider_model(ModelChoice(PROVIDER, "thinker"))
    assert again.thinking_level == "low"
    await _say(again)
    assert added.chats[-1]["reasoning_effort"] == "low"
    await again.aclose()


async def test_a_known_model_starts_at_default_even_if_it_has_medium(
    added: Swap, start: Start
) -> None:
    session = await start(PROVIDER, "switcher")
    await _say(session)
    await session.aclose()
    again = await start(PROVIDER, "switcher", file="b.jsonl")
    assert "medium" in again.available_thinking_levels
    assert again.thinking_level == again.default_thinking_level == "default"
    await again.aclose()


async def test_a_resumed_session_keeps_its_own_level(added: Swap, start: Start) -> None:
    session = await start(PROVIDER, "thinker")
    await _say(session)
    await session.set_thinking_level("high")
    await _say(session)
    await session.aclose()
    save_dynamic_thinking_level(provider_name=PROVIDER, model="thinker", thinking_level="low")

    resumed = await start(PROVIDER, "thinker")
    assert resumed.thinking_level == "high"
    await _say(resumed)
    assert added.chats[-1]["reasoning_effort"] == "high"
    await resumed.aclose()


async def test_a_resumed_session_keeps_the_level_the_first_answer_taught_it(
    added: Swap, start: Start
) -> None:
    session = await start(PROVIDER, "switcher")
    await _say(session)
    assert (session.thinking_level, "medium" in session.available_thinking_levels) == (
        "default",
        True,
    )
    await session.aclose()

    resumed = await start(PROVIDER, "switcher")
    assert resumed.thinking_level == "default"
    await _say(resumed)
    assert "reasoning_effort" not in added.chats[-1]
    assert [message.role for message in resumed.messages] == ["user", "assistant"] * 2
    await resumed.aclose()


async def test_what_the_first_answer_taught_is_used_for_the_next_request(
    added: Swap, start: Start
) -> None:
    session = await start(PROVIDER, "thinker")
    await _say(session)
    await _say(session)
    assert ["return_progress" in chat for chat in added.chats] == [False, True]
    await session.aclose()


async def test_an_answer_is_shown_before_the_server_is_asked_about_its_model(
    added: Swap, start: Start
) -> None:
    session = await start(PROVIDER, "thinker")
    asked = added.paths.count("/running")
    async for event in session.prompt("hi"):
        if isinstance(event, MessageEndEvent) and event.message.role == "assistant":
            assert added.paths.count("/running") == asked
    assert added.paths.count("/running") > asked
    await session.aclose()


async def test_a_default_thinking_level_can_be_saved_and_cleared(added: Swap, start: Start) -> None:
    session = await start(PROVIDER, "thinker")
    choice = ModelChoice(PROVIDER, "thinker")
    with pytest.raises(ProviderConfigError, match="no thinking levels"):
        session.set_thinking_default(choice, "high")
    await _say(session)
    with pytest.raises(ProviderConfigError, match="not available"):
        session.set_thinking_default(choice, "max")
    session.set_thinking_default(choice, "high")
    (info,) = session.describe_model_settings([choice])
    assert (info.can_set_thinking_default, info.thinking_default) == (True, "high")
    session.set_thinking_default(choice, None)
    assert load_provider_settings().dynamic_thinking_defaults == {}
    await session.aclose()


async def test_a_picked_model_becomes_the_default_for_new_sessions(
    added: Swap, start: Start
) -> None:
    session = await start(PROVIDER, "thinker")
    await session.select_provider_model(ModelChoice(PROVIDER, "switcher"))
    assert startup_model_choice(load_provider_settings(), provider_name=None, model=None) == (
        PROVIDER,
        "switcher",
    )
    await session.aclose()

    # The server need not be up for what is remembered to start a session.
    added.down = True
    again = await start(file="b.jsonl")
    assert (again.provider_name, again.model) == (PROVIDER, "switcher")
    await again.new_session()
    assert (again.provider_name, again.model) == (PROVIDER, "switcher")
    await again.aclose()


async def test_removing_the_server_forgets_its_default(added: Swap, start: Start) -> None:
    save_default_dynamic_model(provider_name=PROVIDER, model="thinker")
    save_dynamic_thinking_level(provider_name=PROVIDER, model="thinker", thinking_level="low")
    session = await start()
    registry = session.extension_runtime.local_backend_registry
    result = await registry.remove_server(PROVIDER)
    assert result.committed

    settings = load_provider_settings()
    assert settings.default_dynamic_model is None
    assert settings.dynamic_thinking_defaults == {}
    await session.aclose()


async def test_print_mode_starts_on_the_saved_default(
    added: Swap, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    save_default_dynamic_model(provider_name=PROVIDER, model="thinker")
    assert await cli.run_openai_print_mode("hi", None, tmp_path)
    assert "hello" in capsys.readouterr().out
    assert added.chats[-1]["model"] == "thinker"


async def test_rpc_starts_and_resumes_on_the_saved_default(added: Swap, tmp_path: Path) -> None:
    save_default_dynamic_model(provider_name=PROVIDER, model="thinker")
    seen: list[tuple[str, str, str | None]] = []

    async def run(session: CodingSession) -> None:
        seen.append((session.provider_name, session.model, session.session_id))
        await _say(session)

    await cli.run_openai_rpc_mode(None, tmp_path, run=run)
    await cli.run_openai_rpc_mode(None, tmp_path, resume_session_id=seen[0][2], run=run)
    assert [item[:2] for item in seen] == [(PROVIDER, "thinker")] * 2
    assert {chat["model"] for chat in added.chats} == {"thinker"}


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[CodingSession]:
    """The sessions the full-screen interface was opened on, without drawing it."""
    sessions: list[CodingSession] = []

    class HeadlessTui:
        def __init__(self, session: CodingSession, **_kwargs: object) -> None:
            sessions.append(session)

        async def run_async(self) -> None:
            return None

    monkeypatch.setattr(tui_launch, "TauTuiApp", HeadlessTui)
    return sessions


async def test_the_tui_starts_on_the_saved_default(
    added: Swap, opened: list[CodingSession], tmp_path: Path
) -> None:
    save_default_dynamic_model(provider_name=PROVIDER, model="thinker")
    await tui_launch.run_tui_app(cwd=tmp_path, model=None)
    (session,) = opened
    assert (session.provider_name, session.model) == (PROVIDER, "thinker")
    await session.aclose()


@pytest.mark.usefixtures("opened")
@pytest.mark.parametrize("mode", ["print", "rpc", "tui"])
async def test_a_default_that_is_gone_is_explained_and_not_replaced(
    swap: Swap, tmp_path: Path, mode: str
) -> None:
    save_default_dynamic_model(provider_name="llama.cpp-gone", model="m")
    with pytest.raises(ProviderConfigError, match="llama.cpp-gone:m is the saved default"):
        if mode == "print":
            await cli.run_openai_print_mode("hi", None, tmp_path)
        elif mode == "tui":
            await tui_launch.run_tui_app(cwd=tmp_path, model=None)
        else:
            await cli.run_openai_rpc_mode(None, tmp_path)
    assert swap.chats == []


async def test_a_probe_loads_the_model_and_reports_it(added: Swap, start: Start) -> None:
    session = await start(PROVIDER, "thinker")
    report = await session.probe_model_window("switcher")
    assert added.chats[-1]["model"] == "switcher"
    assert "8,192" in report and "default, off, medium" in report
    assert (session.model, session.available_thinking_levels) == ("thinker", ())
    await session.aclose()


async def test_a_server_that_stops_answering_does_not_fail_the_turn(
    added: Swap, start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await start(PROVIDER, "thinker")
    registry = session._provider_registry

    async def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("gone")

    monkeypatch.setattr(registry, "refresh", fail)
    await _say(session)
    assert session.messages[-1].role == "assistant"
    assert session.available_thinking_levels == ()
    await session.aclose()


async def test_offline_asks_nothing_more_after_an_answer(
    added: Swap, start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_OFFLINE", "1")
    session = await start(PROVIDER, "thinker")
    before = added.paths.count("/running")
    await _say(session)
    assert added.paths.count("/running") == before
    await session.aclose()


@pytest.mark.parametrize(
    ("props", "levels"),
    [
        (EFFORTS, ("default", "off", "low", "high")),
        (SWITCH, ("default", "off", "medium")),
        ({"chat_template": "plain", "chat_template_caps": {}}, ()),
        ({"chat_template": "{{ enable_thinking }}"}, None),
        (
            {
                "chat_template_caps": {
                    "supports_reasoning_effort": True,
                    "reasoning_effort_levels": ["none", "low", "max", "new"],
                    "reasoning_effort_rejected": ["none"],
                }
            },
            ("default", "low", "max"),
        ),
        ([], None),
    ],
)
def test_levels_come_from_the_chat_template(props: object, levels: tuple[str, ...] | None) -> None:
    assert served_details(props).thinking_levels == levels


def test_what_was_learned_stays_until_the_server_says_otherwise() -> None:
    remembered = ProviderModel(
        id="m", context_window=100, input_modalities=("text",), thinking_levels=("default", "off")
    )
    kept = with_details(ProviderModel(id="m"), None, remembered)
    assert (kept.context_window, kept.thinking_levels) == (100, ("default", "off"))
    changed = with_details(
        ProviderModel(id="m"), ServedDetails(context_window=50, thinking_levels=()), remembered
    )
    assert (changed.context_window, changed.thinking_levels) == (50, ())


def test_the_settings_file_keeps_the_dynamic_fields_only_when_set(tmp_path: Path) -> None:
    assert "default_dynamic_model" not in ProviderSettings().to_json()
    assert "dynamic_thinking_defaults" not in ProviderSettings().to_json()
    paths = TauPaths(home=tmp_path)
    save_default_dynamic_model(provider_name="llama.cpp-a", model="m", paths=paths)
    save_dynamic_thinking_level(
        provider_name="llama.cpp-b", model="m", thinking_level="off", paths=paths
    )
    forget_dynamic_provider("llama.cpp-a", paths)
    settings = load_provider_settings(paths)
    assert settings.default_dynamic_model is None
    assert settings.dynamic_thinking_defaults == {"llama.cpp-b": {"m": "off"}}
