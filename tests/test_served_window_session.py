"""A session learns a custom provider's window from its server: after a first
answer, or when `/model-probe` asks."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path

import pytest

from pi_event_helpers import assistant_done, assistant_start
from tau_agent import AssistantMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding.catalog_edit import save_served_window
from tau_coding.catalog_loader import user_catalog_path
from tau_coding.paths import TauPaths
from tau_coding.provider_config import load_provider_settings
from tau_coding.provider_login import CustomProviderLogin, save_custom_provider
from tau_coding.resources import TauResourcePaths
from tau_coding.session import CodingSession, CodingSessionConfig


def _answer(text: str) -> list[object]:
    return [assistant_start(), assistant_done({"content": text})]


async def _session_on_lab(
    tmp_path: Path, *, answers: int, windows: dict[str, int] | None = None
) -> tuple[CodingSession, TauPaths]:
    paths = TauPaths(home=tmp_path / "home")
    save_custom_provider(
        CustomProviderLogin(
            provider_name="lab",
            display_name="Lab",
            base_url="http://lab.invalid/v1",
            api_key_env="LAB_API_KEY",
            models=("mimo",),
            default_model="mimo",
            api_key="sk-lab",
        ),
        paths=paths,
    )
    for model, window in (windows or {}).items():
        save_served_window("lab", model, window, paths=paths)
    settings = load_provider_settings(paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([_answer(f"answer {n}") for n in range(answers)]),
            model="mimo",
            provider_name="lab",
            provider_settings=settings,
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(paths=paths),
        )
    )
    return session, paths


def _record_asks(monkeypatch: pytest.MonkeyPatch, window: int | None) -> list[str]:
    asked: list[str] = []

    async def served(provider: object, model: str, **_kwargs: object) -> int | None:
        asked.append(model)
        return window

    monkeypatch.setattr("tau_coding.session.served_context_window", served)
    return asked


async def _prompt(session: CodingSession, text: str) -> None:
    async for _event in session.prompt(text):
        pass


@pytest.mark.anyio
async def test_a_window_the_catalog_lacks_is_asked_for_after_the_first_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _record_asks(monkeypatch, 98304)
    session, paths = await _session_on_lab(tmp_path, answers=2)

    await _prompt(session, "first")
    await _prompt(session, "second")

    assert asked == ["mimo"]
    assert session.context_window_tokens == 98304
    assert session.context_window_source == "reported by the provider's server"
    catalog = tomllib.loads(user_catalog_path(paths).read_text(encoding="utf-8"))
    lab = next(p for p in catalog["providers"] if p["name"] == "lab")
    assert lab["context_windows"] == {"mimo": 98304}


@pytest.mark.anyio
async def test_a_window_the_catalog_has_is_never_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _record_asks(monkeypatch, 98304)
    session, _paths = await _session_on_lab(tmp_path, answers=1, windows={"mimo": 65536})

    await _prompt(session, "first")

    assert asked == []
    assert session.context_window_tokens == 65536


@pytest.mark.anyio
async def test_a_server_that_reports_no_window_is_asked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _record_asks(monkeypatch, None)
    session, paths = await _session_on_lab(tmp_path, answers=2)

    await _prompt(session, "first")
    await _prompt(session, "second")

    assert asked == ["mimo"]
    assert session.context_window_source.startswith("default")
    assert "context_windows" not in user_catalog_path(paths).read_text(encoding="utf-8")


def _record_probe(monkeypatch: pytest.MonkeyPatch, answers: list[int | None]) -> list[str]:
    """Have the server answer `answers` in turn, and record what was asked."""
    calls: list[str] = []

    async def served(provider: object, model: str, **_kwargs: object) -> int | None:
        calls.append(f"ask {model}")
        return answers.pop(0)

    async def load(provider: object, model: str, **_kwargs: object) -> None:
        calls.append(f"load {model}")

    monkeypatch.setattr("tau_coding.session.served_context_window", served)
    monkeypatch.setattr("tau_coding.session.load_served_model", load)
    return calls


def _saved_windows(paths: TauPaths) -> dict[str, int]:
    catalog = tomllib.loads(user_catalog_path(paths).read_text(encoding="utf-8"))
    lab = next(p for p in catalog["providers"] if p["name"] == "lab")
    return dict(lab.get("context_windows", {}))


@pytest.mark.anyio
async def test_a_probe_replaces_the_catalogs_window_without_loading_a_loaded_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_probe(monkeypatch, [131072])
    session, paths = await _session_on_lab(tmp_path, answers=0, windows={"mimo": 65536})

    message = await session.probe_model_window()

    assert calls == ["ask mimo"]
    assert "131,072-token window (the catalog had 65,536)" in message
    assert session.context_window_tokens == 131072
    assert _saved_windows(paths) == {"mimo": 131072}


@pytest.mark.anyio
async def test_a_probe_loads_a_model_the_server_reports_nothing_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_probe(monkeypatch, [None, 98304])
    session, paths = await _session_on_lab(tmp_path, answers=0)

    message = await session.probe_model_window("mimo")

    assert calls == ["ask mimo", "load mimo", "ask mimo"]
    assert "98,304-token window" in message
    assert _saved_windows(paths) == {"mimo": 98304}


@pytest.mark.anyio
async def test_a_probe_that_gets_no_window_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record_probe(monkeypatch, [None, None])
    session, paths = await _session_on_lab(tmp_path, answers=0, windows={"mimo": 65536})

    message = await session.probe_model_window()

    assert message == "lab:mimo: the server reports no context window after loading it."
    assert session.context_window_tokens == 65536
    assert _saved_windows(paths) == {"mimo": 65536}


@pytest.mark.anyio
async def test_a_probe_of_a_builtin_provider_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_probe(monkeypatch, [])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5.4",
            provider_name="openai",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )

    message = await session.probe_model_window()

    assert calls == []
    assert message.startswith("Not probing openai:gpt-5.4")


@pytest.mark.anyio
async def test_a_failed_ask_after_an_answer_leaves_the_turn_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_args: object, **_kwargs: object) -> int | None:
        raise RuntimeError("no route to host")

    monkeypatch.setattr("tau_coding.session.served_context_window", broken)
    session, _paths = await _session_on_lab(tmp_path, answers=1)

    await _prompt(session, "first")

    assert session.messages[-1].text == "answer 0"
    assert session.context_window_source.startswith("default")


@pytest.mark.anyio
async def test_a_builtin_providers_server_is_never_asked_after_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _record_asks(monkeypatch, 98304)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([_answer("hello")]),
            model="gpt-5.4",
            provider_name="openai",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )

    await _prompt(session, "first")

    assert asked == []


@pytest.mark.anyio
async def test_a_probe_waits_for_the_run_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_probe(monkeypatch, [131072])
    session, _paths = await _session_on_lab(tmp_path, answers=0)
    monkeypatch.setattr(CodingSession, "is_running", property(lambda _self: True))

    message = await session.probe_model_window()

    assert calls == []
    assert message.startswith("Not probing lab:mimo during a run")


@pytest.mark.anyio
async def test_a_second_probe_is_refused_while_the_first_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loading = asyncio.Event()
    loaded = asyncio.Event()

    async def served(provider: object, model: str, **_kwargs: object) -> int | None:
        loading.set()
        await loaded.wait()
        return 98304

    monkeypatch.setattr("tau_coding.session.served_context_window", served)
    session, _paths = await _session_on_lab(tmp_path, answers=0)

    first = asyncio.create_task(session.probe_model_window())
    await loading.wait()
    second = await session.probe_model_window()
    loaded.set()

    assert second == "Not probing lab:mimo: a probe is already running."
    assert "98,304-token window" in await first


@pytest.mark.anyio
async def test_a_probe_replaces_a_window_an_overflow_stated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record_probe(monkeypatch, [131072])
    session, _paths = await _session_on_lab(tmp_path, answers=0, windows={"mimo": 65536})
    session._learn_stated_context_window(
        AssistantMessage(
            stop_reason="error",
            error_message="request (50000 tokens) exceeds the available context size "
            "(49152 tokens)",
        )
    )
    assert session.context_window_tokens == 49152

    await session.probe_model_window()

    assert session.context_window_tokens == 131072
    assert session.context_window_source == "reported by the provider's server"
