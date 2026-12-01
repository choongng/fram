"""`--auto-compact-threshold N` reaches the session in every headless mode.

The flag was parsed for every mode but passed on only to the TUI, so a print,
RPC or `serve` run compacted at the model's default limit whatever it was given.
"""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from pi_event_helpers import assistant_done, assistant_start, text_delta
from tau_agent import AssistantMessage
from tau_ai import FakeProvider
from tau_coding import cli
from tau_coding.cli import app, run_print_mode
from tau_coding.paths import TauPaths
from tau_coding.provider_config import OpenAICompatibleProviderConfig, ProviderSettings
from tau_coding.session import CodingSessionConfig
from tau_coding.session_manager import SessionManager


class _ClosableFakeProvider(FakeProvider):
    async def aclose(self) -> None:
        pass


def test_the_flag_reaches_print_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def fake_print_mode(*_args: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "run_openai_print_mode", fake_print_mode)

    result = CliRunner().invoke(app, ["-p", "--auto-compact-threshold", "4000", "Say hello"])

    assert result.exit_code == 0, result.output
    assert seen["auto_compact_token_threshold"] == 4000


@pytest.mark.anyio
async def test_the_configured_provider_path_passes_it_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("m",),
                default_model="m",
            ),
        ),
    )
    seen: dict[str, object] = {}

    async def fake_run_print_mode(**kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(cli, "load_provider_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_model_provider", lambda *_a, **_k: _ClosableFakeProvider([]))
    monkeypatch.setattr(cli, "run_print_mode", fake_run_print_mode)

    ok = await cli.run_openai_print_mode(
        "hello",
        "m",
        tmp_path,
        provider_name="local",
        session_manager=SessionManager(TauPaths(home=tmp_path / ".tau")),
        auto_compact_token_threshold=4000,
    )

    assert ok is True
    assert seen["auto_compact_token_threshold"] == 4000


@pytest.mark.anyio
async def test_print_mode_sessions_compact_at_the_given_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configs: list[CodingSessionConfig] = []
    prepare = cli.prepare_coding_session

    async def recording_prepare(config: CodingSessionConfig, **kwargs: Any) -> Any:
        configs.append(config)
        return await prepare(config, **kwargs)

    monkeypatch.setattr(cli, "prepare_coding_session", recording_prepare)
    reply = AssistantMessage(content="hi", model="fake")
    provider = FakeProvider([[assistant_start(), text_delta("hi"), assistant_done(reply)]])

    ok = await run_print_mode(
        prompt="hello",
        model="fake",
        cwd=tmp_path,
        provider=provider,
        auto_compact_token_threshold=4000,
    )

    assert ok is True
    assert [config.auto_compact_token_threshold for config in configs] == [4000]


@pytest.mark.parametrize(
    "args",
    [
        ["--mode", "rpc", "--auto-compact-threshold", "4000"],
        ["--auto-compact-threshold", "4000", "serve", "--socket", "s.sock"],
    ],
)
def test_the_flag_reaches_rpc_and_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]
) -> None:
    seen: dict[str, object] = {}

    async def fake_rpc_mode(*_args: object, **kwargs: object) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(cli, "run_openai_rpc_mode", fake_rpc_mode)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    assert seen["auto_compact_token_threshold"] == 4000


@pytest.mark.parametrize("value", ["0", "-5"])
def test_a_threshold_below_one_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    async def fake_print_mode(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("print mode must not run")

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "run_openai_print_mode", fake_print_mode)

    result = CliRunner().invoke(app, ["-p", f"--auto-compact-threshold={value}", "hi"])

    assert result.exit_code == 2
