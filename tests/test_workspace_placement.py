"""The workspace placement: its spelling, its record in the index, and its key."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tau_coding import cli
from tau_coding.cli import app
from tau_coding.sandbox import SandboxError, SandboxSettings
from tau_coding.shell_config import ShellConfigError, ShellSettings, shell_settings_from_json
from tau_coding.workspace_placement import (
    TOKEN_KEY_BYTES,
    WorkspaceDescriptor,
    executor_token_key,
    parse_workspace_placement,
)


@pytest.mark.parametrize(
    ("spelled", "placement"),
    [
        ("in-process", "in_process"),
        ("local-process", "local_process"),
        ("local_process", "local_process"),
        (" Local-Process ", "local_process"),
        ("sandbox", "sandbox"),
    ],
)
def test_a_placement_is_spelled_with_a_hyphen_or_an_underscore(
    spelled: str, placement: str
) -> None:
    assert parse_workspace_placement(spelled) == placement


def test_an_unknown_placement_says_what_is_known() -> None:
    with pytest.raises(ValueError, match="Use in-process, local-process or sandbox"):
        parse_workspace_placement("remote")


def test_a_descriptor_round_trips_and_names_its_label() -> None:
    descriptor = WorkspaceDescriptor(placement="local_process", root="/work/project")

    assert WorkspaceDescriptor.from_json(descriptor.to_json()) == descriptor
    assert descriptor.label == "/work/project"


@pytest.mark.parametrize(
    "data",
    [None, "local", {"placement": "remote", "root": "/p"}, {"placement": "in_process"}],
)
def test_a_descriptor_this_tau_does_not_know_is_none(data: object) -> None:
    assert WorkspaceDescriptor.from_json(data) is None


def test_the_setting_defaults_to_local_process_and_is_written_only_when_changed() -> None:
    assert shell_settings_from_json({}).workspace_placement == "local_process"
    chosen = shell_settings_from_json({"workspacePlacement": "in-process"})

    assert chosen.workspace_placement == "in_process"
    assert chosen.to_json()["workspacePlacement"] == "in-process"
    assert shell_settings_from_json(chosen.to_json()) == chosen
    assert "workspacePlacement" not in ShellSettings().to_json()


@pytest.mark.parametrize("value", ["remote", 3])
def test_the_setting_refuses_an_unknown_placement(value: object) -> None:
    with pytest.raises(ShellConfigError, match="workspacePlacement"):
        shell_settings_from_json({"workspacePlacement": value})


def test_the_token_key_is_made_once_for_this_user_only(tmp_path: Path) -> None:
    path = tmp_path / "home" / "tau-exec.key"

    key, note = executor_token_key(path)

    assert note is None
    assert len(key) == TOKEN_KEY_BYTES
    assert executor_token_key(path) == (key, None)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [entry.name for entry in path.parent.iterdir()] == ["tau-exec.key"]


def test_a_token_key_that_cannot_be_kept_is_this_runs_own(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")

    key, note = executor_token_key(blocked / "tau-exec.key")

    assert len(key) == TOKEN_KEY_BYTES
    assert note is not None and "is not used" in note
    assert executor_token_key(blocked / "tau-exec.key")[0] != key


def _unusable(path: Path, why: str) -> None:
    key, note = executor_token_key(path)
    assert len(key) == TOKEN_KEY_BYTES
    assert note is not None and why in note and str(path) in note
    assert executor_token_key(path)[0] != key


def test_a_token_key_of_the_wrong_length_is_not_used(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.key"
    path.write_bytes(b"short")
    path.chmod(0o600)

    _unusable(path, "5 bytes long")
    assert path.read_bytes() == b"short"


def test_a_token_key_others_can_read_is_not_used(tmp_path: Path) -> None:
    path = tmp_path / "tau-exec.key"
    path.write_bytes(b"k" * TOKEN_KEY_BYTES)
    path.chmod(0o644)

    _unusable(path, "others can read it (mode 644")


@pytest.mark.parametrize("dangling", [False, True])
def test_a_token_key_that_is_a_link_is_not_followed(tmp_path: Path, dangling: bool) -> None:
    target = tmp_path / "elsewhere"
    if not dangling:
        target.write_bytes(b"k" * TOKEN_KEY_BYTES)
        target.chmod(0o600)
    path = tmp_path / "tau-exec.key"
    path.symlink_to(target)

    _unusable(path, "symbolic link")
    assert target.exists() is not dangling


def test_the_workspace_option_reaches_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def fake_print(*args: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "run_openai_print_mode", fake_print)

    result = CliRunner().invoke(app, ["-p", "--workspace", "local-process", "hello"])

    assert result.exit_code == 0, result.output
    assert seen["workspace_placement"] == "local_process"


def test_without_the_option_the_runner_is_given_no_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    async def fake_print(*args: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "run_openai_print_mode", fake_print)

    result = CliRunner().invoke(app, ["-p", "hello"])

    assert result.exit_code == 0, result.output
    assert "workspace_placement" not in seen


def test_the_workspace_option_refuses_an_unknown_placement() -> None:
    result = CliRunner().invoke(app, ["-p", "--workspace", "remote", "hello"])

    assert result.exit_code != 0
    assert "Unknown workspace placement: remote" in " ".join(result.output.split())


@pytest.mark.parametrize(
    ("sandbox", "said"),
    [
        ({"memoryMb": 0}, "sandbox.memoryMb must be a positive whole number"),
        ({"pids": True}, "sandbox.pids must be a positive whole number"),
        ({"tmpMb": 1.5}, "sandbox.tmpMb must be a positive whole number"),
        ({"cpus": "2"}, "sandbox.cpus must be a positive number"),
        ({"image": ""}, "sandbox.image must be a non-empty string"),
        ({"image": "-v"}, "sandbox.image '-v' is not an image name"),
        ({"runtime": "/bin/sh"}, "sandbox.runtime is not a setting"),
        ({"hostTools": "yes"}, "sandbox.hostTools must be true or false"),
        ([], "sandbox must be a JSON object"),
    ],
)
def test_a_sandbox_setting_that_cannot_be_used_says_which_key(sandbox: object, said: str) -> None:
    with pytest.raises(ShellConfigError) as raised:
        shell_settings_from_json({"sandbox": sandbox})

    assert said in str(raised.value)


def test_the_sandbox_setting_is_read_and_its_limits_kept() -> None:
    settings = shell_settings_from_json(
        {"workspacePlacement": "sandbox", "sandbox": {"memoryMb": 512, "image": "localhost/x:1"}}
    )

    assert settings.workspace_placement == "sandbox"
    assert settings.sandbox.memory_mb == 512
    assert settings.sandbox.image == "localhost/x:1"
    assert settings.sandbox.pids == SandboxSettings().pids
    assert settings.to_json()["sandbox"] == {"image": "localhost/x:1", "memoryMb": 512}
    with pytest.raises(ShellConfigError, match=r"sandbox\.pids"):
        shell_settings_from_json({"sandbox": {"pids": 0}})
    assert settings.sandbox.host_tools is False
    allowed = shell_settings_from_json({"sandbox": {"hostTools": True}})
    assert allowed.sandbox.host_tools is True
    assert allowed.to_json()["sandbox"] == {"hostTools": True}


def test_a_sandbox_that_cannot_be_used_ends_the_run_saying_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(*args: object, **kwargs: object) -> bool:
        assert kwargs["workspace_placement"] == "sandbox"
        raise SandboxError("the image localhost/x:1 is not in your image store")

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "run_openai_print_mode", refuse)

    result = CliRunner().invoke(app, ["-p", "--workspace", "sandbox", "hello"])

    assert result.exit_code == 1
    assert "Error: the sandbox cannot be used: the image localhost/x:1" in result.output
    assert "Traceback" not in result.output


def test_a_sandbox_that_cannot_be_used_ends_the_tui_before_it_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(*args: object, **kwargs: object) -> None:
        assert kwargs["workspace_placement"] == "sandbox"
        raise SandboxError("the session s1 ran in the sandbox")

    monkeypatch.setattr(cli, "_startup_update_notice", lambda: None)
    monkeypatch.setattr(cli, "_require_interactive_terminal", lambda: None)
    monkeypatch.setattr(cli, "run_openai_tui", refuse)

    result = CliRunner().invoke(app, ["--workspace", "sandbox", "--new-session"])

    assert result.exit_code == 1
    assert "Error: the sandbox cannot be used: the session s1 ran" in result.output
    assert "Traceback" not in result.output
