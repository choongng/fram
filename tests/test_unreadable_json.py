"""JSON that `json.loads` refuses with something other than `JSONDecodeError`:
an integer of thousands of digits, and brackets nested past the stack."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from tau_agent.session.jsonl import SessionJsonlError, entry_from_json_line
from tau_ai import anthropic, google, http_errors, mistral, openai_codex, openai_compatible
from tau_coding.extensions.builtins.llama_cpp.router import _forward_download_progress
from tau_coding.paths import TauPaths
from tau_coding.shell_config import ShellConfigError, load_shell_settings, shell_settings_path
from tau_exec.edit_tool import prepare_edit_arguments
from tau_exec.local_job_store import _read_marker

_HUGE_NUMBER = '{"count": ' + "9" * 5000 + "}"
_DEEP = '{"a": ' + "[" * 200_000 + "]" * 200_000 + "}"
_UNREADABLE = pytest.mark.parametrize("text", [_HUGE_NUMBER, _DEEP], ids=["number", "nesting"])


@_UNREADABLE
def test_the_samples_are_not_plain_decode_errors(text: str) -> None:
    with pytest.raises((ValueError, RecursionError)) as raised:
        json.loads(text)
    assert not isinstance(raised.value, json.JSONDecodeError)


@_UNREADABLE
@pytest.mark.parametrize(
    "loads_object",
    [
        module._loads_object
        for module in (anthropic, google, http_errors, mistral, openai_codex, openai_compatible)
    ],
    ids=lambda function: function.__module__,
)
def test_a_provider_takes_unreadable_json_as_invalid(
    loads_object: Callable[[str], Mapping[str, object] | None], text: str
) -> None:
    assert loads_object(text) is None


@_UNREADABLE
def test_tool_arguments_that_cannot_be_read_are_kept_as_text(text: str) -> None:
    builder = openai_compatible._ToolCallBuilder()
    builder.add_delta({"id": "call-1", "function": {"name": "write", "arguments": text}})
    assert builder.build().arguments == {"_raw_arguments": text}


@_UNREADABLE
def test_an_unreadable_session_line_is_a_session_error(text: str) -> None:
    with pytest.raises(SessionJsonlError):
        entry_from_json_line(text)


@_UNREADABLE
def test_unreadable_edits_are_left_for_the_edit_tool_to_refuse(text: str) -> None:
    assert prepare_edit_arguments({"path": "a", "edits": text})["edits"] == text


@_UNREADABLE
def test_unreadable_shell_settings_are_a_settings_error(tmp_path: Path, text: str) -> None:
    paths = TauPaths(home=tmp_path)
    path = shell_settings_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ShellConfigError):
        load_shell_settings(paths)


@_UNREADABLE
def test_an_unreadable_download_event_is_passed_over(text: str) -> None:
    seen: list[tuple[int, int]] = []

    _forward_download_progress(text, "model", lambda done, total: seen.append((done, total)))

    assert seen == []


@_UNREADABLE
def test_an_unreadable_job_marker_is_no_marker(tmp_path: Path, text: str) -> None:
    marker = tmp_path / "marker"
    marker.write_text(text, encoding="utf-8")

    assert _read_marker(marker) is None
