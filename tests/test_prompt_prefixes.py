"""Prompt prefixes: `!` and the ones extensions register."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest

from tau_agent.messages import CustomMessage
from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.resources import TauResourcePaths
from tau_coding.session_types import (
    TERMINAL_COMMAND_PREFIX,
    PrefixedPrompt,
    PromptCompletion,
    PromptCompletionMatch,
    PromptPrefix,
    parse_prompt_prefix,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


PERCENT = PromptPrefix("%", "Python")


def _custom(messages: Iterable[object]) -> list[CustomMessage]:
    return [message for message in messages if isinstance(message, CustomMessage)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("! ls", PrefixedPrompt("!", "ls", private=False)),
        ("  !! ls -la  ", PrefixedPrompt("!", "ls -la", private=True)),
        ("%x + 1", PrefixedPrompt("%", "x + 1", private=False)),
        ("%%\nprint(x)", PrefixedPrompt("%", "print(x)", private=True)),
        ("!!!x", PrefixedPrompt("!", "!x", private=True)),
    ],
)
def test_parse_prompt_prefix(text: str, expected: PrefixedPrompt) -> None:
    assert parse_prompt_prefix(text, (TERMINAL_COMMAND_PREFIX, PERCENT)) == expected


@pytest.mark.parametrize("text", ["!", "%% ", "hello % x", "/help", "% x"])
def test_parse_prompt_prefix_leaves_other_prompts(text: str) -> None:
    # `% x` is an ordinary prompt when no extension registered `%`.
    assert parse_prompt_prefix(text) is None


PREFIX_EXTENSION = """
from tau_coding.extensions import PromptCompletion, PromptCompletionMatch

def setup_loop(tau):
    async def run(prompt, context):
        if prompt.text == "boom":
            raise RuntimeError("it broke")
        if prompt.text == "quiet":
            return "Nothing to run."
        tau.send_custom_message(
            f"ran {prompt.text}",
            custom_type="echo",
            details={"private": prompt.private},
            trigger_turn=False,
            exclude_from_context=prompt.private,
        )
        return None

    def complete(text, cursor, context):
        if text == "boom":
            raise RuntimeError("no completion")
        word = text[:cursor].rsplit(" ", 1)[-1]
        names = [name for name in ("alpha", "alpine", "beta") if name.startswith(word)]
        return PromptCompletion(
            cursor - len(word), cursor, tuple(PromptCompletionMatch(n, "name") for n in names)
        )

    tau.register_prompt_prefix("%", run, description="Echo", complete=complete)
    tau.register_prompt_prefix("%", run, description="Again")
    tau.register_prompt_prefix("!", run, description="Shell")
    tau.register_prompt_prefix("7", run, description="Digit")
    for leader in "#->*`+~|[<":
        tau.register_prompt_prefix(leader, run, description="Markdown")
    tau.register_prompt_prefix("::", run, description="Two")
"""


def _config(tmp_path: Path, provider: FakeProvider) -> CodingSessionConfig:
    paths = TauResourcePaths(
        root=tmp_path / "home-tau",
        cwd=tmp_path / "project",
        agents_root=tmp_path / "home-agents",
    )
    extensions = paths.root / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "prefixes.py").write_text(PREFIX_EXTENSION, encoding="utf-8")
    assert paths.cwd is not None
    paths.cwd.mkdir(parents=True)
    return CodingSessionConfig(
        provider=provider,
        model="fake",
        storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
        cwd=paths.cwd,
        resource_paths=paths,
    )


async def test_an_extension_registers_a_prefix_and_bad_ones_are_reported(
    tmp_path: Path,
) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([])))
    try:
        assert session.prompt_prefixes == (
            TERMINAL_COMMAND_PREFIX,
            PromptPrefix("%", "Echo", runs_during_run=False, completes=True),
        )
        problems = [
            diagnostic.message
            for diagnostic in session.resource_diagnostics
            if "prompt prefix" in diagnostic.message
        ]
        assert problems == [
            "prompt prefix `%` already registered by extension `prefixes`; ignoring duplicate",
            "prompt prefix `!` is the session's own, for shell commands",
            "prompt prefix `7` is not one of $ % & : ; = ? ^",
            *(f"prompt prefix `{leader}` is not one of $ % & : ; = ? ^" for leader in "#->*`+~|[<"),
            "prompt prefix `::` is not one character",
        ]
    finally:
        await session.aclose()


async def test_the_session_runs_a_prefix_and_returns_what_it_added(tmp_path: Path) -> None:
    provider = FakeProvider([])
    session = await CodingSession.load(_config(tmp_path, provider))
    try:
        shown = await session.run_prompt_prefix("%", "x", private=False)
        hidden = await session.run_prompt_prefix("%", "y", private=True)
        quiet = await session.run_prompt_prefix("%", "quiet", private=False)
        broken = await session.run_prompt_prefix("%", "boom", private=False)

        assert [message.text for message in _custom(shown.messages)] == ["ran x"]
        assert (shown.ok, shown.notice) == (True, None)
        (message,) = hidden.messages
        assert isinstance(message, CustomMessage)
        assert message.exclude_from_context is True
        assert (quiet.messages, quiet.notice, quiet.ok) == ((), "Nothing to run.", False)
        assert broken.notice == "% failed: it broke"
        assert not broken.ok
        # The messages are in the conversation, and nothing was sent to the model.
        assert [m.text for m in session.messages if isinstance(m, CustomMessage)] == [
            "ran x",
            "ran y",
        ]
        assert provider.calls == []
        with pytest.raises(KeyError):
            await session.run_prompt_prefix("&", "x", private=False)
    finally:
        await session.aclose()


async def test_a_prefix_completes_its_text(tmp_path: Path) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([])))
    try:
        answer = await session.complete_prompt_prefix("%", "x = al", 6)
        shell = await session.complete_prompt_prefix("!", "ls", 2)
        broken = await session.complete_prompt_prefix("%", "boom", 4)
        again = await session.complete_prompt_prefix("%", "boom", 4)

        assert answer == PromptCompletion(
            4, 6, (PromptCompletionMatch("alpha", "name"), PromptCompletionMatch("alpine", "name"))
        )
        assert (shell, broken, again) == (None, None, None)
        failures = [
            diagnostic.message
            for diagnostic in session.resource_diagnostics
            if "completion" in diagnostic.message
        ]
        assert len(failures) == 1  # Once, not on every key.
    finally:
        await session.aclose()


async def test_a_prefix_waits_for_the_agent_unless_it_runs_during_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await CodingSession.load(_config(tmp_path, FakeProvider([])))
    try:
        monkeypatch.setattr(type(session._harness), "is_running", property(lambda _: True))

        result = await session.run_prompt_prefix("%", "x", private=False)

        assert result.notice == "A prompt starting with % runs when the agent is idle."
        assert (result.messages, result.ok) == ((), False)
    finally:
        monkeypatch.undo()
        await session.aclose()


async def test_the_snapshot_lists_the_prefixes(tmp_path: Path) -> None:
    from tau_coding.local_session_client import LocalSessionClient

    session = await CodingSession.load(_config(tmp_path, FakeProvider([])))
    client = LocalSessionClient(session)
    try:
        snapshot = client.snapshot()
        assert [prefix.prefix for prefix in snapshot.prompt_prefixes] == ["!", "%"]
        assert "run_prompt_prefix" in snapshot.capabilities
        result = await client.run_prompt_prefix("%", "z", private=False)
        assert [message.text for message in _custom(result.messages)] == ["ran z"]
        assert "complete_prompt_prefix" in snapshot.capabilities
        completion = await client.complete_prompt_prefix("%", "be", 2)
        assert completion is not None
        assert [match.text for match in completion.matches] == ["beta"]
    finally:
        await session.aclose()


async def test_print_mode_runs_an_extension_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tau_coding.cli import run_print_mode

    extension = tmp_path / "prefixes.py"
    extension.write_text(PREFIX_EXTENSION, encoding="utf-8")
    provider = FakeProvider([])
    storage = JsonlSessionStorage(tmp_path / "print.jsonl")

    ran = await run_print_mode(
        prompt="% hello",
        model="fake",
        cwd=tmp_path,
        provider=provider,
        storage=storage,
        extension_paths=(extension,),
    )
    quiet = await run_print_mode(
        prompt="%quiet",
        model="fake",
        cwd=tmp_path,
        provider=provider,
        storage=JsonlSessionStorage(tmp_path / "quiet.jsonl"),
        extension_paths=(extension,),
    )

    captured = capsys.readouterr()
    assert (ran, quiet) == (True, False)
    assert "ran hello" in captured.out
    assert "Nothing to run." in captured.err
    assert provider.calls == []
