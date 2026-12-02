import asyncio
import json
import queue
from collections.abc import AsyncIterator, Callable
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from pi_event_helpers import assistant_done, assistant_start, text_delta
from tau_agent import AssistantMessage, Usage, UserMessage
from tau_agent.session import (
    CompactionEntry,
    CustomMessageEntry,
    JsonlSessionStorage,
    LeafEntry,
    MessageEntry,
    ModelChangeEntry,
)
from tau_ai import FakeProvider
from tau_coding import (
    CodingSession,
    CodingSessionConfig,
    ModelChoice,
    OpenAICompatibleProviderConfig,
    ProviderSettings,
    SessionManager,
    TauPaths,
)
from tau_coding import cli as cli_module
from tau_coding.extensions import LoopAPI
from tau_coding.extensions.loader import LoadedExtension
from tau_coding.provider_config import ProviderModelMetadata
from tau_coding.rpc import RpcServer
from tau_coding.session_recall import COMPACTION_INDEX_HEADING


async def _session(tmp_path: Path, provider: FakeProvider) -> CodingSession:
    return await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )


@pytest.mark.anyio
async def test_rpc_streams_correlated_response_and_events(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                text_delta("hello"),
                assistant_done(AssistantMessage(content="hello", model="fake")),
            ]
        ]
    )
    session = await _session(tmp_path, provider)
    stdin = StringIO('{"id":"one","type":"prompt","message":"hi"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    records = [json.loads(line) for line in stdout.getvalue().split("\n") if line]
    assert records[0] == {
        "type": "response",
        "command": "prompt",
        "success": True,
        "id": "one",
    }
    assert any(record["type"] == "agent_start" for record in records)
    assert records[-1]["type"] == "agent_settled"


class _ScriptedStdin:
    """An input stream whose lines the test supplies while the server runs."""

    def __init__(self) -> None:
        self._lines: queue.Queue[str] = queue.Queue()

    def send(self, record: dict[str, object] | None) -> None:
        """Supply one command, or end the stream with None."""
        self._lines.put("" if record is None else json.dumps(record) + "\n")

    def readline(self) -> str:
        return self._lines.get()


async def _wait_for_records(
    stdout: StringIO, done: Callable[[list[dict[str, object]]], bool]
) -> list[dict[str, object]]:
    async def poll() -> list[dict[str, object]]:
        while True:
            records = [json.loads(line) for line in stdout.getvalue().split("\n") if line]
            if done(records):
                return records
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout=5)


@pytest.mark.anyio
async def test_rpc_steer_sent_while_a_run_is_ending_gets_a_run_of_its_own(
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [
            [assistant_start(model="fake"), assistant_done(AssistantMessage(content="one"))],
            [assistant_start(model="fake"), assistant_done(AssistantMessage(content="two"))],
        ]
    )
    session = await _session(tmp_path, provider)
    apis: list[LoopAPI] = []
    session.extension_runtime._setup_extension(  # noqa: SLF001 - test seam
        LoadedExtension(
            name="probe",
            path=Path("/virtual/probe.py"),
            source_id="extension:test:probe",
            setup_loop=apis.append,
        )
    )
    ending = asyncio.Event()
    leave = asyncio.Event()

    async def hold_the_end(event: object, context: object) -> None:
        del event, context
        if not ending.is_set():
            ending.set()
            await leave.wait()

    apis[0].on("agent_end", hold_the_end)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        await asyncio.wait_for(ending.wait(), timeout=5)
        # The run still counts as running, but it has read its queues for the
        # last time.
        stdin.send({"id": "two", "type": "steer", "message": "and then this"})
        await _wait_for_records(stdout, lambda records: any(r.get("id") == "two" for r in records))
        leave.set()
        records = await _wait_for_records(
            stdout, lambda records: sum(r["type"] == "agent_settled" for r in records) == 2
        )
    finally:
        # Also when the wait above fails: the server reads in a thread, which
        # would otherwise never return.
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    assert {"type": "response", "command": "steer", "success": True, "id": "two"} in records
    assert len(provider.calls) == 2
    assert [message.text for message in provider.calls[1][2]][-1] == "and then this"
    assert session.queued_message_count == 0


@pytest.mark.anyio
async def test_rpc_state_matches_pi_frontend_contract(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO(
        '{"id":"state","type":"get_state"}\n'
        '{"id":"models","type":"get_available_models"}\n'
        '{"id":"cycle","type":"cycle_model"}\n'
        '{"id":"thinking","type":"set_thinking_level","level":"off"}\n'
    )
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    state, models, cycle, thinking = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert set(state["data"]) == {
        "model",
        "thinkingLevel",
        "isStreaming",
        "isCompacting",
        "steeringMode",
        "followUpMode",
        "sessionFile",
        "sessionId",
        "sessionName",
        "autoCompactionEnabled",
        # Tau's own: pi frontends ignore it; set_auto_compaction_threshold sets it.
        "autoCompactionThreshold",
        # Tau's own too; set_reasoning_guard sets them.
        "reasoningGuardEnabled",
        "reasoningBudgetChars",
        # And set_cache_keepalive / set_timed_compaction set these.
        "cacheKeepaliveEnabled",
        "timedCompactionEnabled",
        "messageCount",
        "pendingMessageCount",
    }
    assert state["data"]["model"]["id"] == "fake"
    assert models["data"]["models"][0]["provider"] == "openai"
    assert cycle["data"] is None
    assert thinking == {
        "type": "response",
        "command": "set_thinking_level",
        "success": True,
        "id": "thinking",
    }


@pytest.mark.anyio
async def test_rpc_set_session_name_persists_rename(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title="Old name")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
        )
    )
    stdin = StringIO('{"id":"rename","type":"set_session_name","name":"New name"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    assert json.loads(stdout.getvalue()) == {
        "type": "response",
        "command": "set_session_name",
        "success": True,
        "id": "rename",
    }
    updated = manager.get_session(record.id)
    assert updated is not None
    assert updated.title == "New name"


@pytest.mark.anyio
async def test_rpc_model_shape_uses_catalog_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider_config = OpenAICompatibleProviderConfig(
        name="local",
        base_url="http://localhost:1234/v1",
        models=("vision",),
        default_model="vision",
        model_metadata={
            "vision": ProviderModelMetadata(
                name="Vision Model",
                api="openai-responses",
                reasoning=True,
                input=("text", "image"),
                context_window=131_072,
                max_tokens=32_768,
                cost={"input": 1.0, "output": 2.0},
            )
        },
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="vision",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=ProviderSettings(
                default_provider="local", providers=(provider_config,)
            ),
            runtime_provider_config=provider_config,
        )
    )
    stdin = StringIO('{"id":"state","type":"get_state"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    model = json.loads(stdout.getvalue())["data"]["model"]
    assert model == {
        "id": "vision",
        "name": "Vision Model",
        "api": "openai-responses",
        "provider": "local",
        "baseUrl": "http://localhost:1234/v1",
        "reasoning": True,
        "input": ["text", "image"],
        "contextWindow": 131072,
        "maxTokens": 32768,
        "cost": {"input": 1.0, "output": 2.0, "cacheRead": 0.0, "cacheWrite": 0.0},
    }


@pytest.mark.anyio
async def test_rpc_session_inspection_matches_pi_shapes(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    user = MessageEntry(message=UserMessage(content="question"))
    assistant = MessageEntry(
        parent_id=user.id,
        message=AssistantMessage(
            content="answer",
            model="fake",
            usage=Usage(input=10, output=3, cache_read=20, cache_write=5),
        ),
    )
    model_change = ModelChangeEntry(
        parent_id=assistant.id,
        model="fake-next",
        provider="historical-openai",
    )
    legacy_model_change = ModelChangeEntry(
        parent_id=model_change.id,
        model="legacy-model",
    )
    leaf = LeafEntry(parent_id=legacy_model_change.id, entry_id=legacy_model_change.id)
    await storage.append(user)
    await storage.append(assistant)
    await storage.append(model_change)
    await storage.append(legacy_model_change)
    await storage.append(leaf)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    stdin = StringIO(
        '{"id":"entries","type":"get_entries"}\n'
        '{"id":"tree","type":"get_tree"}\n'
        '{"id":"last","type":"get_last_assistant_text"}\n'
        '{"id":"forks","type":"get_fork_messages"}\n'
        '{"id":"stats","type":"get_session_stats"}\n'
    )
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    entries, tree, last, forks, stats = [
        json.loads(line) for line in stdout.getvalue().splitlines()
    ]
    projected_entries = entries["data"]["entries"]
    assert projected_entries[1]["parentId"] == user.id
    assert projected_entries[2]["type"] == "model_change"
    assert projected_entries[2]["provider"] == "historical-openai"
    assert projected_entries[2]["modelId"] == "fake-next"
    assert projected_entries[3]["provider"] == "openai"
    assert projected_entries[3]["modelId"] == "legacy-model"
    assert all(entry["type"] != "leaf" for entry in projected_entries)
    tree_root = tree["data"]["tree"][0]
    assert tree_root["children"][0]["entry"]["id"] == assistant.id
    assert tree_root["children"][0]["children"][0]["entry"]["type"] == "model_change"
    assert last["data"] == {"text": "answer"}
    assert forks["data"] == {"messages": [{"entryId": user.id, "text": "question"}]}
    assert stats["data"]["tokens"] == {
        "input": 10,
        "output": 3,
        "cacheRead": 20,
        "cacheWrite": 5,
        "total": 38,
    }
    assert stats["data"]["cost"] == 0.0
    assert isinstance(stats["data"]["cost"], float)


@pytest.mark.anyio
async def test_rpc_projects_custom_message_entry_with_pi_wire_names(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    entry = CustomMessageEntry(
        id="custom",
        timestamp=1,
        custom_type="extension:status",
        content="working",
        display=False,
        details={"job": 7},
    )
    await storage.append(entry)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    stdin = StringIO('{"id":"entries","type":"get_entries"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    projected = json.loads(stdout.getvalue())["data"]["entries"][0]
    assert projected == {
        "type": "custom_message",
        "id": "custom",
        "parentId": None,
        "timestamp": "1970-01-01T00:00:01Z",
        "customType": "extension:status",
        "content": "working",
        "details": {"job": 7},
        "display": False,
    }
    assert "custom_type" not in projected


@pytest.mark.anyio
async def test_rpc_compaction_returns_canonical_summary_and_boundary(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    parent_id: str | None = None
    original_ids: list[str] = []
    for index in range(6):
        user = MessageEntry(
            parent_id=parent_id,
            message=UserMessage(content=f"question-{index}-" + "x" * 8_000),
        )
        assistant = MessageEntry(
            parent_id=user.id,
            message=AssistantMessage(content="y" * 8_000, model="fake"),
        )
        await storage.append(user)
        await storage.append(assistant)
        original_ids.extend((user.id, assistant.id))
        parent_id = assistant.id
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    AssistantMessage(
                        content="real summary",
                        model="fake",
                        usage=Usage(input=800, output=40, cache_read=200),
                    )
                ),
            ]
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    stdin = StringIO('{"id":"compact","type":"compact"}\n{"id":"entries","type":"get_entries"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    response, entries_response = [json.loads(line) for line in stdout.getvalue().splitlines()]
    compaction = next(entry for entry in await storage.read_all() if entry.type == "compaction")
    boundary = response["data"]["firstKeptEntryId"]
    # The code-built index of the compacted entries comes first.
    assert response["data"]["summary"].startswith(COMPACTION_INDEX_HEADING)
    assert response["data"]["summary"].endswith("\n\nreal summary")
    assert boundary in original_ids
    assert compaction.replaces_entry_ids == []
    assert boundary != compaction.id
    assert compaction.first_kept_entry_id == boundary
    assert compaction.tokens_before == response["data"]["tokensBefore"]
    projected = next(
        entry for entry in entries_response["data"]["entries"] if entry["type"] == "compaction"
    )
    assert projected["usage"]["input"] == 800
    assert projected["usage"]["cacheRead"] == 200
    assert projected["usage"]["output"] == 40

    entries_stdout = StringIO()
    await RpcServer(
        session,
        stdin=StringIO('{"id":"entries","type":"get_entries"}\n'),
        stdout=entries_stdout,
    ).run()
    projected = json.loads(entries_stdout.getvalue())["data"]["entries"][-1]
    assert projected["firstKeptEntryId"] == boundary
    assert projected["details"] == {}
    assert "replacesEntryIds" not in json.dumps(projected)
    assert "tauReplacedEntryIds" not in json.dumps(projected)


@pytest.mark.anyio
async def test_rpc_projects_legacy_compaction_without_id_list_bridge(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(MessageEntry(id="user", message=UserMessage(content="hi")))
    await storage.append(
        CompactionEntry(
            id="compact",
            parent_id="user",
            summary="legacy",
            replaces_entry_ids=["user"],
        )
    )
    session = await _session(tmp_path, FakeProvider([]))
    stdout = StringIO()

    await RpcServer(
        session,
        stdin=StringIO('{"id":"entries","type":"get_entries"}\n'),
        stdout=stdout,
    ).run()

    projected = json.loads(stdout.getvalue())["data"]["entries"][-1]
    assert projected["type"] == "custom"
    assert projected["customType"] == "tau.compaction"
    assert projected["data"] == {"summary": "legacy"}


@pytest.mark.anyio
async def test_rpc_auto_compaction_control_updates_pi_state(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO(
        '{"id":"set","type":"set_auto_compaction","enabled":false}\n'
        '{"id":"state","type":"get_state"}\n'
    )
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    changed, state = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert changed["success"] is True
    assert state["data"]["autoCompactionEnabled"] is False


@pytest.mark.anyio
async def test_rpc_direct_bash_matches_pi_result_shape(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO('{"id":"bash","type":"bash","command":"printf ok"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    response = json.loads(stdout.getvalue())
    assert response["data"] == {
        "output": "ok",
        "exitCode": 0,
        "cancelled": False,
        "truncated": False,
    }


@pytest.mark.anyio
async def test_rpc_reports_bad_records_and_continues(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO('not-json\n{"id":2,"type":"get_state"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    records = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert records[0]["success"] is False
    assert records[0]["command"] == "parse"
    assert records[1]["id"] == 2
    assert records[1]["success"] is True
    assert records[1]["data"]["model"]["id"] == "fake"
    assert records[1]["data"]["model"]["provider"] == "openai"


class _HeldProvider:
    """Answers with one message, waiting after its start until it is let go."""

    def __init__(self) -> None:
        self.held = asyncio.Event()
        self.go = asyncio.Event()

    async def stream_response(self, **kwargs: object) -> AsyncIterator[object]:
        del kwargs
        yield assistant_start(model="fake")
        self.held.set()
        await self.go.wait()
        yield text_delta("late")
        yield assistant_done(AssistantMessage(content="late", model="fake"))


@pytest.mark.anyio
async def test_rpc_writes_a_run_to_its_end_when_stdin_closes_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _HeldProvider()
    session = await _session(tmp_path, provider)  # type: ignore[arg-type]
    cancel = session.cancel

    def cancel_then_let_go() -> None:
        cancel()
        provider.go.set()

    monkeypatch.setattr(session, "cancel", cancel_then_let_go)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "s", "type": "get_state"})
        for bad in ("not json", [1], {"id": "x"}):
            stdin.send(bad)  # type: ignore[arg-type]
        stdin.send({"id": "p", "type": "prompt", "message": "hi"})
        await asyncio.wait_for(provider.held.wait(), timeout=5)
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    records = [json.loads(line) for line in stdout.getvalue().split("\n") if line]
    # What the server wrote for this script before its reader and its
    # dispatcher were two tasks: the end of input cancels the run, and the run
    # is written out to its last event.
    assert [
        record["type"]
        if record["type"] != "response"
        else f"{record['command']}:{record['success']}"
        for record in records
    ] == [
        "get_state:True",
        "parse:False",
        "parse:False",
        "parse:False",
        "prompt:True",
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "message_start",
        "message_update",
        "message_end",
        "turn_end",
        "agent_end",
        "agent_settled",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("depth", [1, 400, 5000])
@pytest.mark.parametrize("brackets", ["[]", "{}"])
async def test_rpc_refuses_an_id_it_could_not_echo(
    tmp_path: Path, depth: int, brackets: str
) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    opening = "[" * depth if brackets == "[]" else '{"a":' * depth + "1"
    closing = ("]" if brackets == "[]" else "}") * depth
    stdin = StringIO(
        '{"type":"get_state","id":' + opening + closing + '}\n{"type":"get_state","id":"after"}\n'
    )
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    refused, served = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert (refused["command"], refused["success"]) == ("parse", False)
    assert "id" not in refused
    assert (served["id"], served["success"]) == ("after", True)


@pytest.mark.anyio
async def test_rpc_echoes_no_id_that_is_not_strict_json_or_utf8(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO(
        '{"id":1e999,"type":"get_state"}\n'
        '{"id":"half \\ud800 pair","type":"get_state"}\n'
        '{"id":-1e999,"type":"nope"}\n'
    )
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    def refuse(constant: str) -> object:
        raise AssertionError(f"{constant} is not JSON")

    lines = stdout.getvalue().encode("utf-8").decode("utf-8").splitlines()
    records = [json.loads(line, parse_constant=refuse) for line in lines]
    assert [record["id"] for record in records] == [None, "half ? pair", None]
    assert [record["success"] for record in records] == [True, True, False]


@pytest.mark.anyio
@pytest.mark.parametrize("command", ["providers", "sessions", "setup", "export", "update"])
def test_rpc_mode_never_dispatches_utility_commands(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    called: list[str] = []
    monkeypatch.setattr(cli_module, "providers_command", lambda: called.append("providers"))
    monkeypatch.setattr(
        cli_module, "render_session_list", lambda records: called.append("sessions")
    )
    monkeypatch.setattr(cli_module, "setup_command", lambda **kwargs: called.append("setup"))
    monkeypatch.setattr(cli_module, "_run_export_cli", lambda args: called.append("export"))
    monkeypatch.setattr(cli_module, "update_command", lambda: called.append("update"))

    result = CliRunner().invoke(cli_module.app, ["--mode", "rpc", command])

    assert result.exit_code == 2
    assert called == []


def test_cli_routes_rpc_mode_without_a_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    async def fake_run(*args: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(cli_module, "run_openai_rpc_mode", fake_run)

    result = CliRunner().invoke(cli_module.app, ["--mode", "rpc"])

    assert result.exit_code == 0
    assert called is True


class _PreflightFailureSession:
    model = "before"
    provider_name = "provider-before"
    thinking_level = "off"
    available_thinking_levels = ("off",)
    available_model_choices: tuple[object, ...] = ()
    messages: tuple[object, ...] = ()
    session_id = None
    auto_compact_token_threshold = None
    session_stats = SimpleNamespace()
    command_registry = SimpleNamespace(list_commands=lambda: ())
    state = SimpleNamespace(active_leaf_id=None)

    async def emit_pending_session_start(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def cancel(self) -> None:
        return None

    def prompt(
        self, content: str, *, streaming_behavior: str | None = None
    ) -> AsyncIterator[object]:
        del content, streaming_behavior

        async def fail() -> AsyncIterator[object]:
            raise ValueError("preflight rejected")
            yield

        return fail()

    def set_model_choice(self, choice: ModelChoice) -> None:
        raise ValueError(f"Model is not available: {choice.provider_name}:{choice.model}")


@pytest.mark.anyio
async def test_rpc_preflight_failure_returns_one_correlated_failure() -> None:
    session = _PreflightFailureSession()
    stdin = StringIO('{"id":"bad","type":"prompt","message":"hi"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()  # type: ignore[arg-type]

    records = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert records == [
        {
            "type": "response",
            "command": "prompt",
            "success": False,
            "error": "preflight rejected",
            "id": "bad",
        }
    ]


@pytest.mark.anyio
async def test_rpc_failed_model_change_does_not_mutate_session() -> None:
    session = _PreflightFailureSession()
    stdin = StringIO('{"id":"model","type":"set_model","provider":"other","modelId":"missing"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()  # type: ignore[arg-type]

    record = json.loads(stdout.getvalue())
    assert record["success"] is False
    assert session.provider_name == "provider-before"
    assert session.model == "before"


@pytest.mark.anyio
async def test_rpc_splits_only_on_lf_and_accepts_crlf(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    separator = chr(0x2028)
    stdin = StringIO(f'{{"id":"a{separator}b","type":"get_state"}}\r\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    record = json.loads(stdout.getvalue())
    assert record["success"] is True
    assert record["id"] == "a\u2028b"


def _probe_api(session: CodingSession) -> LoopAPI:
    apis: list[LoopAPI] = []
    session.extension_runtime._setup_extension(  # noqa: SLF001 - test seam
        LoadedExtension(
            name="probe",
            path=Path("/virtual/probe.py"),
            source_id="extension:test:probe",
            setup_loop=apis.append,
        )
    )
    return apis[0]


@pytest.mark.anyio
async def test_rpc_client_answers_an_extension_confirm(tmp_path: Path) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(AssistantMessage(content="done"))]]
    )
    session = await _session(tmp_path, provider)
    answers: list[object] = []

    async def ask_first(event: object, context: object) -> None:
        del event
        # Asked while the `prompt` command is still being dispatched: the
        # answer must not wait in line behind that command.
        context.ui.notify("about to ask", "warning")  # type: ignore[attr-defined]
        answers.append(await context.ui.confirm("Run it?", "This starts a turn."))  # type: ignore[attr-defined]

    _probe_api(session).on("input", ask_first)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        records = await _wait_for_records(
            stdout, lambda records: any(r.get("method") == "confirm" for r in records)
        )
        notify, request = records
        assert notify == {
            "type": "extension_ui_request",
            "id": notify["id"],
            "method": "notify",
            "message": "about to ask",
            "notifyType": "warning",
        }
        assert request == {
            "type": "extension_ui_request",
            "id": request["id"],
            "method": "confirm",
            "title": "Run it?",
            "message": "This starts a turn.",
        }
        stdin.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        records = await _wait_for_records(
            stdout, lambda records: any(r["type"] == "agent_settled" for r in records)
        )
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    assert answers == [True]
    # The answer itself gets no response record, as in Pi.
    assert [r for r in records if r["type"] == "response"] == [
        {"type": "response", "command": "prompt", "success": True, "id": "one"}
    ]


@pytest.mark.anyio
async def test_rpc_abort_breaks_a_dialog_the_prompt_is_waiting_on(tmp_path: Path) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(AssistantMessage(content="done"))]]
    )
    session = await _session(tmp_path, provider)
    answers: list[object] = []

    async def ask_first(event: object, context: object) -> None:
        del event
        answers.append(await context.ui.confirm("Run it?", ""))  # type: ignore[attr-defined]

    _probe_api(session).on("input", ask_first)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        await _wait_for_records(
            stdout, lambda records: any(r.get("method") == "confirm" for r in records)
        )
        # The dispatcher is inside `prompt`, which waits for the answer.
        stdin.send({"id": "two", "type": "abort"})
        stdin.send({"id": "three", "type": "get_state"})
        records = await _wait_for_records(
            stdout, lambda records: any(r.get("id") == "three" for r in records)
        )
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    assert answers == [False]
    responses = [(r["id"], r["success"]) for r in records if r["type"] == "response"]
    assert responses == [("one", True), ("two", True), ("three", True)]


@pytest.mark.anyio
async def test_rpc_abort_breaks_a_dialog_a_run_is_waiting_on(tmp_path: Path) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(AssistantMessage(content="done"))]]
    )
    session = await _session(tmp_path, provider)
    answers: list[object] = []

    async def ask_last(event: object, context: object) -> None:
        del event
        answers.append(await context.ui.select("Then what?", ["stop", "go on"]))  # type: ignore[attr-defined]

    _probe_api(session).on("agent_end", ask_last)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        await _wait_for_records(
            stdout, lambda records: any(r.get("method") == "select" for r in records)
        )
        stdin.send({"id": "two", "type": "abort"})
        # The run ends, which it could not while the dialog was open.
        records = await _wait_for_records(
            stdout, lambda records: any(r["type"] == "agent_settled" for r in records)
        )
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    assert answers == [None]
    assert {"type": "response", "command": "abort", "success": True, "id": "two"} in records


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line",
    [
        "[" * 200_000,
        '{"type":"get_state","id":' + "9" * 5000 + "}",
        '{"type":"get_state","id":NaN}',
        '{"type":"get_state","id":-Infinity}',
    ],
    ids=["nested", "digits", "nan", "infinity"],
)
async def test_rpc_survives_a_line_the_parser_chokes_on(tmp_path: Path, line: str) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    stdin = StringIO(line + '\n{"id":"after","type":"get_state"}\n')
    stdout = StringIO()

    await RpcServer(session, stdin=stdin, stdout=stdout).run()

    first, second = (json.loads(line) for line in stdout.getvalue().splitlines())
    assert (first["command"], first["success"]) == ("parse", False)
    assert first["error"].startswith("Failed to parse command: ")
    assert (second["id"], second["success"]) == ("after", True)


@pytest.mark.anyio
async def test_rpc_stops_reading_while_too_many_commands_wait(tmp_path: Path) -> None:
    session = await _session(tmp_path, FakeProvider([]))
    entered = asyncio.Event()
    leave = asyncio.Event()

    async def hold(event: object, context: object) -> None:
        del event, context
        entered.set()
        await leave.wait()

    _probe_api(session).on("input", hold)
    read = 0

    class _Counting(_ScriptedStdin):
        def readline(self) -> str:
            nonlocal read
            line = super().readline()
            read += 1
            return line

    stdin = _Counting()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "held", "type": "prompt", "message": "hi"})
        await asyncio.wait_for(entered.wait(), timeout=5)
        for number in range(200):
            stdin.send({"id": number, "type": "get_state"})
        for _ in range(20):
            await asyncio.sleep(0.01)
        # The one being carried out, those that wait, and the one in hand.
        assert read == 1 + 64 + 1
        leave.set()
        records = await _wait_for_records(
            stdout, lambda records: any(r.get("id") == 199 for r in records)
        )
    finally:
        leave.set()
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    assert [r["id"] for r in records if r.get("command") == "get_state"] == list(range(200))


@pytest.mark.anyio
async def test_rpc_refuses_a_malformed_answer_and_takes_the_next_one(tmp_path: Path) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(AssistantMessage(content="done"))]]
    )
    session = await _session(tmp_path, provider)
    answers: list[object] = []

    async def ask_first(event: object, context: object) -> None:
        del event
        answers.append(await context.ui.select("Which?", ["one", "two"]))  # type: ignore[attr-defined]

    _probe_api(session).on("input", ask_first)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        records = await _wait_for_records(
            stdout, lambda records: any(r.get("method") == "select" for r in records)
        )
        dialog = next(r["id"] for r in records if r.get("method") == "select")
        for wrong in ({"value": "three"}, {"value": 2}, {"confirmed": True}, {}):
            stdin.send({"type": "extension_ui_response", "id": dialog, **wrong})
        records = await _wait_for_records(
            stdout,
            lambda records: sum(r.get("command") == "extension_ui_response" for r in records) == 4,
        )
        assert answers == []
        stdin.send({"type": "extension_ui_response", "id": dialog, "value": "two"})
        await _wait_for_records(
            stdout, lambda records: any(r["type"] == "agent_settled" for r in records)
        )
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    refused = [r for r in records if r.get("command") == "extension_ui_response"]
    assert [(r["success"], r["id"]) for r in refused] == [(False, dialog)] * 4
    assert refused[0]["error"] == "value is not one of the options"
    assert answers == ["two"]


@pytest.mark.anyio
async def test_rpc_dialog_resolves_as_cancelled_when_stdin_closes(tmp_path: Path) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(AssistantMessage(content="done"))]]
    )
    session = await _session(tmp_path, provider)
    answers: list[object] = []

    async def ask(event: object, context: object) -> None:
        del event
        answers.append(await context.ui.select("Pick", ["a", "b"]))  # type: ignore[attr-defined]
        answers.append(await context.ui.confirm("Sure?", ""))  # type: ignore[attr-defined]

    _probe_api(session).on("input", ask)
    stdin = _ScriptedStdin()
    stdout = StringIO()
    server = asyncio.create_task(RpcServer(session, stdin=stdin, stdout=stdout).run())  # type: ignore[arg-type]

    try:
        stdin.send({"id": "one", "type": "prompt", "message": "hi"})
        await _wait_for_records(
            stdout, lambda records: any(r.get("method") == "select" for r in records)
        )
    finally:
        stdin.send(None)
        await asyncio.wait_for(server, timeout=5)

    # The first was waiting and is cancelled; the second is never sent.
    assert answers == [None, False]
    records = [json.loads(line) for line in stdout.getvalue().split("\n") if line]
    assert [r["method"] for r in records if r["type"] == "extension_ui_request"] == ["select"]
