import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import pytest
from PIL import Image

from conftest import isolate_home
from model_default_helpers import model_default_session
from pi_event_helpers import assistant_done, assistant_error, assistant_start
from tau_agent import (
    AgentMessage,
    AgentTool,
    AgentToolResult,
    AssistantMessage,
    CustomMessage,
    ImageContent,
    MessageEndEvent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from tau_agent.events import MessageStartEvent, TurnEndEvent
from tau_agent.harness import SimpleCancellationToken
from tau_agent.messages import AssistantMessageDiagnostic, assistant_content
from tau_agent.provider_events import AssistantErrorEvent
from tau_agent.session import (
    CompactionEntry,
    CustomEntry,
    CustomMessageEntry,
    JsonlSessionStorage,
    LabelEntry,
    LeafEntry,
    MessageEntry,
    ModelChangeEntry,
    SessionEntry,
    SessionInfoEntry,
    ThinkingLevelChangeEntry,
)
from tau_agent.session.jsonl import entry_to_json_line
from tau_ai import (
    CancellationToken,
    FakeProvider,
    ModelProvider,
    RuntimeModel,
    RuntimeModelCatalog,
    RuntimeModelLimits,
)
from tau_ai.events import AssistantMessageEvent
from tau_coding import (
    CodingSession,
    CodingSessionConfig,
    FileCredentialStore,
    ModelChoice,
    OAuthCredential,
    OpenAICodexProviderConfig,
    OpenAICompatibleProviderConfig,
    ProviderConfigError,
    ProviderSettings,
    ResourceError,
    ScopedModelConfig,
    SessionManager,
    SessionTreeBranchResult,
    TauPaths,
    TauResourcePaths,
    load_provider_settings,
    save_provider_settings,
)
from tau_coding import provider_config as provider_config_module
from tau_coding import session as coding_session_module
from tau_coding.codex_model_store import cached_codex_model_catalog, save_codex_model_catalog
from tau_coding.context_window import (
    DEFAULT_AUTO_COMPACT_TOKEN_CAP,
    auto_compaction_threshold_for_context_window,
    estimate_context_tokens,
)
from tau_coding.events import (
    AgentSettledEvent,
    PromptCacheMissEvent,
    QueueUpdateEvent,
    SessionInfoChangedEvent,
)
from tau_coding.extensions import (
    DynamicProvider,
    OpenAICompatibleTransport,
    ProviderModel,
)
from tau_coding.extensions.runtime import InputHookOutcome
from tau_coding.local_session_client import LocalSessionClient
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.provider_config import ProviderModelMetadata, provider_thinking_levels
from tau_coding.session import (
    SESSION_NAME_REQUEST,
    QueuePromptResult,
    _ordered_tree_entries,
    _tree_branch_indents,
    is_context_overflow_error,
    is_retryable_huggingface_route_error,
    parse_terminal_command,
    stated_context_window,
)
from tau_coding.session_recall import split_compaction_index
from tau_coding.thinking import ThinkingLevel
from tau_exec.line_anchors import strip_row_prefixes


async def _collect_session_events(session_stream: object) -> list[object]:
    return [event async for event in session_stream]  # type: ignore[attr-defined]


def _record_extension_events(
    session: CodingSession,
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    events: list[object] = []
    emit_event = session.extension_runtime.emit_event

    async def record(event: object) -> None:
        events.append(event)
        await emit_event(event)

    monkeypatch.setattr(session.extension_runtime, "emit_event", record)
    return events


def _assert_messages(actual: object, expected: object) -> None:
    def dump(message: object) -> object:
        model_dump = getattr(message, "model_dump", None)
        if callable(model_dump):
            return model_dump(exclude={"timestamp", "timing"})
        return message

    assert [dump(message) for message in actual] == [dump(message) for message in expected]  # type: ignore[union-attr]


def _config(
    tmp_path: Path, provider: ModelProvider, storage: JsonlSessionStorage
) -> CodingSessionConfig:
    return CodingSessionConfig(
        provider=provider,
        model="fake",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
    )


def _provider_http_error(
    status_code: int,
    message: str = "Rate limit exceeded",
) -> AssistantErrorEvent:
    return AssistantErrorEvent(
        reason="error",
        error=AssistantMessage(
            stop_reason="error",
            error_message=message,
            diagnostics=[
                AssistantMessageDiagnostic(
                    type="provider_error",
                    details={"status_code": status_code},
                )
            ],
        ),
    )


def _model_summary(summary: str) -> str:
    """A stored compaction summary without the index code puts before it."""
    return split_compaction_index(summary)[1]


def _sent_summary(text: str) -> str:
    """A replayed summary message without its index."""
    prefix = "Previous conversation summary:\n"
    return prefix + _model_summary(text.removeprefix(prefix))


class SwitchableFakeProvider:
    def __init__(self, config: object) -> None:
        self.config = config
        self.closed = False
        self.close_calls = 0

    async def aclose(self) -> None:
        self.closed = True
        self.close_calls += 1


class ClosableFakeProvider(FakeProvider):
    async def aclose(self) -> None:
        pass


class HeaderObservingFakeProvider(FakeProvider):
    def __init__(
        self,
        scripts: list[list[AssistantMessageEvent]],
        observer: object | None,
        route: str,
    ) -> None:
        super().__init__(scripts)
        self._observer = observer
        self._route = route

    def set_response_headers_observer(self, observer: object | None) -> None:
        self._observer = observer

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        source = super().stream_response(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            signal=signal,
            session_id=session_id,
        )

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            if callable(self._observer):
                self._observer({"x-inference-provider": self._route})
            async for event in source:
                yield event

        return iterator()

    async def aclose(self) -> None:
        return None


class ModelLimitsFakeProvider(FakeProvider):
    def __init__(
        self,
        scripts: list[list[AssistantMessageEvent]],
        *,
        limits: RuntimeModelLimits | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(scripts)
        self.limits = limits
        self.error = error
        self.discovery_calls: list[str] = []

    async def discover_model_limits(self, model: str) -> RuntimeModelLimits | None:
        self.discovery_calls.append(model)
        if self.error is not None:
            raise self.error
        return self.limits


class ModelCatalogFakeProvider(ModelLimitsFakeProvider):
    def __init__(
        self,
        scripts: list[list[AssistantMessageEvent]],
        *,
        catalog: RuntimeModelCatalog,
        limits: RuntimeModelLimits | None = None,
    ) -> None:
        super().__init__(scripts, limits=limits)
        self.catalog = catalog
        self.catalog_calls = 0
        self.closed = False

    async def discover_models(self) -> RuntimeModelCatalog:
        self.catalog_calls += 1
        return self.catalog

    async def aclose(self) -> None:
        self.closed = True


class RaisingProvider:
    def __init__(self, fail_on_call: int = 1) -> None:
        self.fail_on_call = fail_on_call
        self.call_count = 0

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del model, system, messages, tools, signal, session_id
        self.call_count += 1
        should_fail = self.call_count == self.fail_on_call

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            if should_fail:
                raise RuntimeError("provider exploded")
            yield assistant_start(model="fake")
            yield assistant_done(message=AssistantMessage(content="Generated title"))

        return iterator()


class WaitingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[AgentMessage]] = []
        self.call_count = 0

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del model, system, tools, signal, session_id
        call_index = self.call_count
        self.call_count += 1
        self.calls.append(list(messages))

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            if call_index == 0:
                yield assistant_start(model="fake")
                self.started.set()
                await self.release.wait()
                yield assistant_done(message=AssistantMessage(content="First"))
                return
            yield assistant_start(model="fake")
            yield assistant_done(message=AssistantMessage(content="Second"))

        return iterator()


class CancellableWaitingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[AgentMessage]] = []

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del model, system, tools, session_id
        self.calls.append(list(messages))

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            yield assistant_start(model="fake")
            self.started.set()
            while not self.release.is_set():
                if signal is not None and signal.is_cancelled():
                    return
                await asyncio.sleep(0)
            yield assistant_done(message=AssistantMessage(content="Finished"))

        return iterator()


@pytest.mark.anyio
async def test_load_empty_session_defers_transcript_file(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")

    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    entries = await storage.read_all()
    assert entries == []
    assert not storage.path.exists()
    assert session.messages == ()
    assert session.state.model == "fake"
    assert session.thinking_level == "medium"
    assert session.available_thinking_levels == (
        "off",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert session.cwd == tmp_path
    assert session.model == "fake"
    assert [tool.name for tool in session.tools] == ["read", "write", "edit", "bash", "history"]


@pytest.mark.anyio
async def test_session_export_defaults_to_cwd(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / ".tau" / "sessions" / "session-1.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    await storage.append(MessageEntry(id="root", message=UserMessage(content="Export me")))

    output_path = await session.export()

    assert output_path == tmp_path / "session-1.html"
    html = output_path.read_text(encoding="utf-8")
    assert "Export me" in html
    assert str(storage.path) in html
    assert '<details class="system-prompt">' in html
    assert "You are Tau." in html


@pytest.mark.anyio
async def test_session_export_writes_jsonl_to_destination_directory(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / ".tau" / "sessions" / "session-1.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    await storage.append(MessageEntry(id="root", message=UserMessage(content="Export me")))

    output_path = await session.export(Path("exports"), format="jsonl")

    assert output_path == tmp_path / "exports" / "session-1.jsonl"
    jsonl = output_path.read_text(encoding="utf-8")
    assert "Export me" in jsonl
    assert "You are Tau." not in jsonl
    assert "system_prompt" not in jsonl


@pytest.mark.anyio
async def test_a_provider_exception_ends_the_prompt_as_an_error_and_is_logged(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=RaisingProvider(),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="fake-provider",
            session_id="session-1",
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    await _collect_session_events(session.prompt("Hello"))

    reply = session.messages[-1]
    assert isinstance(reply, AssistantMessage)
    assert reply.stop_reason == "error"
    assert "provider exploded" in (reply.error_message or "")
    log_path = tau_paths.agent_calls_log_path
    assert session.last_diagnostic_log_path == log_path
    entry = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["kind"] == "assistant_error"
    assert entry["provider_name"] == "fake-provider"
    assert entry["model"] == "fake"
    assert entry["session_id"] == "session-1"
    assert entry["cwd"] == str(tmp_path)
    exception = entry["error"]["exception"]
    assert exception["type"] == "RuntimeError"
    assert exception["message"] == "provider exploded"
    assert "in iterator" in exception["traceback"]
    assert "Hello" not in log_path.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_prompt_logs_error_event_diagnostic_data(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    provider = FakeProvider(
        [
            [
                assistant_error(
                    message="provider failed",
                    data={"status_code": 400, "body": "bad request"},
                )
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
            provider_name="fake-provider",
            session_id="session-1",
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    await _collect_session_events(session.prompt("Hello"))

    assert provider.session_ids == ["session-1"]
    log_path = tau_paths.agent_calls_log_path
    assert session.last_diagnostic_log_path == log_path
    entry = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["kind"] == "assistant_error"
    assert entry["error"] == {
        "message": "provider failed",
        "stop_reason": "error",
    }
    assert "Hello" not in log_path.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_prompt_logs_safe_provider_stream_error_details(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    error = AssistantMessage(
        stop_reason="error",
        error_message="Our servers are currently overloaded. Please try again later.",
        diagnostics=[
            AssistantMessageDiagnostic(
                type="provider_error",
                details={
                    "event": {
                        "type": "error",
                        "error": {
                            "type": "service_unavailable_error",
                            "code": "server_is_overloaded",
                            "message": "Our servers are currently overloaded. "
                            "Please try again later.",
                            "param": None,
                        },
                        "sequence_number": 2,
                    }
                },
            )
        ],
    )
    provider = FakeProvider([[AssistantErrorEvent(reason="error", error=error)]])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai-codex",
            session_id="session-1",
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    await _collect_session_events(session.prompt("Hello"))

    log_path = tau_paths.agent_calls_log_path
    entry = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["kind"] == "assistant_error"
    assert entry["error"] == {
        "message": "Our servers are currently overloaded. Please try again later.",
        "stop_reason": "error",
        "provider": {
            "event": {
                "type": "error",
                "sequence_number": 2,
                "error": {
                    "type": "service_unavailable_error",
                    "code": "server_is_overloaded",
                    "message": "Our servers are currently overloaded. Please try again later.",
                },
            }
        },
    }
    assert "Hello" not in log_path.read_text(encoding="utf-8")


class _CountingStorage:
    def __init__(self) -> None:
        self.entries: list[SessionEntry] = []
        self.reads = 0

    async def append(self, entry: SessionEntry) -> None:
        self.entries.append(entry)

    async def read_all(self) -> list[SessionEntry]:
        self.reads += 1
        return list(self.entries)


class _FaultInjectingStorage:
    def __init__(self, phase: str) -> None:
        self.entries: list[SessionEntry] = []
        self.phase = phase
        self.failed = False
        self.failures_remaining = 2 if phase == "message_twice" else 1

    async def append(self, entry: SessionEntry) -> None:
        target = (
            self.phase.startswith("message")
            and isinstance(entry, MessageEntry)
            or self.phase.startswith("custom_message")
            and isinstance(entry, CustomMessageEntry)
        )
        if target and (self.failures_remaining > 0 or self.phase == "message_always"):
            self.failed = True
            self.failures_remaining -= 1
            if self.phase.endswith("after"):
                self.entries.append(entry)
            raise OSError(f"simulated {self.phase} failure")
        self.entries.append(entry)

    async def read_all(self) -> list[SessionEntry]:
        if (
            self.phase == "refresh"
            and not self.failed
            and any(isinstance(entry, MessageEntry) for entry in self.entries)
        ):
            self.failed = True
            raise OSError("simulated refresh failure")
        return list(self.entries)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "phase",
    ["message_before", "message_after", "refresh"],
)
async def test_message_persistence_retry_is_idempotent(tmp_path: Path, phase: str) -> None:
    storage = _FaultInjectingStorage(phase)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    with pytest.raises(OSError, match="simulated"):
        await _collect_session_events(session.prompt("go"))

    messages = [entry for entry in storage.entries if isinstance(entry, MessageEntry)]
    assert len(messages) == 1
    assert messages[0].message.text == "go"
    assert not any(isinstance(entry, LeafEntry) for entry in storage.entries)
    restored = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    _assert_messages(restored.messages, [UserMessage(content="go")])


@pytest.mark.anyio
@pytest.mark.parametrize("queue_method", ["queue_steering_message", "queue_follow_up_message"])
async def test_queued_custom_messages_persist_as_first_class_entries(
    tmp_path: Path, queue_method: str
) -> None:
    provider = FakeProvider(
        [
            [assistant_start(), assistant_done(AssistantMessage(content="first"))],
            [assistant_start(), assistant_done(AssistantMessage(content="second"))],
        ]
    )
    storage = _CountingStorage()
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    queue = getattr(session, queue_method)
    queue("extension context", custom_type="extension:queued", details={"job": 1})

    await _collect_session_events(session.prompt("start"))

    custom_entries = [entry for entry in storage.entries if isinstance(entry, CustomMessageEntry)]
    assert len(custom_entries) == 1
    assert custom_entries[0].custom_type == "extension:queued"
    assert custom_entries[0].details == {"job": 1}
    assert not any(
        isinstance(entry, MessageEntry) and entry.message.role == "custom"
        for entry in storage.entries
    )


@pytest.mark.anyio
async def test_custom_message_persistence_retry_is_idempotent(tmp_path: Path) -> None:
    storage = _FaultInjectingStorage("custom_message_after")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    with pytest.raises(OSError, match="simulated custom_message_after failure"):
        await _collect_session_events(
            session.prompt(
                "hidden context",
                custom_type="extension:context",
                details={"source": "test"},
            )
        )

    entries = [entry for entry in storage.entries if isinstance(entry, CustomMessageEntry)]
    assert len(entries) == 1
    assert entries[0].custom_type == "extension:context"
    await session._flush_pending_message_writes(context=session._diagnostic_context())
    assert len([entry for entry in storage.entries if isinstance(entry, CustomMessageEntry)]) == 1
    assert session.messages[0] == CustomMessage(
        content="hidden context",
        custom_type="extension:context",
        details={"source": "test"},
        timestamp=session.messages[0].timestamp,
    )


@pytest.mark.anyio
async def test_next_prompt_flushes_a_repair_that_failed_twice(tmp_path: Path) -> None:
    storage = _FaultInjectingStorage("message_twice")
    provider = FakeProvider(
        [[assistant_start(), assistant_done(AssistantMessage(content="Recovered."))]]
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

    with pytest.raises(OSError, match="simulated message_twice failure"):
        await _collect_session_events(session.prompt("go"))
    await _collect_session_events(session.prompt("continue"))

    persisted_texts = [
        entry.message.text for entry in storage.entries if isinstance(entry, MessageEntry)
    ]
    assert persisted_texts == ["go", "continue", "Recovered."]
    _model, _system, sent, _tools = provider.calls[-1]
    assert [message.text for message in sent] == ["go", "continue"]


@pytest.mark.anyio
async def test_clean_persist_reads_storage_once_per_message(tmp_path: Path) -> None:
    storage = _CountingStorage()
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider(
                [[assistant_start(), assistant_done(AssistantMessage(content="Hi."))]]
            ),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    reads_before = storage.reads
    await _collect_session_events(session.prompt("go"))

    persisted = [entry for entry in storage.entries if isinstance(entry, MessageEntry)]
    assert len(persisted) == 2
    # One deferred-metadata read plus one state refresh per message. A first
    # attempt must not also read to check ids it just minted.
    assert storage.reads - reads_before == len(persisted) + 1


@pytest.mark.anyio
async def test_reconcile_persistence_failure_is_logged(tmp_path: Path) -> None:
    storage = _FaultInjectingStorage("message_always")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    with pytest.raises(OSError, match="simulated message_always failure"):
        await _collect_session_events(session.prompt("go"))

    assert session.last_diagnostic_log_path is not None
    diagnostics = [
        json.loads(line)
        for line in session.last_diagnostic_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert diagnostics[-1]["phase"] == "session_persistence_reconcile"
    assert diagnostics[-1]["exception"]["message"] == "simulated message_always failure"


def _hang_tool(tool_started: asyncio.Event, release: asyncio.Event) -> AgentTool:
    async def hang(
        tool_call_id: object,
        arguments: object,
        signal: object = None,
        on_update: object = None,
    ) -> AgentToolResult:
        tool_started.set()
        await release.wait()
        return AgentToolResult(content=[TextContent(text="done")])

    return AgentTool(
        name="hang",
        label="Hang",
        description="Block until released.",
        parameters={"type": "object"},
        execute_fn=hang,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("with_tool", [False, True])
async def test_cancel_at_message_end_preserves_completed_message(
    tmp_path: Path, with_tool: bool
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    (tmp_path / "note.txt").write_text("finished", encoding="utf-8")
    call = ToolCall(id="call-1", name="read", arguments={"path": "note.txt"})
    response = AssistantMessage(content=[call] if with_tool else "finished")
    provider = FakeProvider(
        [[assistant_done(response)], [assistant_done(AssistantMessage(content="Next"))]]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    stream = session.prompt("go")
    target = ToolResultMessage if with_tool else AssistantMessage
    try:
        async for event in stream:
            if isinstance(event, MessageEndEvent) and isinstance(event.message, target):
                shown = event.message.text
                assert shown.endswith("finished")
                session.cancel()
                break
        else:
            pytest.fail("Expected a completed message")
    finally:
        await stream.aclose()

    # Do not let load-time repair hide a duplicate interruption or a missing reply.
    durable = [e.message for e in await storage.read_all() if isinstance(e, MessageEntry)]
    assert [m.text for m in durable if isinstance(m, target)] == [shown]
    _assert_messages(session.messages, durable)
    await _collect_session_events(session.prompt("continue"))
    _assert_messages(provider.calls[-1][2], [*durable, UserMessage(content="continue")])
    await session.aclose()


@pytest.mark.anyio
async def test_cancelled_prompt_teardown_persists_interrupted_tool_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Regression: Esc mid-tool-call cancels the consumer, and the synthetic
    # interrupted tool result never reached the session file, leaving a
    # dangling tool_use that providers reject with a 400 on later replays.
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tool_started = asyncio.Event()
    release = asyncio.Event()
    tool_call = ToolCall(id="call-1", name="hang", arguments={})
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content=assistant_content("Running.", [tool_call]),
                        stop_reason="toolUse",
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Recovered.")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            tools=[_hang_tool(tool_started, release)],
        )
    )
    extension_events = _record_extension_events(session, monkeypatch)

    async def consume() -> None:
        async for _event in session.prompt("go"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    # Mirror the TUI interrupt: cancel the session, then the worker, with no
    # await in between.
    session.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    settled = [event for event in extension_events if isinstance(event, AgentSettledEvent)]
    interrupted_result_index = next(
        index
        for index, event in enumerate(extension_events)
        if isinstance(event, MessageEndEvent)
        and isinstance(event.message, ToolResultMessage)
        and event.message.is_error
    )
    assert len(settled) == 1
    assert interrupted_result_index < extension_events.index(settled[0])

    expected_repair = ToolResultMessage(
        tool_call_id="call-1",
        tool_name="hang",
        content=[TextContent(text="Tool call interrupted by user")],
        is_error=True,
    )
    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]
    by_id = {entry.id: entry for entry in message_entries}
    repairs = [entry for entry in message_entries if isinstance(entry.message, ToolResultMessage)]
    assert len(repairs) == 1
    _assert_messages([repairs[0].message], [expected_repair])
    parent = by_id[repairs[0].parent_id]
    assert isinstance(parent.message, AssistantMessage)
    assert parent.message.tool_calls

    _ = await _collect_session_events(session.prompt("continue"))

    _model, _system, sent, _tools = provider.calls[-1]
    call_index = next(
        index
        for index, message in enumerate(sent)
        if isinstance(message, AssistantMessage) and message.tool_calls
    )
    _assert_messages([sent[call_index + 1]], [expected_repair])
    assert sum(isinstance(message, ToolResultMessage) for message in sent) == 1


@pytest.mark.anyio
async def test_completed_prompt_dispatches_and_yields_same_agent_settled_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done.")),
            ]
        ]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    extension_events = _record_extension_events(session, monkeypatch)

    stream_events = await _collect_session_events(session.prompt("go"))

    extension_settled = [
        event for event in extension_events if isinstance(event, AgentSettledEvent)
    ]
    stream_settled = [event for event in stream_events if isinstance(event, AgentSettledEvent)]
    assert len(extension_settled) == 1
    assert len(stream_settled) == 1
    assert extension_settled[0] is stream_settled[0]
    assert isinstance(extension_events[-1], AgentSettledEvent)
    assert isinstance(stream_events[-1], AgentSettledEvent)


@pytest.mark.anyio
async def test_abandoning_settle_hooks_ends_the_run_without_cancelling_its_reader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    done = [
        assistant_start(model="fake"),
        assistant_done(message=AssistantMessage(content="Done.")),
    ]
    provider = FakeProvider([done, done, done])
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    settling = asyncio.Event()
    settled: list[str] = []
    emit_event = session.extension_runtime.emit_event

    async def settle_slowly(event: object) -> None:
        if isinstance(event, AgentSettledEvent):
            settling.set()
            if not settled:
                await asyncio.Event().wait()
            settled.append("settled")
            return
        await emit_event(event)

    monkeypatch.setattr(session.extension_runtime, "emit_event", settle_slowly)

    # Hooks that never return: abandoned, they are cancelled and the run ends.
    reader = asyncio.create_task(_collect_session_events(session.prompt("one")))
    await asyncio.wait_for(settling.wait(), timeout=5)
    session.abandon_settle_hooks()
    events = await asyncio.wait_for(reader, timeout=5)
    assert not any(isinstance(event, AgentSettledEvent) for event in events)
    assert settled == []

    # Abandoned before they start, they are not run.
    settled.append("unblock")
    events = []
    async for event in session.prompt("two"):
        events.append(event)
        if getattr(event, "type", None) == "agent_end":
            session.abandon_settle_hooks()
    assert not any(isinstance(event, AgentSettledEvent) for event in events)
    assert settled == ["unblock"]

    # The next run settles as usual.
    events = await _collect_session_events(session.prompt("three"))
    assert isinstance(events[-1], AgentSettledEvent)
    assert settled == ["unblock", "settled"]


@pytest.mark.anyio
async def test_reader_cancelled_after_abandoning_settle_hooks_is_still_cancelled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Done."))]]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    settling = asyncio.Event()
    abandoned = asyncio.Event()
    emit_event = session.extension_runtime.emit_event

    async def settle_stubbornly(event: object) -> None:
        if not isinstance(event, AgentSettledEvent):
            await emit_event(event)
            return
        settling.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # A hook that does not stop when it is abandoned.
            abandoned.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(session.extension_runtime, "emit_event", settle_stubbornly)

    reader = asyncio.create_task(_collect_session_events(session.prompt("one")))
    await asyncio.wait_for(settling.wait(), timeout=5)
    session.abandon_settle_hooks()
    await asyncio.wait_for(abandoned.wait(), timeout=5)
    assert not reader.done()

    # Cancelling the reader is not another abandon: it must end cancelled, and
    # not carry on as a reader whose hooks were given up.
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(reader, timeout=5)


@pytest.mark.anyio
async def test_cancellation_during_settled_dispatch_does_not_redispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done.")),
            ]
        ]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    extension_events: list[object] = []
    emit_event = session.extension_runtime.emit_event

    async def cancel_during_settled(event: object) -> None:
        extension_events.append(event)
        if isinstance(event, AgentSettledEvent):
            raise asyncio.CancelledError
        await emit_event(event)

    monkeypatch.setattr(session.extension_runtime, "emit_event", cancel_during_settled)

    with pytest.raises(asyncio.CancelledError):
        await _collect_session_events(session.prompt("go"))

    assert sum(isinstance(event, AgentSettledEvent) for event in extension_events) == 1
    assert session.is_running is False


@pytest.mark.anyio
async def test_cancelled_continue_dispatches_agent_settled_after_teardown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = CancellableWaitingProvider()
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    extension_events: list[object] = []
    running_when_settled: list[bool] = []
    emit_event = session.extension_runtime.emit_event

    async def record_extension_event(event: object) -> None:
        extension_events.append(event)
        if isinstance(event, AgentSettledEvent):
            running_when_settled.append(session.is_running)
        await emit_event(event)

    monkeypatch.setattr(session.extension_runtime, "emit_event", record_extension_event)

    async def consume() -> None:
        async for _event in session.continue_():
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(provider.started.wait(), timeout=5)
    session.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert sum(isinstance(event, AgentSettledEvent) for event in extension_events) == 1
    assert isinstance(extension_events[-1], AgentSettledEvent)
    assert running_when_settled == [False]


@pytest.mark.anyio
async def test_handled_input_does_not_dispatch_agent_settled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session = await CodingSession.load(
        _config(tmp_path, FakeProvider([]), JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    extension_events = _record_extension_events(session, monkeypatch)

    async def handle_input(*args: object, **kwargs: object) -> InputHookOutcome:
        del args, kwargs
        return InputHookOutcome(handled=True, text="handled")

    monkeypatch.setattr(session.extension_runtime, "run_input_hooks", handle_input)

    stream_events = await _collect_session_events(session.prompt("do not run"))

    assert stream_events == []
    assert not any(isinstance(event, AgentSettledEvent) for event in extension_events)
    assert session.is_running is False


@pytest.mark.anyio
async def test_load_persists_repair_for_session_with_interrupted_tail_tool_call(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    user_entry = MessageEntry(message=UserMessage(content="Read README.md"))
    await storage.append(user_entry)
    tool_call = ToolCall(id="call-1", name="read", arguments={"path": "README.md"})
    assistant_entry = MessageEntry(
        parent_id=user_entry.id,
        message=AssistantMessage(content=assistant_content("I'll read it.", [tool_call])),
    )
    await storage.append(assistant_entry)
    await storage.append(LeafEntry(parent_id=assistant_entry.id, entry_id=assistant_entry.id))

    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Recovered.")),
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

    expected_repair = ToolResultMessage(
        tool_call_id="call-1",
        tool_name="read",
        content=[TextContent(text="Tool call interrupted by user")],
        is_error=True,
    )
    assert provider.calls == []
    _assert_messages(
        session.messages,
        (
            UserMessage(content="Read README.md"),
            AssistantMessage(content=assistant_content("I'll read it.", [tool_call])),
            expected_repair,
        ),
    )

    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]
    _assert_messages(
        [entry.message for entry in message_entries],
        [
            UserMessage(content="Read README.md"),
            AssistantMessage(content=assistant_content("I'll read it.", [tool_call])),
            expected_repair,
        ],
    )


@pytest.mark.anyio
async def test_load_persists_branch_without_orphaned_tool_result(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    user_entry = MessageEntry(message=UserMessage(content="what remains?"))
    await storage.append(user_entry)
    label_entry = LabelEntry(
        parent_id=user_entry.id,
        target_id=user_entry.id,
        label="before repair",
        timestamp=123,
    )
    await storage.append(label_entry)
    orphan_entry = MessageEntry(
        parent_id=label_entry.id,
        message=ToolResultMessage(
            tool_call_id="call-missing",
            tool_name="bash",
            content="Tool call interrupted by user",
            is_error=True,
        ),
    )
    await storage.append(orphan_entry)
    custom_entry = CustomEntry(
        parent_id=orphan_entry.id,
        namespace="example.state",
        data={"kept": True},
    )
    await storage.append(custom_entry)
    model_entry = ModelChangeEntry(
        parent_id=custom_entry.id,
        model="recovered-model",
    )
    await storage.append(model_entry)
    continued_entry = MessageEntry(
        parent_id=model_entry.id,
        message=UserMessage(content="continue"),
    )
    await storage.append(continued_entry)
    await storage.append(LeafEntry(parent_id=continued_entry.id, entry_id=continued_entry.id))

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    _assert_messages(
        session.messages,
        [UserMessage(content="what remains?"), UserMessage(content="continue")],
    )
    assert session.state.model == "recovered-model"
    assert session.state.labels_by_id == {user_entry.id: "before repair"}
    assert session.state.label_timestamps_by_id == {user_entry.id: 123}
    assert any(
        entry.namespace == "example.state" and entry.data == {"kept": True}
        for entry in session.state.custom_entries
    )
    diagnostics = [
        entry
        for entry in (await storage.read_all())
        if isinstance(entry, CustomEntry) and entry.namespace == "tau.session-history-repair"
    ]
    assert len(diagnostics) == 1
    assert diagnostics[0].data == {
        "version": 1,
        "synthesizedResults": 0,
        "droppedOrphanResults": 1,
        "droppedDuplicateResults": 0,
        "reorderedResults": 0,
    }

    restored = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    _assert_messages(restored.messages, session.messages)
    assert restored.state.labels_by_id == {user_entry.id: "before repair"}
    assert restored.state.label_timestamps_by_id == {user_entry.id: 123}
    diagnostics = [
        entry
        for entry in (await storage.read_all())
        if isinstance(entry, CustomEntry) and entry.namespace == "tau.session-history-repair"
    ]
    assert len(diagnostics) == 1


@pytest.mark.anyio
async def test_load_persists_repair_for_historical_interrupted_tool_call(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    user_entry = MessageEntry(message=UserMessage(content="Read README.md"))
    await storage.append(user_entry)
    tool_call = ToolCall(id="call-1", name="read", arguments={"path": "README.md"})
    assistant_entry = MessageEntry(
        parent_id=user_entry.id,
        message=AssistantMessage(content=assistant_content("I'll read it.", [tool_call])),
    )
    await storage.append(assistant_entry)
    continued_entry = MessageEntry(
        parent_id=assistant_entry.id,
        message=UserMessage(content="continue"),
    )
    await storage.append(continued_entry)
    await storage.append(LeafEntry(parent_id=continued_entry.id, entry_id=continued_entry.id))

    provider = FakeProvider([])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    expected_repair = ToolResultMessage(
        tool_call_id="call-1",
        tool_name="read",
        content=[TextContent(text="Tool call interrupted by user")],
        is_error=True,
    )
    assert provider.calls == []
    _assert_messages(
        session.messages,
        (
            UserMessage(content="Read README.md"),
            AssistantMessage(content=assistant_content("I'll read it.", [tool_call])),
            expected_repair,
            UserMessage(content="continue"),
        ),
    )

    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]
    _assert_messages(
        [entry.message for entry in message_entries[-2:]],
        [
            expected_repair,
            UserMessage(content="continue"),
        ],
    )

    restored = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )
    assert restored.messages == session.messages


@pytest.mark.anyio
async def test_prompt_persists_user_and_assistant_entries_without_leaves(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Hi")),
            ]
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    _events = await _collect_session_events(session.prompt("Hello"))

    entries = await storage.read_all()
    assert storage.path.exists()
    assert isinstance(entries[0], SessionInfoEntry)
    assert entries[0].cwd == str(tmp_path)
    assert entries[1] == ModelChangeEntry(
        id=entries[1].id,
        parent_id=entries[0].id,
        model="fake",
        provider="openai",
        timestamp=entries[1].timestamp,
    )
    assert entries[2] == ThinkingLevelChangeEntry(
        id=entries[2].id,
        parent_id=entries[1].id,
        thinking_level="medium",
        timestamp=entries[2].timestamp,
    )
    message_entries = [entry for entry in entries if entry.type == "message"]
    leaf_entries = [entry for entry in entries if entry.type == "leaf"]
    _assert_messages(
        [entry.message for entry in message_entries],
        [
            UserMessage(content="Hello"),
            AssistantMessage(content="Hi"),
        ],
    )
    assert leaf_entries == []
    assert entries[-1] == message_entries[-1]
    _assert_messages(
        session.messages, (UserMessage(content="Hello"), AssistantMessage(content="Hi"))
    )


@pytest.mark.anyio
async def test_terminal_command_can_persist_output_to_context(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.run_terminal_command("printf hello", add_to_context=True)

    assert result.output == "hello"
    assert result.added_to_context is True
    entries = await storage.read_all()
    messages = [entry.message for entry in entries if isinstance(entry, MessageEntry)]
    assert len(messages) == 1
    assert isinstance(messages[0], UserMessage)
    assert "Terminal command executed by the user." in messages[0].content
    assert "printf hello" in messages[0].content
    assert "hello" in messages[0].content


@pytest.mark.anyio
async def test_terminal_command_can_run_without_context(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.run_terminal_command("printf hidden", add_to_context=False)

    assert result.output == "hidden"
    assert result.added_to_context is False
    entries = await storage.read_all()
    assert not any(isinstance(entry, MessageEntry) for entry in entries)


# The shell_command_prefix feature routes commands through bash only on POSIX
# (see create_bash_tool); on Windows they run under the default shell.
requires_posix_shell = pytest.mark.skipif(
    sys.platform == "win32", reason="shell_command_prefix uses bash only on POSIX"
)


@requires_posix_shell
@pytest.mark.anyio
async def test_terminal_command_uses_configured_shell_command_prefix(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            shell_command_prefix="shopt -s expand_aliases\nalias greet='printf terminal-alias'",
        )
    )

    result = await session.run_terminal_command("greet", add_to_context=False)

    assert result.output == "terminal-alias"
    assert result.added_to_context is False


@requires_posix_shell
@pytest.mark.anyio
async def test_agent_bash_tool_uses_configured_shell_command_prefix(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            shell_command_prefix="shopt -s expand_aliases\nalias greet='printf agent-alias'",
        )
    )
    bash_tool = next(tool for tool in session.tools if tool.name == "bash")

    result = await bash_tool.execute("call-1", {"description": "Testing", "command": "greet"})

    assert result.text == "agent-alias"
    assert isinstance(result.details, dict)
    assert result.details["shell_command_prefix_applied"] is True


def test_parse_terminal_command_prefixes() -> None:
    assert parse_terminal_command("! pwd") is not None
    add_request = parse_terminal_command("! pwd")
    assert add_request is not None
    assert add_request.command == "pwd"
    assert add_request.add_to_context is True
    hidden_request = parse_terminal_command("!! pwd")
    assert hidden_request is not None
    assert hidden_request.command == "pwd"
    assert hidden_request.add_to_context is False
    assert parse_terminal_command("hello") is None


@pytest.mark.anyio
async def test_remove_tools_refuses_while_a_run_is_going_on(tmp_path: Path) -> None:
    # The run keeps the tools it started with, so a removal would not hold.
    provider = WaitingProvider()
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()

    with pytest.raises(RuntimeError, match="while the session is running"):
        session.remove_tools(["bash"])
    assert "bash" in [tool.name for tool in session.tools]

    provider.release.set()
    await task
    assert session.remove_tools(["bash"]) == ("bash",)


@pytest.mark.anyio
async def test_set_tools_enabled_refuses_while_a_run_is_going_on(tmp_path: Path) -> None:
    provider = WaitingProvider()
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()

    with pytest.raises(RuntimeError, match="while the session is running"):
        session.set_tools_enabled(["bash"], False)
    assert "bash" in [tool.name for tool in session.tools]

    provider.release.set()
    await task
    assert session.set_tools_enabled(["bash"], False) == ("bash",)


@pytest.mark.anyio
async def test_set_extensions_enabled_refuses_while_a_run_is_going_on(tmp_path: Path) -> None:
    provider = WaitingProvider()
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()

    # Refused for being busy before the name is even looked at.
    with pytest.raises(RuntimeError, match="while .* is working"):
        session.set_extensions_enabled({"not-installed": False})

    provider.release.set()
    await task
    with pytest.raises(ValueError, match="not-installed"):
        session.set_extensions_enabled({"not-installed": False})


@pytest.mark.anyio
async def test_prompt_queues_steering_while_session_is_running(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    run_events: list[object] = []

    async def run_prompt() -> None:
        async for event in session.prompt("Hello"):
            run_events.append(event)

    task = asyncio.create_task(run_prompt())
    await provider.started.wait()

    with pytest.raises(RuntimeError, match="already running"):
        await _collect_session_events(session.prompt("Dropped overlap"))

    queue_events = await _collect_session_events(
        session.prompt("Queued steering", streaming_behavior="steer")
    )
    entries_before_release = await storage.read_all()

    provider.release.set()
    await task

    assert queue_events == [QueueUpdateEvent(steering=("Queued steering",))]
    before_release_messages = [
        entry.message for entry in entries_before_release if entry.type == "message"
    ]
    _assert_messages(before_release_messages, [UserMessage(content="Hello")])
    assert entries_before_release[-1].type == "message"
    _assert_messages(
        session.messages,
        (
            UserMessage(content="Hello"),
            AssistantMessage(content="First"),
            UserMessage(content="Queued steering"),
            AssistantMessage(content="Second"),
        ),
    )
    assert provider.calls[1] == list(session.messages[:3])
    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]
    leaf_entries = [entry for entry in entries if entry.type == "leaf"]
    assert [entry.message for entry in message_entries] == list(session.messages)
    assert leaf_entries == []
    # The run announces the queue once more, right as it reads the steer, so clients
    # stop showing it as waiting.
    queue_reads = [event for event in run_events if isinstance(event, QueueUpdateEvent)]
    assert queue_reads == [QueueUpdateEvent()]
    read_at = run_events.index(queue_reads[0])
    steer_start = run_events[read_at - 1]
    assert isinstance(steer_start, MessageStartEvent)
    assert isinstance(steer_start.message, UserMessage)
    assert steer_start.message.text == "Queued steering"


@pytest.mark.anyio
async def test_tree_can_branch_from_first_user_message_before_assistant_response(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = CancellableWaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    async def run_prompt() -> None:
        async for _event in session.prompt("Start here"):
            pass

    task = asyncio.create_task(run_prompt())
    await provider.started.wait()

    choices = await session.tree_choices()
    with pytest.raises(RuntimeError, match="Tau is still working"):
        await session.branch_to_entry(choices[0].entry_id)

    session.cancel()
    await task
    result = await session.branch_to_entry(choices[0].entry_id)
    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]

    assert [choice.label for choice in choices] == ["user: Start here"]
    assert result == SessionTreeBranchResult(
        message=f"Branched session before {choices[0].entry_id}.",
        input_prefill="Start here",
    )
    assert session.messages == ()
    assert message_entries[0].message.text == "Start here"
    assert isinstance(message_entries[1].message, AssistantMessage)
    assert message_entries[1].message.stop_reason == "error"
    assert entries[-1] == message_entries[-1]


@pytest.mark.anyio
async def test_tree_choices_label_structured_tool_calls_without_exposing_thinking(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    entry = MessageEntry(
        id="assistant",
        message=AssistantMessage(
            content=[
                ThinkingContent(thinking="Inspect the project before answering."),
                ToolCall(id="call-1", name="read", arguments={"path": "README.md"}),
                ToolCall(
                    id="call-2",
                    name="bash",
                    arguments={"description": "Testing", "command": "git status"},
                ),
            ]
        ),
    )
    await storage.append(entry)
    await storage.append(LeafEntry(entry_id=entry.id))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    choices = await session.tree_choices()

    assert len(choices) == 1
    assert choices[0].label == "tool call: read, bash"
    assert choices[0].is_tool_call is True


@pytest.mark.anyio
async def test_set_label_validates_target_and_tree_choices_resolve_changes(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    target = MessageEntry(id="target", message=UserMessage(content="Remember this"))
    await storage.append(target)
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    with pytest.raises(ValueError, match="Unknown session entry: missing"):
        await session.set_label("missing", "nope")

    first = await session.set_label("target", " first ")
    cleared = await session.set_label("target", "")
    latest = await session.set_label("target", "latest")
    choices = await session.tree_choices()

    assert isinstance(first, LabelEntry)
    assert first.target_id == "target"
    assert first.label == "first"
    assert cleared.label is None
    assert choices[0].bookmark_label == "latest"
    assert choices[0].label_timestamp == latest.timestamp
    assert choices[0].active is True
    assert session.state.labels_by_id == {"target": "latest"}


@pytest.mark.anyio
async def test_tree_choices_handles_deep_session_without_recursion_error(
    tmp_path: Path,
) -> None:
    # A long conversation is a deep root-to-leaf chain of entries. Building the
    # tree picker must not exceed Python's recursion limit. Regression for #277:
    # "/tree" on a long session raised "maximum recursion depth exceeded".
    depth = sys.getrecursionlimit() + 500
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    parent_id: str | None = None
    for index in range(depth):
        entry = MessageEntry(
            id=f"m{index}",
            parent_id=parent_id,
            message=UserMessage(content=f"message {index}"),
        )
        await storage.append(entry)
        parent_id = entry.id
    await storage.append(LeafEntry(parent_id=parent_id, entry_id=parent_id))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    choices = await session.tree_choices()

    assert len(choices) == depth
    assert choices[0].entry_id == "m0"
    assert choices[-1].entry_id == f"m{depth - 1}"


def test_ordered_tree_entries_uses_longest_history_as_main_branch() -> None:
    entries = [
        MessageEntry(id="A", parent_id=None, message=UserMessage(content="A")),
        MessageEntry(id="B", parent_id="A", message=UserMessage(content="B")),
        MessageEntry(id="C", parent_id="B", message=UserMessage(content="C")),
        MessageEntry(id="D", parent_id="B", message=UserMessage(content="D")),
        MessageEntry(id="E", parent_id="B", message=UserMessage(content="E")),
        MessageEntry(id="F", parent_id="E", message=UserMessage(content="F")),
    ]

    ordered = _ordered_tree_entries(entries)
    indents = _tree_branch_indents(entries)

    assert [entry.id for entry in ordered] == ["A", "B", "C", "D", "E", "F"]
    assert indents == {"A": 0, "B": 0, "C": 1, "D": 1, "E": 0, "F": 0}


def test_ordered_tree_entries_terminates_on_parent_cycle() -> None:
    # A malformed parent cycle must terminate (not hang or overflow) and still
    # emit each entry exactly once. Guards the iterative walk's cycle safety.
    entries = [
        MessageEntry(id="a", parent_id="b", message=UserMessage(content="a")),
        MessageEntry(id="b", parent_id="a", message=UserMessage(content="b")),
    ]

    ordered = _ordered_tree_entries(entries)

    assert sorted(entry.id for entry in ordered) == ["a", "b"]
    assert len(ordered) == 2


@pytest.mark.anyio
async def test_branch_to_entry_repairs_orphaned_tool_result(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="start"))
    orphan = MessageEntry(
        id="orphan",
        parent_id=root.id,
        message=ToolResultMessage(tool_call_id="call-missing", tool_name="bash", content="orphan"),
    )
    answer = MessageEntry(
        id="answer",
        parent_id=orphan.id,
        message=AssistantMessage(content="answer"),
    )
    active_tip = ThinkingLevelChangeEntry(
        id="tip",
        parent_id=root.id,
        thinking_level="medium",
    )
    for entry in (
        root,
        orphan,
        answer,
        active_tip,
        LeafEntry(parent_id=root.id, entry_id=root.id),
    ):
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

    result = await session.branch_to_entry(answer.id)

    assert result.message.endswith("and repaired malformed tool history.")
    _assert_messages(
        session.messages,
        [UserMessage(content="start"), AssistantMessage(content="answer")],
    )
    diagnostics = [
        entry
        for entry in (await storage.read_all())
        if isinstance(entry, CustomEntry) and entry.namespace == "tau.session-history-repair"
    ]
    assert len(diagnostics) == 1


@pytest.mark.anyio
async def test_tree_branching_preserves_active_model(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(MessageEntry(id="first", message=UserMessage(content="Earlier")))
    await storage.append(ModelChangeEntry(id="historical-model", parent_id="first", model="old"))
    await storage.append(
        MessageEntry(
            id="assistant",
            parent_id="historical-model",
            message=AssistantMessage(content="Old answer"),
        )
    )
    await storage.append(ModelChangeEntry(id="current-model", parent_id="assistant", model="new"))
    await storage.append(
        MessageEntry(
            id="latest",
            parent_id="current-model",
            message=UserMessage(content="Latest"),
        )
    )
    await storage.append(LeafEntry(entry_id="latest"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.branch_to_entry("assistant")

    assert result == SessionTreeBranchResult(message="Branched session at assistant.")
    assert session.model == "new"
    assert session.state.model == "old"
    _assert_messages(
        session.messages,
        (
            UserMessage(content="Earlier"),
            AssistantMessage(content="Old answer"),
        ),
    )


@pytest.mark.anyio
async def test_context_usage_is_cached_until_session_context_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    calls = 0
    original_estimate = coding_session_module.estimate_context_usage

    def wrapped_estimate(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        return original_estimate(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(coding_session_module, "estimate_context_usage", wrapped_estimate)

    initial_usage = session.context_usage
    cached_usage = session.context_usage

    assert cached_usage is initial_usage
    assert calls == 1


@pytest.mark.anyio
async def test_context_usage_recalculates_after_prompt_and_compaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(coding_session_module, "DEFAULT_COMPACTION_KEEP_RECENT_TOKENS", 1)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(content="Long answer " * 80),
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Short summary")),
            ],
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    initial_usage = session.context_usage

    _events = await _collect_session_events(session.prompt("Explain context accounting."))
    after_prompt_usage = session.context_usage

    assert after_prompt_usage.message_count == 2
    assert after_prompt_usage.total_tokens > initial_usage.total_tokens
    assert session.context_token_estimate == after_prompt_usage.total_tokens

    _message = await session.compact("Context accounting was discussed.")
    after_compaction_usage = session.context_usage

    assert after_compaction_usage is not after_prompt_usage
    assert after_compaction_usage.message_count == 2
    assert after_compaction_usage.total_tokens != after_prompt_usage.total_tokens
    assert session.context_token_estimate == after_compaction_usage.total_tokens


@pytest.mark.anyio
async def test_session_persists_and_replays_thinking_level_changes(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    message = await session.set_thinking_level("high")
    entries = await storage.read_all()
    thinking_entries = [entry for entry in entries if entry.type == "thinking_level_change"]
    leaves = [entry for entry in entries if entry.type == "leaf"]

    restored = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    assert message == "Thinking mode: high"
    assert session.thinking_level == "high"
    assert len(thinking_entries) == 2
    assert thinking_entries[-1].thinking_level == "high"
    assert leaves == []
    assert entries[-1] == thinking_entries[-1]
    assert restored.thinking_level == "high"
    assert restored.state.thinking_level == "high"


@pytest.mark.anyio
async def test_session_cycles_thinking_level(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    message = await session.cycle_thinking_level()

    assert message == "Thinking mode: high"
    assert session.thinking_level == "high"


@pytest.mark.anyio
async def test_session_updates_read_image_behavior_when_model_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("text-only", "vision"),
        default_model="text-only",
        model_metadata={
            "text-only": ProviderModelMetadata(input=("text",)),
            "vision": ProviderModelMetadata(input=("text", "image")),
        },
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="text-only",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
        )
    )
    output = BytesIO()
    Image.new("RGB", (8, 6), "navy").save(output, format="PNG")
    (tmp_path / "image.png").write_bytes(output.getvalue())
    read_tool = next(tool for tool in session.tools if tool.name == "read")

    omitted = await read_tool.execute("call-1", {"path": "image.png"})

    assert "do not infer or describe" in omitted.text
    assert not any(isinstance(block, ImageContent) for block in omitted.content)

    session.set_model("vision")
    attached = await read_tool.execute("call-2", {"path": "image.png"})

    assert any(isinstance(block, ImageContent) for block in attached.content)


@pytest.mark.anyio
async def test_session_uses_active_model_thinking_capabilities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner", "plain"),
        default_model="reasoner",
        thinking_levels=("off", "low", "high"),
        thinking_models=("reasoner",),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
        )
    )

    assert session.available_thinking_levels == ("default", "off", "low", "high")
    assert session.thinking_level == "low"
    assert session.thinking_unavailable_reason is None
    assert await session.set_thinking_level("high") == "Thinking mode: high"

    with pytest.raises(ValueError, match="not available"):
        await session.set_thinking_level("medium")

    session.set_model("plain")

    assert session.available_thinking_levels == ()
    assert session.thinking_unavailable_reason == "openai:plain is not declared in thinking_models"
    with pytest.raises(ValueError, match="openai:plain is not declared in thinking_models"):
        await session.cycle_thinking_level()

    session.set_model("reasoner")

    assert session.available_thinking_levels == ("default", "off", "low", "high")
    assert session.thinking_level == "high"
    assert session.thinking_unavailable_reason is None


@pytest.mark.anyio
async def test_session_warns_when_the_active_model_level_is_never_sent(tmp_path: Path) -> None:
    def provider(**thinking: object) -> OpenAICompatibleProviderConfig:
        return OpenAICompatibleProviderConfig(
            name="local",
            models=("qwen", "plain"),
            default_model="qwen",
            model_metadata={
                "qwen": ProviderModelMetadata(
                    reasoning=True,
                    compat={"thinkingFormat": "qwen-chat-template"},
                ),
                "plain": ProviderModelMetadata(reasoning=False),
            },
            **thinking,  # type: ignore[arg-type]
        )

    async def load(config: OpenAICompatibleProviderConfig, name: str) -> CodingSession:
        return await CodingSession.load(
            CodingSessionConfig(
                provider=FakeProvider([]),
                model="qwen",
                system="You are Tau.",
                storage=JsonlSessionStorage(tmp_path / f"{name}.jsonl"),
                cwd=tmp_path,
                provider_name="local",
                provider_settings=ProviderSettings(providers=(config,)),
            )
        )

    session = await load(provider(), "unset")

    assert session.thinking_config_warning is not None
    assert "enable_thinking: false and the model never thinks" in session.thinking_config_warning
    session.set_model("plain")
    assert session.thinking_config_warning is None

    fixed = await load(
        provider(thinking_levels=("off", "medium"), thinking_parameter="reasoning_effort"),
        "fixed",
    )
    assert fixed.thinking_config_warning is None


@pytest.mark.anyio
async def test_session_reports_dynamic_model_thinking_controls_separately_from_output(
    tmp_path: Path,
) -> None:
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "dynamic-session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=ProviderSettings(),
        )
    )
    runtime = session.extension_runtime
    runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner", reasoning=True),),
            default_model="reasoner",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )

    assert session.available_thinking_levels == ()
    assert session.thinking_unavailable_reason == (
        "local:reasoner does not declare configurable thinking levels"
    )

    runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner", reasoning=True, thinking_levels=("off", "high")),),
            default_model="reasoner",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )
    assert session.available_thinking_levels == ("off", "high")
    assert session.thinking_unavailable_reason is None
    await session.aclose()


@pytest.mark.anyio
async def test_session_persists_thinking_preference_for_new_sessions(tmp_path: Path) -> None:
    tau_paths = TauPaths(home=tmp_path / ".tau")
    provider_config = OpenAICodexProviderConfig(
        thinking_levels=("off", "minimal", "low", "medium", "high", "xhigh"),
        thinking_models=("gpt-5.5",),
        thinking_default="medium",
        thinking_parameter="reasoning.effort",
    )
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(provider_config,),
    )
    storage = JsonlSessionStorage(tmp_path / "codex-session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5.5",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    assert session.thinking_level == "medium"
    assert await session.set_thinking_level("low") == "Thinking mode: low"

    saved = load_provider_settings(tau_paths)
    assert saved.get_provider("openai-codex").thinking_defaults == {"gpt-5.5": "low"}

    new_session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5.5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "new-codex-session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=saved,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    assert new_session.thinking_level == "low"


@pytest.mark.anyio
async def test_resumed_session_history_overrides_saved_thinking_preference(
    tmp_path: Path,
) -> None:
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner",),
        default_model="reasoner",
        thinking_levels=("low", "high"),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
        thinking_defaults={"reasoner": "low"},
    )
    storage = JsonlSessionStorage(tmp_path / "resume-thinking-session.jsonl")
    info = SessionInfoEntry(id="info", cwd=str(tmp_path))
    model = ModelChangeEntry(id="model", parent_id="info", model="reasoner")
    thinking = ThinkingLevelChangeEntry(
        id="thinking",
        parent_id="model",
        thinking_level="high",
    )
    leaf = LeafEntry(id="leaf", parent_id="thinking", entry_id="thinking")
    for entry in (info, model, thinking, leaf):
        await storage.append(entry)

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
        )
    )

    assert session.thinking_level == "high"


@pytest.mark.anyio
async def test_session_uses_codex_subscription_thinking_capabilities(
    tmp_path: Path,
) -> None:
    provider_config = OpenAICodexProviderConfig(
        thinking_levels=("off", "minimal", "low", "medium", "high", "xhigh"),
        thinking_models=("gpt-5.5",),
        thinking_default="medium",
        thinking_parameter="reasoning.effort",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5.5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "codex-session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=ProviderSettings(providers=(provider_config,)),
        )
    )

    assert session.available_thinking_levels == (
        "default",
        "off",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert session.thinking_unavailable_reason is None
    assert await session.set_thinking_level("high") == "Thinking mode: high"


@pytest.mark.anyio
async def test_session_refreshes_runtime_provider_for_thinking_level(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    created: list[tuple[str | None, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del provider_config, credential_store
        created.append((model, thinking_level))
        return SwitchableFakeProvider(object())

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner",),
        default_model="reasoner",
        thinking_levels=("low", "high"),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "runtime-session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
            thinking_level="high",
        )
    )

    assert created == [("reasoner", "high")]

    await session.set_thinking_level("low")

    assert created[-1] == ("reasoner", "low")

    await session.aclose()


@pytest.mark.anyio
async def test_load_restores_existing_transcript(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    user_entry = MessageEntry(id="user", message=UserMessage(content="Earlier"))
    assistant_entry = MessageEntry(
        id="assistant",
        parent_id="user",
        message=AssistantMessage(content="Restored"),
    )
    await storage.append(user_entry)
    await storage.append(assistant_entry)

    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    _assert_messages(
        session.messages,
        (
            UserMessage(content="Earlier"),
            AssistantMessage(content="Restored"),
        ),
    )


@pytest.mark.anyio
async def test_load_detaches_missing_root_parent_from_imported_branch(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(
        id="root",
        parent_id="missing-external-parent",
        message=UserMessage(content="Root"),
    )
    assistant = MessageEntry(
        id="assistant",
        parent_id="root",
        message=AssistantMessage(content="Restored"),
    )
    await storage.append(root)
    await storage.append(assistant)
    await storage.append(LeafEntry(entry_id="assistant"))

    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    _assert_messages(
        session.messages,
        (
            UserMessage(content="Root"),
            AssistantMessage(content="Restored"),
        ),
    )
    assert session.state.active_leaf_id == "assistant"


@pytest.mark.anyio
async def test_tree_branching_detaches_missing_root_parent_from_imported_branch(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(
        id="root",
        parent_id="missing-external-parent",
        message=UserMessage(content="Root"),
    )
    assistant = MessageEntry(
        id="assistant",
        parent_id="root",
        message=AssistantMessage(content="Restored"),
    )
    await storage.append(root)
    await storage.append(assistant)
    await storage.append(LeafEntry(parent_id="assistant", entry_id="assistant"))

    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    choices = await session.tree_choices()
    result = await session.branch_to_entry("root")

    assert [choice.entry_id for choice in choices] == ["root", "assistant"]
    assert result == SessionTreeBranchResult(
        message="Branched session before root.",
        input_prefill="Root",
    )
    assert session.messages == ()


@pytest.mark.anyio
async def test_load_restores_explicit_empty_leaf_branch(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    await storage.append(root)
    await storage.append(LeafEntry(entry_id="root"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.branch_to_entry("root")
    reloaded = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    assert result == SessionTreeBranchResult(
        message="Branched session before root.",
        input_prefill="Root",
    )
    assert session.messages == ()
    # Navigation without a write is intentionally not restored.
    assert reloaded.messages == (root.message,)
    assert reloaded.state.active_leaf_id == "root"


@pytest.mark.anyio
async def test_load_restores_active_leaf_branch(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    left = MessageEntry(
        id="left",
        parent_id="root",
        message=AssistantMessage(content="Inactive branch"),
    )
    right = MessageEntry(
        id="right",
        parent_id="root",
        message=AssistantMessage(content="Active branch"),
    )
    await storage.append(root)
    await storage.append(left)
    await storage.append(right)
    # A stale historical pointer is ignored; file order selects `right`.
    await storage.append(LeafEntry(entry_id="left"))

    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    _assert_messages(
        session.messages,
        (
            UserMessage(content="Root"),
            AssistantMessage(content="Active branch"),
        ),
    )
    assert session.state.active_leaf_id == "right"


@pytest.mark.anyio
async def test_session_tree_choices_indent_only_diverged_branches(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    main = MessageEntry(id="main", parent_id="root", message=AssistantMessage(content="Main"))
    first_branch = MessageEntry(
        id="first-branch",
        parent_id="root",
        message=AssistantMessage(content="First branch"),
    )
    first_branch_child = MessageEntry(
        id="first-branch-child",
        parent_id="first-branch",
        message=UserMessage(content="Follow-up"),
    )
    main_child = MessageEntry(
        id="main-child",
        parent_id="main",
        message=UserMessage(content="Main follow-up"),
    )
    second_branch = MessageEntry(
        id="second-branch",
        parent_id="root",
        message=AssistantMessage(content="Second branch"),
    )
    await storage.append(root)
    await storage.append(main)
    await storage.append(first_branch)
    await storage.append(first_branch_child)
    await storage.append(main_child)
    await storage.append(second_branch)
    await storage.append(LeafEntry(entry_id="second-branch"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    choices = await session.tree_choices()

    assert [choice.label for choice in choices] == [
        "user: Root",
        "  assistant: First branch",
        "  user: Follow-up",
        "  assistant: Second branch",
        "assistant: Main",
        "user: Main follow-up",
    ]


@pytest.mark.anyio
async def test_session_branches_to_previous_entry_without_destroying_history(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    left = MessageEntry(id="left", parent_id="root", message=AssistantMessage(content="Left"))
    right = MessageEntry(id="right", parent_id="root", message=AssistantMessage(content="Right"))
    await storage.append(root)
    await storage.append(left)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.branch_to_entry("left")

    entries = await storage.read_all()
    assert result == SessionTreeBranchResult(message="Branched session at left.")
    _assert_messages(
        session.messages, (UserMessage(content="Root"), AssistantMessage(content="Left"))
    )
    assert [entry.id for entry in entries if entry.type == "message"] == ["root", "left", "right"]
    # Plain /tree navigation is in-memory only; the historical pointer is unchanged.
    assert isinstance(entries[-1], LeafEntry)
    assert entries[-1].entry_id == "right"


@pytest.mark.anyio
async def test_persist_after_branch_keeps_state_on_active_branch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(coding_session_module, "DEFAULT_COMPACTION_KEEP_RECENT_TOKENS", 1)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="New answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Branch summary")),
            ],
        ]
    )
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    answer = MessageEntry(id="answer", parent_id="root", message=AssistantMessage(content="Answer"))
    abandoned = MessageEntry(
        id="abandoned",
        parent_id="answer",
        message=UserMessage(content="Abandoned follow-up"),
    )
    abandoned_answer = MessageEntry(
        id="abandoned-answer",
        parent_id="abandoned",
        message=AssistantMessage(content="Abandoned answer"),
    )
    await storage.append(root)
    await storage.append(answer)
    await storage.append(abandoned)
    await storage.append(abandoned_answer)
    await storage.append(LeafEntry(entry_id="abandoned-answer"))
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    await session.branch_to_entry("answer")
    _events = await _collect_session_events(session.prompt("New follow-up"))

    _assert_messages(
        session.state.messages,
        (
            UserMessage(content="Root"),
            AssistantMessage(content="Answer"),
            UserMessage(content="New follow-up"),
            AssistantMessage(content="New answer"),
        ),
    )
    assert "abandoned" not in session.state.context_entry_ids
    assert "abandoned-answer" not in session.state.context_entry_ids
    reloaded = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    assert reloaded.messages == session.messages
    assert reloaded.state.active_leaf_id == session.state.active_leaf_id
    assert len([entry for entry in await storage.read_all() if entry.type == "leaf"]) == 1

    await session.compact()
    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].replaces_entry_ids == []
    assert compactions[0].first_kept_entry_id in session.state.context_entry_ids
    assert compactions[0].first_kept_entry_id not in {"abandoned", "abandoned-answer"}
    assert "Abandoned" not in provider.calls[1][2][0].content


@pytest.mark.anyio
async def test_session_branches_to_before_selected_user_message_with_prefill(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    assistant = MessageEntry(
        id="assistant",
        parent_id="root",
        message=AssistantMessage(content="Answer"),
    )
    followup = MessageEntry(
        id="followup",
        parent_id="assistant",
        message=UserMessage(content="Try this again"),
    )
    await storage.append(root)
    await storage.append(assistant)
    await storage.append(followup)
    await storage.append(LeafEntry(entry_id="followup"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.branch_to_entry("followup")

    entries = await storage.read_all()
    assert result == SessionTreeBranchResult(
        message="Branched session before followup.",
        input_prefill="Try this again",
    )
    _assert_messages(
        session.messages, (UserMessage(content="Root"), AssistantMessage(content="Answer"))
    )
    assert [entry.id for entry in entries if entry.type == "message"] == [
        "root",
        "assistant",
        "followup",
    ]
    assert isinstance(entries[-1], LeafEntry)
    assert entries[-1].entry_id == "followup"


@pytest.mark.anyio
async def test_session_branch_preserves_active_model(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    first_model = ModelChangeEntry(id="model-a", model="first-model")
    left = MessageEntry(
        id="left",
        parent_id="model-a",
        message=UserMessage(content="Before switch"),
    )
    second_model = ModelChangeEntry(
        id="model-b",
        parent_id="left",
        model="second-model",
    )
    right = MessageEntry(
        id="right",
        parent_id="model-b",
        message=AssistantMessage(content="After switch"),
    )
    await storage.append(first_model)
    await storage.append(left)
    await storage.append(second_model)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    assert session.model == "second-model"

    await session.branch_to_entry("left")

    assert session.state.model == "first-model"
    assert session.model == "second-model"


@pytest.mark.anyio
async def test_session_branch_with_summary_keeps_pre_branch_model_and_messages(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    first_model = ModelChangeEntry(id="model-a", model="first-model")
    left = MessageEntry(
        id="left",
        parent_id="model-a",
        message=UserMessage(content="Before switch"),
    )
    second_model = ModelChangeEntry(
        id="model-b",
        parent_id="left",
        model="second-model",
    )
    right = MessageEntry(
        id="right",
        parent_id="model-b",
        message=AssistantMessage(content="After switch"),
    )
    await storage.append(first_model)
    await storage.append(left)
    await storage.append(second_model)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    assert session.model == "second-model"

    await session.branch_to_entry("left", summarize=True)

    assert session.state.model == "first-model"
    assert session.model == "second-model"
    assert len(session.messages) == 2
    assert session.messages[0].text == "Before switch"
    assert session.messages[1].content.startswith(
        "The following is a summary of a branch that this conversation came back from:"
    )


@pytest.mark.anyio
async def test_session_branch_with_summary_rebuilds_context(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content="The abandoned branch went left.",
                        provider="openai",
                        model="fake",
                        response_provider="branch-route",
                        usage=Usage(input=120, output=15, cache_read=30, cache_write=4),
                    )
                ),
            ]
        ]
    )
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    left = MessageEntry(id="left", parent_id="root", message=AssistantMessage(content="Left"))
    right = MessageEntry(
        id="right",
        parent_id="left",
        message=UserMessage(content="Abandoned follow-up"),
    )
    await storage.append(root)
    await storage.append(left)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    result = await session.branch_to_entry("root", summarize=True)
    entries = await storage.read_all()
    summary = entries[-1]

    assert "with branch summary" in result.message
    assert summary.type == "branch_summary"
    assert summary.parent_id == "root"
    assert summary.branch_root_id == "root"
    assert summary.summary.startswith(
        "The user explored a different conversation branch before returning here."
    )
    assert "The abandoned branch went left." in summary.summary
    assert summary.usage == Usage(input=120, output=15, cache_read=30, cache_write=4)
    assert summary.provider == "openai"
    assert summary.model == "fake"
    assert summary.response_provider == "branch-route"
    assert provider.calls[0][3] == []
    assert "<conversation>" in provider.calls[0][2][0].content
    assert "Use this EXACT format:" in provider.calls[0][2][0].content
    assert "Abandoned follow-up" in provider.calls[0][2][0].content
    assert len(session.messages) == 2
    assert session.messages[0].text == "Root"
    assert session.messages[1].role == "user"
    assert isinstance(session.messages[1].content, str)
    assert session.messages[1].content.startswith(
        "The following is a summary of a branch that this conversation came back from:"
    )
    assert "The abandoned branch went left." in session.messages[1].content


@pytest.mark.anyio
async def test_session_branch_with_summary_accepts_custom_instructions(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Custom branch summary.")),
            ]
        ]
    )
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    left = MessageEntry(id="left", parent_id="root", message=AssistantMessage(content="Left"))
    right = MessageEntry(
        id="right",
        parent_id="left",
        message=UserMessage(content="Abandoned follow-up"),
    )
    await storage.append(root)
    await storage.append(left)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    await session.branch_to_entry(
        "root",
        summarize=True,
        custom_instructions="Focus on failing commands.",
    )

    prompt = provider.calls[0][2][0].content
    assert "Use this EXACT format:" in prompt
    assert "Additional focus: Focus on failing commands." in prompt


@pytest.mark.anyio
async def test_session_branch_with_summary_tracks_file_operations(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="File work summary.")),
            ]
        ]
    )
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    read_call = ToolCall(id="read-1", name="read", arguments={"path": "src/read_only.py"})
    edit_call = ToolCall(id="edit-1", name="edit", arguments={"path": "src/changed.py"})
    assistant = MessageEntry(
        id="assistant",
        parent_id="root",
        message=AssistantMessage(content=assistant_content("Using tools", [read_call, edit_call])),
    )
    await storage.append(root)
    await storage.append(assistant)
    await storage.append(LeafEntry(entry_id="assistant"))
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    await session.branch_to_entry("root", summarize=True)
    entries = await storage.read_all()
    summary = entries[-1]

    assert summary.type == "branch_summary"
    assert "<read-files>\nsrc/read_only.py\n</read-files>" in summary.summary
    assert "<modified-files>\nsrc/changed.py\n</modified-files>" in summary.summary


@pytest.mark.anyio
async def test_session_branch_with_summary_falls_back_when_model_summary_is_unavailable(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    root = MessageEntry(id="root", message=UserMessage(content="Root"))
    left = MessageEntry(id="left", parent_id="root", message=AssistantMessage(content="Left"))
    right = MessageEntry(
        id="right",
        parent_id="left",
        message=UserMessage(content="Abandoned follow-up"),
    )
    await storage.append(root)
    await storage.append(left)
    await storage.append(right)
    await storage.append(LeafEntry(entry_id="right"))
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.branch_to_entry("root", summarize=True)
    entries = await storage.read_all()
    summary = entries[-1]

    assert "with branch summary" in result.message
    assert summary.type == "branch_summary"
    assert summary.usage is None
    assert "Automatically compacted 2 prior message(s)." in summary.summary
    assert "Abandoned follow-up" in summary.summary
    assert len(session.messages) == 2
    assert session.messages[0].text == "Root"
    assert "Abandoned follow-up" in session.messages[1].content


@pytest.mark.anyio
async def test_continue_persists_only_new_messages(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(MessageEntry(id="user", message=UserMessage(content="Continue me")))
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Continued")),
            ]
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    _events = await _collect_session_events(session.continue_())

    entries = await storage.read_all()
    message_entries = [entry for entry in entries if entry.type == "message"]
    _assert_messages(
        [entry.message for entry in message_entries],
        [
            UserMessage(content="Continue me"),
            AssistantMessage(content="Continued"),
        ],
    )


@pytest.mark.anyio
async def test_tool_results_are_persisted(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tool_call = ToolCall(id="call-1", name="missing", arguments={})
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(content=assistant_content("Using tool", [tool_call])),
                    finish_reason="tool_calls",
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    _events = await _collect_session_events(session.prompt("Use a tool"))

    messages = [entry.message for entry in await storage.read_all() if entry.type == "message"]
    assert any(isinstance(message, ToolResultMessage) for message in messages)


@pytest.mark.anyio
async def test_session_preserves_explicit_empty_system_prompt(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        system="",
        storage=storage,
        cwd=tmp_path,
    )
    session = await CodingSession.load(config)

    _events = await _collect_session_events(session.prompt("Hello"))

    assert provider.calls[0][1] == ""


@pytest.mark.anyio
async def test_session_builds_system_prompt_when_system_is_omitted(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills"
    skills_dir.mkdir(parents=True)
    (tmp_path / "AGENTS.md").write_text("Follow project rules.", encoding="utf-8")
    (skills_dir / "testing").mkdir()
    (skills_dir / "testing" / "SKILL.md").write_text(
        "---\ndescription: Test code\n---\n# Testing",
        encoding="utf-8",
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        storage=storage,
        cwd=tmp_path,
        trust_default="always",
        resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
    )
    session = await CodingSession.load(config)

    _events = await _collect_session_events(session.prompt("Hello"))

    assert "Available tools:\n- read: Read file contents" in provider.calls[0][1]
    assert '<project_instructions path="' in provider.calls[0][1]
    assert "Follow project rules." in provider.calls[0][1]
    assert "<available_skills>" in provider.calls[0][1]
    assert "- testing: Test code" in provider.calls[0][1]
    assert [Path(context_file.path).name for context_file in session.context_files] == ["AGENTS.md"]


async def _load_indexed_session(
    tmp_path: Path, manager: SessionManager, session_id: str
) -> CodingSession:
    record = manager.get_session(session_id)
    assert record is not None
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=session_id,
            session_manager=manager,
        )
    )


@pytest.mark.anyio
async def test_session_title_reads_the_index_once_for_a_named_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title="Named")
    session = await _load_indexed_session(tmp_path, manager, record.id)
    reads: list[str] = []
    original_get_session = manager.get_session

    def counting_get_session(session_id: str, *, cwd: Path | None = None) -> object:
        reads.append(session_id)
        return original_get_session(session_id, cwd=cwd)

    monkeypatch.setattr(manager, "get_session", counting_get_session)

    assert [session.session_title for _ in range(5)] == ["Named"] * 5
    assert reads == [record.id]


@pytest.mark.anyio
async def test_session_title_is_read_again_after_switching_sessions(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first = manager.create_session(cwd=tmp_path, model="fake", title="First")
    second = manager.create_session(cwd=tmp_path, model="fake", title="Second")
    session = await _load_indexed_session(tmp_path, manager, first.id)
    assert session.session_title == "First"

    await session.resume(second.id)

    assert session.session_title == "Second"


@pytest.mark.anyio
async def test_session_title_sees_a_name_written_by_another_process(tmp_path: Path) -> None:
    paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    manager = SessionManager(paths)
    record = manager.create_session(cwd=tmp_path, model="fake")
    session = await _load_indexed_session(tmp_path, manager, record.id)
    assert session.session_title is None

    SessionManager(paths).touch_session(record.id, title="Named elsewhere")

    assert session.session_title == "Named elsewhere"


@pytest.mark.anyio
async def test_session_touches_session_manager_after_persisting_messages(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Greeting")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
        session_id=record.id,
        session_manager=manager,
        resource_paths=TauResourcePaths(root=tmp_path / "resources", agents_root=None),
    )
    session = await CodingSession.load(config)

    _events = await _collect_session_events(session.prompt("Hello"))

    updated = manager.get_session(record.id)
    assert updated is not None
    assert updated.updated_at >= record.updated_at


def _is_naming_request(messages: Sequence[AgentMessage]) -> bool:
    last = messages[-1] if messages else None
    return isinstance(last, UserMessage) and last.text == SESSION_NAME_REQUEST


class NamingGateProvider:
    """Replies at once; holds the naming request until `naming_release` is set."""

    def __init__(self, name: str = "Gated name") -> None:
        self.name = name
        self.naming_started = asyncio.Event()
        self.naming_release = asyncio.Event()
        self.naming_cancelled = False
        self.calls: list[list[AgentMessage]] = []

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del model, system, tools, signal, session_id
        self.calls.append(list(messages))
        naming = _is_naming_request(messages)

        async def iterator() -> AsyncIterator[AssistantMessageEvent]:
            yield assistant_start(model="fake")
            if naming:
                self.naming_started.set()
                try:
                    await self.naming_release.wait()
                except asyncio.CancelledError:
                    self.naming_cancelled = True
                    raise
                yield assistant_done(message=AssistantMessage(content=self.name))
                return
            yield assistant_done(message=AssistantMessage(content="Done"))

        return iterator()


async def _managed_session(
    tmp_path: Path, provider: object, *, title: str | None = None
) -> tuple[CodingSession, SessionManager, str]:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake", title=title)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,  # type: ignore[arg-type]
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
        )
    )
    return session, manager, record.id


def _title(manager: SessionManager, session_id: str) -> str | None:
    record = manager.get_session(session_id)
    assert record is not None
    return record.title


@pytest.mark.anyio
async def test_session_auto_names_by_asking_the_conversation_after_its_first_run(
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content='"Fix broken CLI output now"')),
            ],
        ]
    )
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Please fix the broken CLI output."))
    await session.wait_for_session_name()

    assert _title(manager, session_id) == "Fix broken CLI output"
    (_, reply_system, reply_messages, reply_tools) = provider.calls[0]
    (naming_model, naming_system, naming_messages, naming_tools) = provider.calls[1]
    # The naming request is the conversation's next request plus one question,
    # so its prefix is the one the provider has just cached.
    assert naming_model == "fake"
    assert naming_system == reply_system
    assert [tool.name for tool in naming_tools] == [tool.name for tool in reply_tools]
    _assert_messages(
        naming_messages,
        [
            *reply_messages,
            AssistantMessage(content="Done"),
            UserMessage(content=SESSION_NAME_REQUEST),
        ],
    )
    assert provider.session_ids[1] == session_id
    # Neither the question nor its answer joins the conversation or the file.
    expected = (
        UserMessage(content="Please fix the broken CLI output."),
        AssistantMessage(content="Done"),
    )
    _assert_messages(session.messages, expected)
    record = manager.get_session(session_id)
    assert record is not None
    saved = record.path.read_text(encoding="utf-8")
    assert "Please fix the broken CLI output." in saved
    assert SESSION_NAME_REQUEST not in saved
    assert "Fix broken CLI output now" not in saved


@pytest.mark.anyio
async def test_session_auto_naming_waits_for_the_run_and_does_not_hold_it(
    tmp_path: Path,
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)

    # The prompt finishes while the naming request is still held.
    await asyncio.wait_for(_collect_session_events(session.prompt("Name me later")), 2)
    await asyncio.wait_for(provider.naming_started.wait(), 2)

    assert not _is_naming_request(provider.calls[0])
    assert len(provider.calls) == 2
    assert _title(manager, session_id) is None
    provider.naming_release.set()
    await session.wait_for_session_name()
    assert _title(manager, session_id) == "Gated name"


@pytest.mark.anyio
async def test_the_next_prompt_stops_auto_naming_and_uses_the_fallback_name(
    tmp_path: Path,
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Investigate flaky session restore tests"))
    await asyncio.wait_for(provider.naming_started.wait(), 2)
    await asyncio.wait_for(_collect_session_events(session.prompt("And then?")), 2)

    assert provider.naming_cancelled
    assert _title(manager, session_id) == "Investigate flaky session restore"
    assert [_is_naming_request(call) for call in provider.calls] == [False, True, False]
    _assert_messages(
        provider.calls[2],
        [
            UserMessage(content="Investigate flaky session restore tests"),
            AssistantMessage(content="Done"),
            UserMessage(content="And then?"),
        ],
    )


@pytest.mark.anyio
async def test_auto_naming_does_not_rename_a_session_adopted_mid_request(tmp_path: Path) -> None:
    """Adopting a session stops naming; only the original gets the fallback."""
    provider = NamingGateProvider(name="Late name")
    session, manager, session_id = await _managed_session(tmp_path, provider)
    other = manager.create_session(cwd=tmp_path / "other", model="fake")
    from dataclasses import replace as dataclass_replace

    replacement = await CodingSession.load(
        dataclass_replace(
            session._config,  # noqa: SLF001 - direct adoption ownership seam
            storage=JsonlSessionStorage(other.path),
            session_id=other.id,
            extension_runtime=session.extension_runtime,
        )
    )

    await _collect_session_events(session.prompt("Name me in parallel"))
    await asyncio.wait_for(provider.naming_started.wait(), 2)
    await session._adopt_replacement(replacement, reason="branch")  # noqa: SLF001
    provider.naming_release.set()
    await session.wait_for_session_name()

    assert provider.naming_cancelled
    assert _title(manager, other.id) is None
    assert _title(manager, session_id) == "Name me in parallel"


@pytest.mark.anyio
async def test_a_closed_first_run_names_the_session_without_asking(tmp_path: Path) -> None:
    provider = WaitingProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    stream = session.prompt("Close before the reply finishes")
    async for event in stream:
        if isinstance(event, MessageEndEvent) and isinstance(event.message, UserMessage):
            break
    await anext(stream)

    await stream.aclose()
    provider.release.set()
    await session.wait_for_session_name()

    assert provider.call_count == 1
    assert _title(manager, session_id) == "Close before the reply"


@pytest.mark.anyio
async def test_a_first_run_that_raises_names_the_session_from_its_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    signals_after = session._signals_after  # noqa: SLF001

    async def raise_after_the_reply(event: object) -> AsyncIterator[object]:
        if isinstance(event, MessageEndEvent) and isinstance(event.message, AssistantMessage):
            raise RuntimeError("run failed")
        async for signal in signals_after(event):  # type: ignore[arg-type]
            yield signal

    monkeypatch.setattr(session, "_signals_after", raise_after_the_reply)

    with pytest.raises(RuntimeError, match="run failed"):
        await _collect_session_events(session.prompt("Investigate flaky session restore tests"))

    assert not provider.naming_started.is_set()
    assert _title(manager, session_id) == "Investigate flaky session restore"


@pytest.mark.anyio
async def test_naming_stopped_before_it_starts_still_names_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    names: list[str | None] = []
    original_emit = session.extension_runtime.emit_event

    async def record_names(event: object) -> None:
        if isinstance(event, SessionInfoChangedEvent):
            names.append(event.name)
        await original_emit(event)  # type: ignore[arg-type]

    monkeypatch.setattr(session.extension_runtime, "emit_event", record_names)

    # Back to back, so the naming task is cancelled before it ever runs.
    await _collect_session_events(session.prompt("Investigate flaky session restore tests"))
    await _collect_session_events(session.prompt("And then?"))

    assert not provider.naming_started.is_set()
    assert _title(manager, session_id) == "Investigate flaky session restore"
    assert names == ["Investigate flaky session restore"]


@pytest.mark.anyio
@pytest.mark.parametrize("delivery", ["follow_up", "steer"])
async def test_a_message_queued_into_the_first_run_does_not_stop_naming(
    tmp_path: Path, delivery: str
) -> None:
    provider = NamingGateProvider()
    provider.naming_release.set()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    if delivery == "follow_up":
        session.queue_follow_up_message("Also check the docs")
    else:
        session.queue_steering_message("Also check the docs")

    await _collect_session_events(session.prompt("Fix the build"))
    await session.wait_for_session_name()

    assert sum(isinstance(message, UserMessage) for message in session.messages) == 2
    assert _is_naming_request(provider.calls[-1])
    assert _title(manager, session_id) == "Gated name"


@pytest.mark.anyio
async def test_waiting_for_a_stalled_name_gives_up_and_uses_the_fallback(
    tmp_path: Path,
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Investigate flaky session restore tests"))
    await asyncio.wait_for(session.wait_for_session_name(timeout=0.05), 2)

    assert provider.naming_cancelled
    assert _title(manager, session_id) == "Investigate flaky session restore"


async def _stop_by_continuing(session: CodingSession) -> None:
    await _collect_session_events(session.continue_())


async def _stop_by_compacting(session: CodingSession) -> None:
    # One exchange is too short to compact; naming is stopped before that check.
    with pytest.raises(ValueError, match="Not enough context"):
        await session.compact_detailed()


async def _stop_by_reloading(session: CodingSession) -> None:
    await session.reload()


async def _stop_by_closing(session: CodingSession) -> None:
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stop",
    [_stop_by_continuing, _stop_by_compacting, _stop_by_reloading, _stop_by_closing],
    ids=["continue", "compact", "reload", "close"],
)
async def test_session_actions_stop_auto_naming_and_use_the_fallback_name(
    tmp_path: Path, stop: object
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Investigate flaky session restore tests"))
    await asyncio.wait_for(provider.naming_started.wait(), 2)
    await asyncio.wait_for(stop(session), 2)  # type: ignore[operator]

    assert provider.naming_cancelled
    assert _title(manager, session_id) == "Investigate flaky session restore"


@pytest.mark.anyio
async def test_session_names_from_the_expanded_custom_prompt(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    resources_root = tmp_path / "resources"
    prompts_dir = resources_root / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "review.md").write_text("Review this target:\n{{ arguments }}")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Review target")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
            resource_paths=TauResourcePaths(root=resources_root, agents_root=None),
        )
    )

    await _collect_session_events(session.prompt("/review src/app.py"))
    await session.wait_for_session_name()

    assert _title(manager, record.id) == "Review target"
    naming_messages = provider.calls[1][2]
    assert isinstance(naming_messages[0], UserMessage)
    assert naming_messages[0].text == "Review this target:\nsrc/app.py"


@pytest.mark.anyio
async def test_session_auto_name_falls_back_when_provider_fails(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
            [assistant_error(message="naming failed")],
        ]
    )
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Investigate flaky session restore tests"))
    await session.wait_for_session_name()

    assert _title(manager, session_id) == "Investigate flaky session restore"
    _assert_messages(
        session.messages,
        (
            UserMessage(content="Investigate flaky session restore tests"),
            AssistantMessage(content="Done"),
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "naming_reply",
    [
        AssistantMessage(content="!!!"),
        # The text alone would make a usable title; the tool call rules it out.
        AssistantMessage(
            content=[
                TextContent(text="Reading the picker"),
                ToolCall(id="call-1", name="read", arguments={"path": "a"}),
            ]
        ),
    ],
    ids=["unusable-title", "tool-call"],
)
async def test_session_auto_name_falls_back_on_an_unusable_reply(
    tmp_path: Path, naming_reply: AssistantMessage
) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
            [assistant_start(model="fake"), assistant_done(message=naming_reply)],
        ]
    )
    session, manager, session_id = await _managed_session(tmp_path, provider)

    await _collect_session_events(session.prompt("Debug failing model picker"))
    await session.wait_for_session_name()

    assert _title(manager, session_id) == "Debug failing model picker"
    assert len(session.messages) == 2


@pytest.mark.anyio
async def test_session_auto_name_falls_back_when_the_request_does_not_fit_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = NamingGateProvider(name="Over window name")
    provider.naming_release.set()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    monkeypatch.setattr(
        coding_session_module, "SESSION_NAME_OUTPUT_TOKENS", session.context_window_tokens
    )

    await _collect_session_events(session.prompt("Debug failing model picker"))
    await session.wait_for_session_name()

    assert len(provider.calls) == 1
    assert _title(manager, session_id) == "Debug failing model picker"


@pytest.mark.anyio
async def test_session_auto_name_does_not_overwrite_manual_name(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    session, manager, session_id = await _managed_session(tmp_path, provider, title="Manual name")

    await _collect_session_events(session.prompt("Rename this automatically"))
    await session.wait_for_session_name()

    assert _title(manager, session_id) == "Manual name"
    assert len(provider.calls) == 1


@pytest.mark.anyio
async def test_manual_name_wins_while_auto_name_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = NamingGateProvider()
    session, manager, session_id = await _managed_session(tmp_path, provider)
    metadata_names: list[str | None] = []
    original_emit = session.extension_runtime.emit_event

    async def record_metadata_event(event: object) -> None:
        if getattr(event, "type", None) == "session_info_changed":
            metadata_names.append(getattr(event, "name", None))
        await original_emit(event)

    monkeypatch.setattr(session.extension_runtime, "emit_event", record_metadata_event)
    await _collect_session_events(session.prompt("Generate a session name"))
    await asyncio.wait_for(provider.naming_started.wait(), 2)

    assert await session.set_session_name("Manual name") == "Manual name"
    provider.naming_release.set()
    await session.wait_for_session_name()

    assert _title(manager, session_id) == "Manual name"
    assert metadata_names == ["Manual name"]


@pytest.mark.anyio
async def test_session_auto_name_does_not_index_new_session_before_first_persist(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.prepare_session(cwd=tmp_path, model="fake")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Generated title")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=record.cwd,
            session_id=record.id,
            session_manager=manager,
            index_on_first_persist=True,
        )
    )

    stream = session.prompt("Stop before the first persisted message")
    _first_event = await anext(stream)
    await stream.aclose()

    assert manager.get_session(record.id) is None
    assert await storage.read_all() == []


@pytest.mark.anyio
async def test_a_new_session_is_not_resumable_until_it_has_a_message(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.prepare_session(cwd=tmp_path, model="fake")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=record.cwd,
            session_id=record.id,
            session_manager=manager,
            index_on_first_persist=True,
        )
    )

    # Writing the session's header is not enough to list it in /resume.
    await session.set_thinking_level("high", persist_preference=False)
    assert await storage.read_all() != []
    assert manager.get_session(record.id) is None

    await _collect_session_events(session.prompt("hello"))

    assert manager.get_session(record.id) is not None


@pytest.mark.anyio
async def test_session_loads_and_expands_skills(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills" / "testing"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text("# Testing\nRun pytest.", encoding="utf-8")
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
        resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
    )
    session = await CodingSession.load(config)

    _events = await _collect_session_events(session.prompt("/skill:testing\n\nadd tests"))

    assert {skill.name for skill in session.skills} == {"testing"}
    assert '<skill name="testing" location="' in provider.calls[0][2][0].content
    assert "References are relative to" in provider.calls[0][2][0].content
    assert provider.calls[0][2][0].content.endswith("</skill>\n\nadd tests")
    assert session.handle_command("/skill:testing").handled is False


@pytest.mark.anyio
async def test_session_skills_disabled_suppresses_skill_index(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "testing.md").write_text(
        "---\ndescription: Test code\n---\n# Testing",
        encoding="utf-8",
    )
    (tmp_path / "AGENTS.md").write_text("Follow project rules.", encoding="utf-8")
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        storage=storage,
        cwd=tmp_path,
        trust_default="always",
        skills_enabled=False,
        resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
    )
    session = await CodingSession.load(config)

    _events = await _collect_session_events(session.prompt("Hello"))

    # Skill discovery is suppressed: no skills, no <available_skills> index.
    assert session.skills == ()
    assert "<available_skills>" not in provider.calls[0][1]
    # Project context (AGENTS.md) remains unaffected by disabling skills.
    assert "Follow project rules." in provider.calls[0][1]
    assert [Path(context_file.path).name for context_file in session.context_files] == ["AGENTS.md"]
    # /skill: commands have nothing to expand against.
    with pytest.raises(ResourceError):
        session.expand_prompt_text("/skill:testing")


@pytest.mark.anyio
async def test_session_reload_preserves_disabled_skills(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "testing.md").write_text(
        "---\ndescription: Test code\n---\n# Testing",
        encoding="utf-8",
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=storage,
            cwd=tmp_path,
            skills_enabled=False,
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )

    assert session.skills == ()

    await session.reload()

    assert session.skills == ()
    assert "<available_skills>" not in session.system_prompt


@pytest.mark.anyio
async def test_a_session_with_skills_off_still_discovers_them(tmp_path: Path) -> None:
    # An extension in such a session can put one in a prompt of its own, as
    # a subagent preloading named skills for an agent of its own does.
    resource_root = tmp_path / "resources"
    skill_dir = resource_root / "skills" / "testing"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: Test code\n---\n# Testing",
        encoding="utf-8",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            skills_enabled=False,
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )

    assert session.skills == ()
    assert [skill.name for skill in session.discovered_skills] == ["testing"]
    await session.reload()
    assert session.skills == ()
    assert [skill.name for skill in session.discovered_skills] == ["testing"]
    await session.aclose()


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs an unreadable folder")
async def test_a_session_with_skills_off_loads_past_a_skills_folder_it_cannot_read(
    tmp_path: Path,
) -> None:
    # It uses no skills itself, so a folder it cannot list must not stop it.
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills"
    skills_dir.mkdir(parents=True)
    skills_dir.chmod(0)
    try:
        session = await CodingSession.load(
            CodingSessionConfig(
                provider=FakeProvider([]),
                model="fake",
                storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
                cwd=tmp_path,
                skills_enabled=False,
                resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
            )
        )
        assert session.skills == ()
        assert session.discovered_skills == ()
        await session.aclose()
    finally:
        skills_dir.chmod(0o755)


@pytest.mark.anyio
async def test_system_command_shows_prompt_without_persisting_or_adding_context(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider([])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
        )
    )

    before_messages = session.messages
    before_entries = await storage.read_all()

    result = session.handle_command("/system")

    assert result.handled is True
    assert result.message == (
        "#### 01 · System prompt override\n\n"
        "**Source:** `CodingSessionConfig.system`\n\n"
        "You are Tau."
    )
    assert session.messages == before_messages
    assert await storage.read_all() == before_entries
    assert provider.calls == []


@pytest.mark.anyio
async def test_session_expands_prompt_templates_as_slash_commands(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    prompts_dir = resource_root / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "example.md").write_text(
        "Custom prompt for {{ arguments }}.",
        encoding="utf-8",
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    config = CodingSessionConfig(
        provider=provider,
        model="fake",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
        resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
    )
    session = await CodingSession.load(config)

    assert [template.name for template in session.prompt_templates] == ["example"]
    assert session.handle_command("/example src/app.py").handled is False

    _events = await _collect_session_events(session.prompt("/example src/app.py"))

    assert provider.calls[0][2][0].content == "Custom prompt for src/app.py."


@pytest.mark.anyio
async def test_reserved_prompts_template_cannot_shadow_picker_command(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    prompts_dir = resource_root / "prompts"
    prompts_dir.mkdir(parents=True)
    reserved_path = prompts_dir / "prompts.md"
    reserved_path.write_text("Shadow the picker", encoding="utf-8")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )

    result = session.handle_command("/prompts")

    assert result.handled is True
    assert result.prompts_picker_requested is True
    assert session.prompt_templates == ()
    assert any(
        diagnostic.path == reserved_path
        and "reserved by the built-in /prompts command" in diagnostic.message
        for diagnostic in session.resource_diagnostics
    )


@pytest.mark.anyio
async def test_reserved_tools_template_cannot_shadow_picker_command(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    prompts_dir = resource_root / "prompts"
    prompts_dir.mkdir(parents=True)
    reserved_path = prompts_dir / "tools.md"
    reserved_path.write_text("Shadow the picker", encoding="utf-8")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )

    result = session.handle_command("/tools")

    assert result.handled is True
    assert result.tools_picker_requested is True
    assert session.prompt_templates == ()
    assert any(
        diagnostic.path == reserved_path
        and "reserved by the built-in /tools command" in diagnostic.message
        for diagnostic in session.resource_diagnostics
    )


@pytest.mark.anyio
async def test_session_skill_index_lets_agent_read_relevant_skill_file(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills" / "testing"
    skills_dir.mkdir(parents=True)
    skill_path = skills_dir / "SKILL.md"
    skill_path.write_text(
        "---\ndescription: Use when writing tests\n---\n# Testing\nRun pytest.",
        encoding="utf-8",
    )
    tool_call = ToolCall(id="call-1", name="read", arguments={"path": str(skill_path)})
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content=assistant_content("Reading skill.", [tool_call])
                    ),
                    finish_reason="tool_calls",
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Skill applied.")),
            ],
        ]
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            storage=storage,
            cwd=tmp_path,
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )

    _events = await _collect_session_events(session.prompt("Add tests."))

    assert "<available_skills>" in provider.calls[0][1]
    index = f"In {skill_path.parent.parent}/, each at <name>/SKILL.md:\n"
    assert index + "- testing: Use when writing tests" in provider.calls[0][1]
    assert len(provider.calls) == 2
    tool_result = provider.calls[1][2][-1]
    assert isinstance(tool_result, ToolResultMessage)
    assert tool_result.tool_call_id == "call-1"
    assert tool_result.tool_name == "read"
    assert tool_result.is_error is False
    assert "# Testing\nRun pytest." in (strip_row_prefixes(tool_result.text) or "")
    assert isinstance(tool_result.details, dict)
    assert tool_result.details["path"] == str(skill_path)


@pytest.mark.anyio
async def test_session_loads_with_resource_diagnostics_instead_of_failing(
    tmp_path: Path,
) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills"
    (skills_dir / "good").mkdir(parents=True)
    (skills_dir / "good" / "SKILL.md").write_text("# Directory skill", encoding="utf-8")
    (skills_dir / "legacy.md").write_text("# Legacy bare-md skill", encoding="utf-8")
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    config = CodingSessionConfig(
        provider=FakeProvider([]),
        model="fake",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
        resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
    )

    session = await CodingSession.load(config)

    assert "good" in {skill.name for skill in session.skills}
    assert len(session.resource_diagnostics) == 1
    assert (
        "bare .md files are no longer treated as skills" in session.resource_diagnostics[0].message
    )
    assert "Resource diagnostics: 1" in (session.handle_command("/session").message or "")


@pytest.mark.anyio
async def test_session_loads_tau_native_system_prompt_files(tmp_path: Path) -> None:
    tau_home = tmp_path / "tau-home"
    project_tau = tmp_path / ".tau"
    tau_home.mkdir()
    project_tau.mkdir()
    (tau_home / "SYSTEM.md").write_text("User base", encoding="utf-8")
    (project_tau / "SYSTEM.md").write_text("Project base", encoding="utf-8")
    (tau_home / "APPEND_SYSTEM.md").write_text("User append", encoding="utf-8")
    (project_tau / "APPEND_SYSTEM.md").write_text("Project append", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Project instructions", encoding="utf-8")

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            trust_default="always",
            resource_paths=TauResourcePaths(root=tau_home, agents_root=None),
        )
    )

    assert session.system_prompt.startswith("Project base\n\nUser append\n\nProject append")
    assert "User base" not in session.system_prompt
    assert "Project instructions" in session.system_prompt
    assert "Current date:" in session.system_prompt
    assert f"Current working directory: {tmp_path}" in session.system_prompt
    assert session.system_prompt_files == (
        project_tau / "SYSTEM.md",
        tau_home / "APPEND_SYSTEM.md",
        project_tau / "APPEND_SYSTEM.md",
    )
    inspection = session.system_prompt_inspection
    assert "".join(source.content for source in inspection.sources) == session.system_prompt
    assert [source.source for source in inspection.sources[:4]] == [
        str(project_tau / "SYSTEM.md"),
        str(tau_home / "APPEND_SYSTEM.md"),
        str(project_tau / "APPEND_SYSTEM.md"),
        str(tmp_path / "AGENTS.md"),
    ]
    prompt_diagnostics = [
        item for item in session.resource_diagnostics if item.kind == "system-prompt"
    ]
    assert [item.severity for item in prompt_diagnostics] == [
        "info",
        "warning",
        "info",
        "info",
    ]


@pytest.mark.anyio
async def test_explicit_base_overrides_file_while_explicit_append_composes(
    tmp_path: Path,
) -> None:
    tau_home = tmp_path / "tau-home"
    project_tau = tmp_path / ".tau"
    tau_home.mkdir()
    project_tau.mkdir()
    (tau_home / "SYSTEM.md").write_bytes(b"\xff")
    (tau_home / "APPEND_SYSTEM.md").write_text("User append", encoding="utf-8")
    (project_tau / "APPEND_SYSTEM.md").write_text("Project append", encoding="utf-8")

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(root=tau_home, agents_root=None),
            trust_default="always",
            custom_system_prompt="Explicit base",
            append_system_prompt="Explicit append",
        )
    )

    assert session.system_prompt.startswith(
        "Explicit base\n\nUser append\n\nProject append\n\nExplicit append"
    )
    assert session.system_prompt_files == (
        tau_home / "APPEND_SYSTEM.md",
        project_tau / "APPEND_SYSTEM.md",
    )
    prompt_diagnostics = [
        item for item in session.resource_diagnostics if item.kind == "system-prompt"
    ]
    assert "explicit startup value" in prompt_diagnostics[0].message
    assert "selected user" in prompt_diagnostics[1].message


@pytest.mark.anyio
async def test_session_reload_tracks_system_prompt_file_precedence(tmp_path: Path) -> None:
    tau_home = tmp_path / "tau-home"
    project_tau = tmp_path / ".tau"
    tau_home.mkdir()
    project_tau.mkdir()
    user_prompt = tau_home / "SYSTEM.md"
    project_prompt = project_tau / "SYSTEM.md"
    append_prompt = tau_home / "APPEND_SYSTEM.md"
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            trust_default="always",
            resource_paths=TauResourcePaths(root=tau_home, agents_root=None),
        )
    )
    assert "You are an expert coding assistant operating inside Tau" in session.system_prompt

    user_prompt.write_text("User base", encoding="utf-8")
    summary = await session.reload()
    assert summary.system_prompt_rebuilt is True
    assert session.system_prompt.startswith("User base")

    append_prompt.write_text("Reloaded append", encoding="utf-8")
    summary = await session.reload()
    assert summary.system_prompt_rebuilt is True
    assert session.system_prompt.startswith("User base\n\nReloaded append")

    project_prompt.write_text("Project base", encoding="utf-8")
    summary = await session.reload()
    assert summary.system_prompt_rebuilt is True
    assert session.system_prompt.startswith("Project base")

    project_prompt.write_text("Changed project base", encoding="utf-8")
    await session.reload()
    assert session.system_prompt.startswith("Changed project base")

    project_prompt.unlink()
    await session.reload()
    assert session.system_prompt.startswith("User base\n\nReloaded append")

    user_prompt.unlink()
    await session.reload()
    assert session.system_prompt.startswith(
        "You are an expert coding assistant operating inside Tau"
    )
    assert "Reloaded append" in session.system_prompt

    append_prompt.unlink()
    await session.reload()
    assert "Reloaded append" not in session.system_prompt


@pytest.mark.anyio
async def test_failed_system_prompt_file_reload_keeps_previous_prompt(tmp_path: Path) -> None:
    tau_home = tmp_path / "tau-home"
    tau_home.mkdir()
    prompt_path = tau_home / "SYSTEM.md"
    prompt_path.write_text("Valid base", encoding="utf-8")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            resource_paths=TauResourcePaths(root=tau_home, agents_root=None),
        )
    )
    previous = session.system_prompt

    prompt_path.write_bytes(b"\xff")
    with pytest.raises(ResourceError, match="Could not read replacement system prompt file"):
        await session.reload()

    assert session.system_prompt == previous


@pytest.mark.anyio
async def test_new_session_adopts_system_prompt_resource_tracking(tmp_path: Path) -> None:
    tau_home = tmp_path / "tau-home"
    tau_home.mkdir()
    prompt_path = tau_home / "SYSTEM.md"
    prompt_path.write_text("Base A", encoding="utf-8")
    manager = SessionManager(TauPaths(home=tau_home, agents_home=tmp_path / "agents-home"))
    record = manager.create_session(cwd=tmp_path, model="fake")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
            resource_paths=TauResourcePaths(root=tau_home, agents_root=None),
        )
    )

    prompt_path.write_text("Base B", encoding="utf-8")
    await session.new_session()
    assert session.system_prompt.startswith("Base B")

    prompt_path.write_text("Base A", encoding="utf-8")
    summary = await session.reload()

    assert summary.system_prompt_rebuilt is True
    assert session.system_prompt.startswith("Base A")


@pytest.mark.anyio
async def test_session_reload_refreshes_resources_and_system_prompt(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ]
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            storage=storage,
            cwd=tmp_path,
            trust_default="always",
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )
    assert session.skills == ()
    assert session.context_files == ()

    skills_dir = resource_root / "skills" / "testing"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\ndescription: Test code\n---\n# Testing\nRun pytest.",
        encoding="utf-8",
    )
    (tmp_path / "AGENTS.md").write_text("Reloaded project rules.", encoding="utf-8")

    entries_before = await storage.read_all()
    command = session.handle_command("/reload")
    assert command.reload_requested is True
    summary = await session.reload()
    entries_after = await storage.read_all()
    _events = await _collect_session_events(session.prompt("Hello"))

    assert summary.skills.after == 1
    assert summary.context_files.after == 1
    assert summary.system_prompt_rebuilt is True
    assert entries_after == entries_before
    assert {skill.name for skill in session.skills} == {"testing"}
    assert [Path(context_file.path).name for context_file in session.context_files] == ["AGENTS.md"]
    assert "Reloaded project rules." in provider.calls[0][1]
    assert "- testing: Test code" in provider.calls[0][1]


@pytest.mark.anyio
async def test_session_reload_detects_disable_model_invocation_change(tmp_path: Path) -> None:
    resource_root = tmp_path / "resources"
    skills_dir = resource_root / "skills" / "testing"
    skills_dir.mkdir(parents=True)
    skill_path = skills_dir / "SKILL.md"
    skill_path.write_text(
        "---\ndescription: Test code\n---\n# Testing\nRun pytest.",
        encoding="utf-8",
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=storage,
            cwd=tmp_path,
            trust_default="always",
            resource_paths=TauResourcePaths(root=resource_root, agents_root=None),
        )
    )
    assert "- testing: Test code" in session.system_prompt

    skill_path.write_text(
        "---\ndescription: Test code\ndisable-model-invocation: true\n---\n# Testing\nRun pytest.",
        encoding="utf-8",
    )
    summary = await session.reload()

    assert summary.system_prompt_rebuilt is True
    assert "- testing:" not in session.system_prompt
    # The skill stays loaded for explicit /skill:testing invocation.
    assert {skill.name for skill in session.skills} == {"testing"}


@pytest.mark.anyio
async def test_session_reload_skips_provider_settings_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_load_provider_settings(paths: TauPaths | None = None) -> ProviderSettings:
        del paths
        raise AssertionError("/reload should not refresh provider settings")

    monkeypatch.setattr(
        coding_session_module,
        "load_provider_settings",
        fail_load_provider_settings,
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_settings=ProviderSettings(
                providers=(OpenAICompatibleProviderConfig(name="openai"),)
            ),
        )
    )

    command = session.handle_command("/reload")
    assert command.reload_requested is True
    await session.reload()


@pytest.mark.anyio
async def test_session_reload_leaves_system_prompt_when_inputs_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=storage,
            cwd=tmp_path,
        )
    )

    def fail_build_system_prompt(options: object) -> str:
        del options
        raise AssertionError("system prompt should not be rebuilt")

    monkeypatch.setattr(
        coding_session_module,
        "build_system_prompt",
        fail_build_system_prompt,
    )

    command = session.handle_command("/reload")
    assert command.reload_requested is True
    summary = await session.reload()

    assert summary.system_prompt_rebuilt is False


@pytest.mark.anyio
async def test_session_provider_settings_reload_uses_session_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    seen_paths: list[TauPaths | None] = []

    def load_provider_settings(paths: TauPaths | None = None) -> ProviderSettings:
        seen_paths.append(paths)
        return ProviderSettings(providers=(OpenAICompatibleProviderConfig(name="openai"),))

    monkeypatch.setattr(coding_session_module, "load_provider_settings", load_provider_settings)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "provider-reload-session.jsonl"),
            cwd=tmp_path,
            provider_settings=ProviderSettings(
                providers=(OpenAICompatibleProviderConfig(name="openai"),)
            ),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    session.reload_provider_settings()

    assert seen_paths == [tau_paths]


@pytest.mark.anyio
async def test_session_compact_persists_summary_and_rebuilds_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(coding_session_module, "DEFAULT_COMPACTION_KEEP_RECENT_TOKENS", 1)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Session answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content="Generated session summary",
                        provider="openai",
                        model="fake",
                        response_provider="compaction-route",
                        usage=Usage(input=1_000, output=80, cache_read=200, cache_write=50),
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Next answer")),
            ],
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    _events = await _collect_session_events(session.prompt("Explain sessions."))

    message_count_before = len(session.messages)
    message_entries_before = [
        entry.id for entry in await storage.read_all() if entry.type == "message"
    ]

    result = await session.compact("Focus on session persistence.")
    entries_after_compact = await storage.read_all()
    compactions = [entry for entry in entries_after_compact if entry.type == "compaction"]
    leaves = [entry for entry in entries_after_compact if entry.type == "leaf"]

    _next_events = await _collect_session_events(session.prompt("Continue."))

    assert result == f"Compacted {message_count_before - 1} context entries."
    assert len(compactions) == 1
    assert isinstance(compactions[0], CompactionEntry)
    assert _model_summary(compactions[0].summary) == "Generated session summary"
    assert compactions[0].replaces_entry_ids == []
    assert compactions[0].first_kept_entry_id == message_entries_before[-1]
    assert compactions[0].usage == Usage(
        input=1_000,
        output=80,
        cache_read=200,
        cache_write=50,
    )
    assert compactions[0].provider == "openai"
    assert compactions[0].model == "fake"
    assert compactions[0].response_provider == "compaction-route"
    persisted_payload = next(
        payload
        for line in storage.path.read_text().splitlines()
        if (payload := json.loads(line))["type"] == "compaction"
    )
    assert "replaces_entry_ids" not in persisted_payload
    assert persisted_payload["first_kept_entry_id"] == message_entries_before[-1]
    assert leaves == []
    assert entries_after_compact[-1] == compactions[0]
    # Asked of the live conversation: its own system prompt, its messages, then
    # the request carrying the focus.
    assert provider.calls[1][1] == provider.calls[0][1]
    request = provider.calls[1][2][-1]
    assert "Additional focus: Focus on session persistence." in request.content
    assert "#4" in request.content
    provider.calls[2][2][0].content = _sent_summary(provider.calls[2][2][0].content)
    _assert_messages(
        provider.calls[2][2],
        [
            UserMessage(content=("Previous conversation summary:\nGenerated session summary")),
            AssistantMessage(content="Session answer"),
            UserMessage(content="Continue."),
        ],
    )


@pytest.mark.anyio
async def test_session_auto_compacts_from_provider_reported_usage(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content="First answer",
                        usage=Usage(total_tokens=1_000),
                        timestamp=2_000_000_000_000,
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content="Second answer",
                        usage=Usage(total_tokens=60_000),
                        timestamp=2_000_000_000_001,
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Provider-usage summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Third answer")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=50_000,
        )
    )

    # The first turn is large enough to provide a compaction cut point, while its
    # character estimate remains below the configured 50k threshold.
    await _collect_session_events(session.prompt("First prompt.\n" + ("old " * 25_000)))
    assert session.context_usage.provider_tokens == 1_000
    assert session.has_provider_context_usage is True
    await _collect_session_events(session.prompt("Second short prompt."))
    await _collect_session_events(session.prompt("Third short prompt."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert _model_summary(compactions[0].summary) == "Provider-usage summary"


@pytest.mark.anyio
async def test_session_auto_compacts_with_pi_style_default_threshold(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    large_prompt = "Explain sessions.\n" + ("old context " * 12_000)
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="First answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Second answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Default threshold summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Third answer")),
            ],
        ]
    )
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                models=("fake",),
                default_model="fake",
                context_windows={"fake": 20_000},
            ),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
        )
    )

    assert session.context_window_tokens == 20_000
    assert session.auto_compact_token_threshold == 3_616

    _first_events = await _collect_session_events(session.prompt(large_prompt))
    _second_events = await _collect_session_events(session.prompt("Continue."))
    _third_events = await _collect_session_events(session.prompt("Next."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]

    assert len(compactions) == 1
    assert _model_summary(compactions[0].summary) == "Default threshold summary"


@pytest.mark.anyio
async def test_session_uses_live_provider_limits_for_compaction_threshold(
    tmp_path: Path,
) -> None:
    provider = ModelLimitsFakeProvider(
        [],
        limits=RuntimeModelLimits(
            context_window=372_000,
            max_output_tokens=128_000,
            effective_context_window_percent=95,
        ),
    )
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(
            OpenAICodexProviderConfig(
                models=("gpt-5.6-sol",),
                default_model="gpt-5.6-sol",
                context_windows={"gpt-5.6-sol": 272_000},
            ),
        ),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="gpt-5.6-sol",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
        )
    )

    assert provider.discovery_calls == ["gpt-5.6-sol"]
    assert session.context_window_tokens == 372_000
    assert session.auto_compact_token_threshold == DEFAULT_AUTO_COMPACT_TOKEN_CAP
    # A user-set threshold above the live limit is capped at it.
    session.set_auto_compact_token_threshold(360_000)
    assert session.auto_compact_token_threshold == 334_800
    assert session.context_window_source == "provider live catalog"
    assert session.model_limits_discovery_error is None


@pytest.mark.anyio
@pytest.mark.parametrize("provider_name", ["openai-codex", "local-runtime"])
async def test_session_uses_live_limits_after_discovering_uncached_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider_name: str
) -> None:
    monkeypatch.delenv("TAU_OFFLINE", raising=False)
    first_limits = RuntimeModelLimits(context_window=400_000, auto_compact_token_limit=350_000)
    second_limits = RuntimeModelLimits(context_window=240_000, auto_compact_token_limit=200_000)
    provider = ModelCatalogFakeProvider(
        [
            [
                assistant_start(model=model),
                assistant_done(message=AssistantMessage(content="Ready.")),
            ]
            for model in ("first-model", "second-model")
        ],
        catalog=RuntimeModelCatalog(
            (
                RuntimeModel(id="first-model", limits=first_limits),
                RuntimeModel(id="second-model", limits=second_limits),
            )
        ),
        limits=first_limits,
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="first-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name=provider_name,
        )
    )

    assert provider.catalog_calls == 1
    assert provider.discovery_calls == ["first-model"]
    assert session.context_window_tokens == 400_000
    assert session._model_auto_compact_limit() == 350_000
    assert session.context_window_source == "provider live catalog"

    await _collect_session_events(session.prompt("Hello."))
    assert provider.catalog_calls == 1
    assert provider.discovery_calls == ["first-model"]

    session.set_model("second-model")
    provider.limits = second_limits
    await _collect_session_events(session.prompt("Continue."))
    assert session.context_window_tokens == 240_000
    assert session._model_auto_compact_limit() == 200_000
    assert session.context_window_source == "provider live catalog"


@pytest.mark.anyio
@pytest.mark.parametrize("abandon_by", ["model switch", "cancellation"])
async def test_session_recovers_when_live_limit_discovery_is_abandoned(
    tmp_path: Path, abandon_by: str
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class PausingProvider(ModelCatalogFakeProvider):
        async def discover_models(self) -> RuntimeModelCatalog:
            if abandon_by == "model switch" and self.catalog_calls == 1:
                entered.set()
                await release.wait()
            return await super().discover_models()

        async def discover_model_limits(self, model: str) -> RuntimeModelLimits | None:
            self.discovery_calls.append(model)
            if abandon_by == "cancellation" and model == "first-model" and not entered.is_set():
                entered.set()
                await release.wait()
            entry = self.catalog.model(model)
            return entry.limits if entry is not None else None

    provider = PausingProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Ready.")),
            ]
            for _ in range(2)
        ],
        catalog=RuntimeModelCatalog(
            tuple(
                RuntimeModel(id=model, limits=RuntimeModelLimits(context_window=window))
                for model, window in (
                    ("initial", 70_000),
                    ("first-model", 400_000),
                    ("second-model", 240_000),
                )
            )
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="initial",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="local-runtime",
        )
    )
    session.set_model("first-model")
    pending = asyncio.create_task(_collect_session_events(session.prompt("Hello.")))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if abandon_by == "model switch":
            session.set_model("second-model")
            release.set()
            await pending
        else:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)

    session.set_model("first-model")
    await _collect_session_events(session.prompt("Continue."))
    assert session.context_window_tokens == 400_000
    assert session.context_window_source == "provider live catalog"
    assert provider.discovery_calls == (
        ["initial", "first-model"]
        if abandon_by == "model switch"
        else ["initial", "first-model", "first-model"]
    )


@pytest.mark.anyio
async def test_session_retries_limit_failure_after_catalog_discovery(tmp_path: Path) -> None:
    limits = RuntimeModelLimits(context_window=400_000)
    provider = ModelCatalogFakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Ready.")),
            ]
        ],
        catalog=RuntimeModelCatalog((RuntimeModel(id="fake", limits=limits),)),
        limits=limits,
    )
    provider.error = RuntimeError("temporarily unavailable")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="local-runtime",
        )
    )

    assert session.context_window_source.startswith("default (")
    assert session.model_limits_discovery_error == "RuntimeError: temporarily unavailable"
    provider.error = None
    await _collect_session_events(session.prompt("Hello."))
    assert session.context_window_tokens == 400_000
    assert session.context_window_source == "provider live catalog"
    assert session.model_limits_discovery_error is None
    assert provider.discovery_calls == ["fake", "fake"]


@pytest.mark.anyio
@pytest.mark.parametrize("limit_capability", ["catalog only", "no live limits", "live limits"])
async def test_session_preserves_codex_catalog_limits_without_direct_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit_capability: str
) -> None:
    monkeypatch.delenv("TAU_OFFLINE", raising=False)
    catalog_limits = RuntimeModelLimits(context_window=400_000, auto_compact_token_limit=200_000)
    live_limits = RuntimeModelLimits(context_window=300_000, auto_compact_token_limit=150_000)
    catalog = RuntimeModelCatalog((RuntimeModel(id="fake", limits=catalog_limits),))
    scripts = [
        [
            assistant_start(model="fake"),
            assistant_done(message=AssistantMessage(content="Ready.")),
        ]
    ]

    class CatalogOnlyProvider(FakeProvider):
        async def discover_models(self) -> RuntimeModelCatalog:
            return catalog

    provider = (
        CatalogOnlyProvider(scripts)
        if limit_capability == "catalog only"
        else ModelCatalogFakeProvider(
            scripts,
            catalog=catalog,
            limits=live_limits if limit_capability == "live limits" else None,
        )
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
        )
    )
    expected = live_limits if limit_capability == "live limits" else catalog_limits
    try:
        assert session.context_window_tokens == expected.context_window
        assert session._model_auto_compact_limit() == expected.auto_compact_token_limit
        assert session.context_window_source == "provider live catalog"

        await _collect_session_events(session.prompt("Hello."))

        assert session.context_window_tokens == expected.context_window
        assert session._model_auto_compact_limit() == expected.auto_compact_token_limit
        assert session.context_window_source == "provider live catalog"
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_session_uses_cached_codex_model_inventory_before_live_refresh(
    tmp_path: Path,
) -> None:
    tau_paths = TauPaths(home=tmp_path / ".tau")
    FileCredentialStore(tau_paths.home / "credentials.json").set_oauth(
        "openai-codex",
        OAuthCredential(
            access="access-token",
            refresh="refresh-token",
            expires=4_000_000_000,
            account_id="account-1",
        ),
    )
    cached = RuntimeModelCatalog(
        (
            RuntimeModel(
                id="cached-model",
                limits=RuntimeModelLimits(context_window=500_000),
            ),
        )
    )
    save_codex_model_catalog(cached, account_id="account-1", paths=tau_paths)
    provider = ModelCatalogFakeProvider([], catalog=RuntimeModelCatalog(()))
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(
            OpenAICodexProviderConfig(
                models=("static-model",),
                default_model="static-model",
                context_windows={"static-model": 272_000},
            ),
        ),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="static-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    try:
        assert provider.catalog_calls == 0
        assert session.available_models == ("cached-model",)
        live = session.provider_config("openai-codex")
        assert live is not None
        assert live.context_windows == {"cached-model": 500_000}
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_session_publishes_authenticated_codex_model_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tau_paths = TauPaths(home=tmp_path / ".tau")
    FileCredentialStore(tau_paths.home / "credentials.json").set_oauth(
        "openai-codex",
        OAuthCredential(
            access="access-token",
            refresh="refresh-token",
            expires=4_000_000_000,
            account_id="account-1",
        ),
    )
    limits = RuntimeModelLimits(context_window=500_000, max_output_tokens=100_000)
    provider = ModelCatalogFakeProvider(
        [],
        catalog=RuntimeModelCatalog(
            (
                RuntimeModel(
                    id="astra",
                    name="Astra",
                    limits=limits,
                    input_modalities=("text", "image"),
                    thinking_levels=("low", "high"),
                    default_thinking_level="high",
                ),
            )
        ),
    )
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(
            OpenAICodexProviderConfig(
                models=("static-model",),
                default_model="static-model",
                context_windows={"static-model": 272_000},
                thinking_levels=("off", "low", "medium", "high"),
                thinking_models=("static-model",),
                thinking_default="medium",
                thinking_parameter="reasoning.effort",
            ),
        ),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="static-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    assert provider.catalog_calls == 1
    assert session.available_models == ("astra",)
    live = session.provider_config("openai-codex")
    assert live is not None
    assert live.context_windows == {"astra": 500_000}
    assert live.model_metadata["astra"].name == "Astra"
    assert live.model_metadata["astra"].input == ("text", "image")
    assert provider_thinking_levels(live, model="astra") == ("default", "low", "high")

    refreshed = ModelCatalogFakeProvider(
        [],
        catalog=RuntimeModelCatalog((RuntimeModel(id="nova", name="Nova"),)),
    )
    monkeypatch.setattr(
        coding_session_module, "create_model_provider", lambda *args, **kwargs: refreshed
    )
    await session._refresh_codex_model_catalog()

    assert session.available_models == ("nova",)
    assert provider.catalog_calls == 1
    assert refreshed.catalog_calls == 1
    assert refreshed.closed is True
    assert cached_codex_model_catalog(tau_paths, account_id="account-1") == refreshed.catalog


@pytest.mark.anyio
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("preconstructed", [False, True])
async def test_codex_live_only_model_is_discovered_before_startup_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resume: bool, preconstructed: bool
) -> None:
    monkeypatch.delenv("TAU_OFFLINE", raising=False)
    static = OpenAICodexProviderConfig(models=("static-model",), default_model="static-model")
    settings = ProviderSettings(default_provider="openai-codex", providers=(static,))
    providers: list[ModelCatalogFakeProvider] = []
    initial_provider = ModelCatalogFakeProvider([], catalog=RuntimeModelCatalog(()))

    def create(*args: object, **kwargs: object) -> ModelCatalogFakeProvider:
        provider = ModelCatalogFakeProvider(
            [], catalog=RuntimeModelCatalog((RuntimeModel(id="live-model"),))
        )
        providers.append(provider)
        return provider

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    if resume:
        info = SessionInfoEntry(cwd=str(tmp_path))
        await storage.append(info)
        await storage.append(
            ModelChangeEntry(parent_id=info.id, provider="openai-codex", model="live-model")
        )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=initial_provider if preconstructed else None,
            owns_initial_provider=preconstructed,
            runtime_provider_config=static if preconstructed else None,
            model="static-model" if resume else "live-model",
            requested_provider=None if resume else "openai-codex",
            requested_model=None if resume else "live-model",
            provider_name="openai-codex",
            provider_settings=settings,
            system="Test",
            cwd=tmp_path,
            storage=storage,
            extensions_enabled=False,
        )
    )
    try:
        assert session.model == "live-model"
        assert session._durable_provider_settings == settings
        assert providers[0].closed
        assert initial_provider.closed is preconstructed
        assert session._active_provider_config() is not None
        assert "live-model" in session._active_provider_config().models
    finally:
        await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("offline", [False, True])
async def test_codex_unknown_startup_model_is_not_silently_substituted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline: bool
) -> None:
    if offline:
        monkeypatch.setenv("TAU_OFFLINE", "1")
    else:
        monkeypatch.delenv("TAU_OFFLINE", raising=False)
    discovery = ModelCatalogFakeProvider([], catalog=RuntimeModelCatalog(()))
    monkeypatch.setattr(coding_session_module, "create_model_provider", lambda *a, **k: discovery)
    static = OpenAICodexProviderConfig(models=("static-model",), default_model="static-model")
    with pytest.raises(ProviderConfigError, match="live-model"):
        await CodingSession.load(
            CodingSessionConfig(
                provider=None,
                model="live-model",
                requested_provider="openai-codex",
                requested_model="live-model",
                provider_name="openai-codex",
                provider_settings=ProviderSettings(
                    default_provider="openai-codex", providers=(static,)
                ),
                system="Test",
                cwd=tmp_path,
                storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
                extensions_enabled=False,
            )
        )
    assert discovery.catalog_calls == (0 if offline else 1)
    assert discovery.closed is not offline


@pytest.mark.anyio
async def test_codex_missing_active_model_survives_settings_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    static = OpenAICodexProviderConfig(models=("static-model",), default_model="static-model")
    settings = ProviderSettings(default_provider="openai-codex", providers=(static,))
    provider = ModelCatalogFakeProvider(
        [], catalog=RuntimeModelCatalog((RuntimeModel(id="live-model"),))
    )
    monkeypatch.setattr(coding_session_module, "create_model_provider", lambda *a, **k: provider)
    monkeypatch.setattr(coding_session_module, "load_provider_settings", lambda *a: settings)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="static-model",
            provider_name="openai-codex",
            provider_settings=settings,
            runtime_provider_config=static,
            system="Test",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            extensions_enabled=False,
        )
    )
    try:
        assert session.provider_config("openai-codex").models == ("live-model",)
        session.reload_provider_settings()
        session.reload_provider_settings()
        assert session.model == "static-model"
        assert session._active_provider_config() == static
        assert session.provider_config("openai-codex").models == ("live-model",)
    finally:
        await session.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("refreshed_models", [(), ("new-model",)])
@pytest.mark.parametrize("preview_other_provider", [False, True])
async def test_provider_reload_keeps_committed_runtime_when_catalog_drops_active_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    refreshed_models: tuple[str, ...],
    preview_other_provider: bool,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    active = OpenAICompatibleProviderConfig(
        name="huggingface",
        api_key_env="LOCAL_API_KEY",
        credential_name=None,
        models=("gpt-6-sol",),
        default_model="gpt-6-sol",
    )
    other = OpenAICompatibleProviderConfig(
        name="local",
        api_key_env="LOCAL_API_KEY",
        credential_name=None,
        models=("qwen",),
        default_model="qwen",
    )
    settings = ProviderSettings(providers=(active, other))
    refreshed = ProviderSettings(
        providers=(
            OpenAICompatibleProviderConfig(
                name="huggingface",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=refreshed_models,
                default_model="gpt-6-sol",
            ),
            other,
        )
    )
    runtime = FakeProvider([])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=runtime,
            model="gpt-6-sol",
            provider_name="huggingface",
            provider_settings=settings,
            runtime_provider_config=active,
            system="Test",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            extensions_enabled=False,
        )
    )
    runtime = session.provider
    monkeypatch.setattr(coding_session_module, "load_provider_settings", lambda *a: refreshed)
    if preview_other_provider:
        session.preview_model_choice(ModelChoice("local", "qwen"))
    before = await session._config.storage.read_all()

    session.reload_provider_settings()

    assert session.provider is runtime
    assert session._harness.config.model == "gpt-6-sol"
    assert session.model == ("qwen" if preview_other_provider else "gpt-6-sol")
    assert session.provider_config("huggingface").models == refreshed_models
    assert ModelChoice("huggingface", "gpt-6-sol") not in session.available_model_choices
    assert session.handle_command("/model").model_picker_requested is True
    assert await session._config.storage.read_all() == before


@pytest.mark.anyio
async def test_provider_reload_uses_committed_model_with_cross_provider_preview(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    active = OpenAICompatibleProviderConfig(
        name="huggingface",
        api_key_env="LOCAL_API_KEY",
        credential_name=None,
        models=("gpt-6-sol",),
        default_model="gpt-6-sol",
    )
    other = OpenAICompatibleProviderConfig(
        name="local",
        api_key_env="LOCAL_API_KEY",
        credential_name=None,
        models=("qwen",),
        default_model="qwen",
    )
    settings = ProviderSettings(providers=(active, other))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-6-sol",
            provider_name="huggingface",
            provider_settings=settings,
            runtime_provider_config=active,
            system="Test",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            extensions_enabled=False,
        )
    )
    session.preview_model_choice(ModelChoice("local", "qwen"))
    created: list[str] = []

    def create_provider(*args: object, **kwargs: object) -> FakeProvider:
        del args
        created.append(str(kwargs["model"]))
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "load_provider_settings", lambda *a: settings)
    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session.reload_provider_settings()

    assert created == ["gpt-6-sol"]
    assert session._harness.config.model == "gpt-6-sol"
    assert session.model == "qwen"
    assert session.provider_name == "local"
    assert session.has_pending_selection


@pytest.mark.anyio
async def test_session_skips_codex_catalog_discovery_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("TAU_OFFLINE", "1")
    provider = ModelCatalogFakeProvider(
        [],
        catalog=RuntimeModelCatalog((RuntimeModel(id="astra"),)),
    )
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(
            OpenAICodexProviderConfig(
                models=("static-model",),
                default_model="static-model",
                context_windows={"static-model": 272_000},
            ),
        ),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="static-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
        )
    )

    assert provider.catalog_calls == 0
    assert provider.discovery_calls == []
    assert session.context_window_tokens == 272_000
    assert session.provider_config("openai-codex") == settings.providers[0]


@pytest.mark.anyio
async def test_session_discovers_codex_inventory_while_another_provider_is_active(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tau_paths = TauPaths(home=tmp_path / ".tau")
    FileCredentialStore(tau_paths.home / "credentials.json").set_oauth(
        "openai-codex",
        OAuthCredential(
            access="access-token",
            refresh="refresh-token",
            expires=4_000_000_000,
            account_id="account-1",
        ),
    )
    discovered = ModelCatalogFakeProvider(
        [],
        catalog=RuntimeModelCatalog((RuntimeModel(id="astra", name="Astra"),)),
    )
    monkeypatch.setattr(
        coding_session_module, "create_model_provider", lambda *args, **kwargs: discovered
    )
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                models=("local-model",),
                default_model="local-model",
            ),
            OpenAICodexProviderConfig(models=("static-model",), default_model="static-model"),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="local-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    await session._refresh_codex_model_catalog()

    assert ModelChoice("openai-codex", "astra") in session.available_model_choices
    assert discovered.catalog_calls == 1
    assert discovered.closed is True


@pytest.mark.anyio
async def test_session_falls_back_when_live_model_limit_discovery_fails(
    tmp_path: Path,
) -> None:
    provider = ModelLimitsFakeProvider([], error=RuntimeError("catalog unavailable"))
    settings = ProviderSettings(
        default_provider="openai-codex",
        providers=(
            OpenAICodexProviderConfig(
                models=("gpt-5.6-sol",),
                default_model="gpt-5.6-sol",
                context_windows={"gpt-5.6-sol": 272_000},
            ),
        ),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="gpt-5.6-sol",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=settings,
        )
    )

    assert session.context_window_tokens == 272_000
    assert session.auto_compact_token_threshold == DEFAULT_AUTO_COMPACT_TOKEN_CAP
    # A user-set threshold above the configured window's limit is capped at it.
    session.set_auto_compact_token_threshold(300_000)
    assert session.auto_compact_token_threshold == 255_616
    assert session.context_window_source == "configured catalog"
    assert session.model_limits_discovery_error == "RuntimeError: catalog unavailable"


@pytest.mark.anyio
async def test_session_compacts_and_retries_once_after_context_overflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    large_prompt = "Collect context.\n" + ("old context " * 12_000)
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="First answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Second answer")),
            ],
            [assistant_error(message="This model's maximum context length was exceeded.")],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Overflow recovery summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Recovered answer")),
            ],
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    extension_events = _record_extension_events(session, monkeypatch)
    _first_events = await _collect_session_events(session.prompt(large_prompt))
    _second_events = await _collect_session_events(session.prompt("Keep this recent turn."))
    extension_events.clear()

    retry_events = await _collect_session_events(session.prompt("Trigger overflow."))
    entries = await storage.read_all()
    compactions = [entry for entry in entries if entry.type == "compaction"]

    assert len(compactions) == 1
    assert _model_summary(compactions[0].summary) == "Overflow recovery summary"
    assert compactions[0].tokens_before is not None
    assert compactions[0].tokens_before > 0
    assert any(
        getattr(event, "type", None) == "message_end"
        and getattr(getattr(event, "message", None), "text", None) == "Recovered answer"
        for event in retry_events
    )
    assert [
        _sent_summary(message.text) if index == 0 else message.text
        for index, message in enumerate(provider.calls[4][2][:4])
    ] == [
        "Previous conversation summary:\nOverflow recovery summary",
        "Keep this recent turn.",
        "Second answer",
        "Trigger overflow.",
    ]
    assert len(provider.calls[4][2]) == 4
    # The summary continues the conversation, without the entries it keeps.
    summary_request = provider.calls[3][2]
    assert "Do not call a tool or continue the work" in summary_request[-1].text
    assert [message.text for message in summary_request[:-1]] == [large_prompt, "First answer"]
    overflow_errors = [
        entry.message
        for entry in entries
        if entry.type == "message"
        and isinstance(entry.message, AssistantMessage)
        and entry.message.stop_reason == "error"
    ]
    assert len(overflow_errors) == 1
    extension_event_types = [getattr(event, "type", None) for event in extension_events]
    assert extension_event_types[-2:] == ["auto_retry_end", "agent_settled"]
    assert extension_event_types.count("agent_settled") == 1
    assert sum(isinstance(event, AgentSettledEvent) for event in retry_events) == 1


@pytest.mark.anyio
async def test_huggingface_automatic_route_stays_bare_and_records_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    created: list[tuple[str | None, HeaderObservingFakeProvider]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> HeaderObservingFakeProvider:
        del provider_config, credential_store, model, thinking_level
        provider = HeaderObservingFakeProvider(
            [
                [
                    assistant_start(model="deepseek-ai/DeepSeek-V4.1-Flash-1017"),
                    assistant_done(
                        message=AssistantMessage(
                            content="First answer", response_provider="openrouter"
                        )
                    ),
                ],
                [
                    assistant_start(model="deepseek-ai/DeepSeek-V4.1-Flash-1017"),
                    assistant_done(
                        message=AssistantMessage(
                            content="Second answer", response_provider="openrouter"
                        )
                    ),
                ],
            ],
            response_headers_observer,
            "openrouter",
        )
        created.append((inference_provider, provider))
        return provider

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface", models=(model,), default_model=model
    )
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(
        cwd=tmp_path,
        model=model,
        provider_name="huggingface",
        title="Routing test",
    )
    storage = JsonlSessionStorage(record.path)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=None,
            model=model,
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
            provider_name="huggingface",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
        )
    )

    await _collect_session_events(session.prompt("First"))
    await _collect_session_events(session.prompt("Second"))

    assert [route for route, _provider in created] == [None]
    assert [call[0] for call in created[0][1].calls] == [model, model]
    assert session.inference_provider == "openrouter"
    assert session.inference_provider_mode == "automatic"
    persisted = manager.get_session(record.id)
    assert persisted is not None
    assert persisted.inference_provider == "openrouter"
    assert persisted.inference_provider_mode == "automatic"
    assistants = [
        entry.message
        for entry in await storage.read_all()
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage)
    ]
    assert [message.response_provider for message in assistants] == [
        "openrouter",
        "openrouter",
    ]


@pytest.mark.anyio
async def test_deferred_index_preserves_automatic_observation_mode(tmp_path: Path) -> None:
    model = "moonshotai/Kimi-K3"
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = HeaderObservingFakeProvider([], None, "openrouter")
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface", models=(model,), default_model=model
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model=model,
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            session_id="deferred-index",
            session_manager=manager,
            provider_name="huggingface",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
            owns_initial_provider=True,
            index_on_first_persist=True,
        )
    )

    session._observe_response_headers({"x-inference-provider": "openrouter"})
    # A deferred session is indexed when its first message is saved.
    await session._persist_message(UserMessage(content="Continue"))

    record = manager.get_session("deferred-index")
    assert record is not None
    assert record.inference_provider == "openrouter"
    assert record.inference_provider_mode == "automatic"


@pytest.mark.anyio
async def test_huggingface_route_reset_clears_fixed_pin_without_learning_outbound_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = "moonshotai/Kimi-K3"
    created: list[tuple[str | None, object | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, model, thinking_level
        created.append((inference_provider, response_headers_observer))
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface", models=(model,), default_model=model
    )
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(
        cwd=tmp_path,
        model=model,
        provider_name="huggingface",
        inference_provider="deepinfra",
        inference_provider_mode="fixed",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model=model,
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
            provider_name="huggingface",
            inference_provider="deepinfra",
            inference_provider_mode="fixed",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
        )
    )

    assert created[-1][0] == "deepinfra"
    assert session.set_inference_provider(None) == "automatic"
    assert created[-1][0] is None
    observer = created[-1][1]
    assert callable(observer)
    observer({"X-Inference-Provider": "openrouter"})

    assert session.inference_provider == "openrouter"
    assert session.inference_provider_mode == "automatic"
    assert [route for route, _observer in created] == ["deepinfra", None]
    persisted = manager.get_session(record.id)
    assert persisted is not None
    assert persisted.inference_provider == "openrouter"
    assert persisted.inference_provider_mode == "automatic"


@pytest.mark.parametrize(
    ("status_code", "content", "expected"),
    [
        (429, [], True),
        (503, [], True),
        (400, [], False),
        (429, [TextContent(text="partial")], False),
    ],
)
def test_huggingface_route_failover_requires_retryable_pre_output_error(
    status_code: int,
    content: list[TextContent],
    expected: bool,
) -> None:
    message = AssistantMessage(
        content=content,
        stop_reason="error",
        diagnostics=[
            AssistantMessageDiagnostic(type="provider_error", details={"status_code": status_code})
        ],
    )

    assert is_retryable_huggingface_route_error(message) is expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("mode", "expected_outbound_route"),
    [("automatic", None), ("fixed", "deepinfra")],
)
async def test_huggingface_core_resume_uses_only_fixed_route_on_first_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    expected_outbound_route: str | None,
) -> None:
    model = "moonshotai/Kimi-K3"
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> HeaderObservingFakeProvider:
        del credential_store, model, thinking_level
        created.append((provider_config.name, inference_provider))  # type: ignore[attr-defined]
        return HeaderObservingFakeProvider(
            [
                [
                    assistant_start(model="moonshotai/Kimi-K3"),
                    assistant_done(message=AssistantMessage(content="Done")),
                ]
            ],
            response_headers_observer,
            "openrouter",
        )

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    source_cwd = tmp_path / "source"
    target_cwd = tmp_path / "target"
    source_cwd.mkdir()
    target_cwd.mkdir()
    source = manager.create_session(
        cwd=source_cwd,
        model="gpt-5",
        provider_name="openai",
    )
    target = manager.create_session(
        cwd=target_cwd,
        model=model,
        provider_name="huggingface",
        inference_provider="deepinfra",
        inference_provider_mode=mode,  # type: ignore[arg-type]
    )
    target_storage = JsonlSessionStorage(target.path)
    info = SessionInfoEntry(cwd=str(target_cwd))
    await target_storage.append(info)
    await target_storage.append(
        ModelChangeEntry(parent_id=info.id, model=model, provider="huggingface")
    )
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="huggingface",
                models=(model,),
                default_model=model,
            ),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(source.path),
            cwd=source_cwd,
            session_id=source.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
        )
    )
    created.clear()

    await session.resume(target.id)

    assert created == [("huggingface", expected_outbound_route)]
    assert session.inference_provider == "deepinfra"
    assert session.inference_provider_mode == mode

    await _collect_session_events(session.prompt("Continue"))

    expected_observation = "openrouter" if mode == "automatic" else "deepinfra"
    assert session.inference_provider == expected_observation
    persisted = manager.get_session(target.id)
    assert persisted is not None
    assert persisted.inference_provider == expected_observation
    assert persisted.inference_provider_mode == mode


@pytest.mark.anyio
async def test_huggingface_fixed_pin_does_not_fail_over(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = "moonshotai/Kimi-K3"
    created: list[str | None] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> FakeProvider:
        del provider_config, credential_store, model, thinking_level, response_headers_observer
        created.append(inference_provider)
        return FakeProvider(
            [
                [
                    AssistantErrorEvent(
                        reason="error",
                        error=AssistantMessage(
                            stop_reason="error",
                            error_message="Rate limit exceeded",
                            diagnostics=[
                                AssistantMessageDiagnostic(
                                    type="provider_error",
                                    details={"status_code": 429},
                                )
                            ],
                        ),
                    )
                ]
            ]
        )

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface",
        models=(model,),
        default_model=model,
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model=model,
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="huggingface",
            inference_provider="deepinfra",
            inference_provider_mode="fixed",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
            resource_paths=TauResourcePaths(
                root=tmp_path / ".tau",
                paths=TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"),
            ),
        )
    )

    events = await _collect_session_events(session.prompt("Continue the task"))

    assert created == ["deepinfra"]
    assert session.inference_provider == "deepinfra"
    assert session.inference_provider_mode == "fixed"
    assert not any(getattr(event, "type", None) == "auto_retry_start" for event in events)
    [agent_end] = [event for event in events if getattr(event, "type", None) == "agent_end"]
    assert agent_end.will_retry is False


@pytest.mark.anyio
async def test_huggingface_session_re_resolves_pin_on_model_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: list[tuple[str | None, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level, response_headers_observer
        created.append((model, inference_provider))
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface",
        models=("zai-org/GLM-5.2", "deepseek-ai/DeepSeek-V4-Flash"),
        default_model="zai-org/GLM-5.2",
        inference_providers={
            "zai-org/GLM-5.2": "deepinfra",
            "deepseek-ai/DeepSeek-V4-Flash": "fireworks-ai",
        },
    )
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(
        cwd=tmp_path,
        model="zai-org/GLM-5.2",
        provider_name="huggingface",
        inference_provider="deepinfra",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="zai-org/GLM-5.2",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=tmp_path,
            session_id=record.id,
            session_manager=manager,
            provider_name="huggingface",
            inference_provider="deepinfra",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
            resource_paths=TauResourcePaths(
                root=tmp_path / ".tau",
                paths=TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"),
            ),
        )
    )

    session.set_model("deepseek-ai/DeepSeek-V4-Flash")

    assert created == [
        ("zai-org/GLM-5.2", "deepinfra"),
        ("deepseek-ai/DeepSeek-V4-Flash", "fireworks-ai"),
    ]
    assert session.model == "deepseek-ai/DeepSeek-V4-Flash"
    assert session.inference_provider == "fireworks-ai"
    assert session.inference_provider_mode == "fixed"
    assert manager.get_session(record.id).inference_provider == "fireworks-ai"  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_startup_model_override_rebuilds_model_dependent_runtime_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: list[tuple[str | None, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
        response_headers_observer: object | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level, response_headers_observer
        created.append((model, inference_provider))
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    old_model = "zai-org/GLM-5.2"
    override_model = "deepseek-ai/DeepSeek-V4-Flash"
    provider_config = OpenAICompatibleProviderConfig(
        name="huggingface",
        models=(old_model, override_model),
        default_model=old_model,
        inference_providers={old_model: "deepinfra", override_model: "fireworks-ai"},
    )
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(ModelChangeEntry(model=old_model))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model=override_model,
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="huggingface",
            inference_provider="fireworks-ai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            runtime_provider_config=provider_config,
            resource_paths=TauResourcePaths(
                root=tmp_path / ".tau",
                paths=TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"),
            ),
        )
    )

    await session.apply_startup_model_override(override_model)

    assert session.model == override_model
    assert session.inference_provider == "fireworks-ai"
    assert created == [
        (old_model, "fireworks-ai"),
        (override_model, "fireworks-ai"),
    ]
    assert session._harness.config.provider is session._owned_providers[-1]


@pytest.mark.anyio
async def test_startup_model_override_rejects_model_without_cli_thinking_level(
    tmp_path: Path,
) -> None:
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner", "plain"),
        default_model="reasoner",
        thinking_levels=("low", "high"),
        thinking_models=("reasoner",),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            thinking_level_override="high",
        )
    )

    with pytest.raises(
        ProviderConfigError, match="Thinking modes are unavailable for openai:plain"
    ):
        await session.apply_startup_model_override("plain")

    assert session.model == "reasoner"
    assert session.thinking_level == "high"


@pytest.mark.anyio
async def test_session_switches_configured_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created_providers: list[SwitchableFakeProvider] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, model, thinking_level
        provider = SwitchableFakeProvider(provider_config)
        created_providers.append(provider)
        return provider

    isolate_home(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(name="openai"),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
        )
    )

    session.set_provider("local")

    assert session.provider_name == "local"
    assert session.model == "qwen"
    assert session.available_models == ("qwen", "llama")
    assert [(choice.provider_name, choice.model) for choice in session.available_model_choices] == [
        ("local", "qwen"),
        ("local", "llama"),
    ]
    assert len(created_providers) == 1

    session.set_provider("local")

    assert len(created_providers) == 2

    await session.aclose()
    await session.aclose()

    assert [provider.closed for provider in created_providers] == [True, True]
    assert [provider.close_calls for provider in created_providers] == [1, 1]


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["new", "resume", "replacement"])
async def test_session_adoption_transfers_all_runtime_provider_ownership(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    operation: str,
) -> None:
    from dataclasses import replace as dataclass_replace

    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    manager = SessionManager(tau_paths)
    cwd = tmp_path / "project"
    cwd.mkdir()
    record = manager.create_session(cwd=cwd, model="qwen", provider_name="local")
    resume_record = manager.create_session(cwd=cwd, model="qwen", provider_name="local")
    provider_config = OpenAICompatibleProviderConfig(
        name="local",
        base_url="http://localhost:11434/v1",
        api_key_env="LOCAL_API_KEY",
        models=("qwen",),
        default_model="qwen",
    )
    settings = ProviderSettings(
        default_provider="local",
        providers=(provider_config,),
    )
    created: list[SwitchableFakeProvider] = []

    def create_provider(
        config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, model, thinking_level
        provider = SwitchableFakeProvider(config)
        created.append(provider)
        return provider

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=cwd,
            session_id=record.id,
            session_manager=manager,
            provider_name="local",
            provider_settings=settings,
            runtime_provider_config=provider_config,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    if operation == "new":
        await session.new_session()
    elif operation == "resume":
        await session.resume(resume_record.id)
    else:
        replacement = await CodingSession.load(
            dataclass_replace(
                session._config,  # noqa: SLF001 - direct adoption ownership seam
                provider=session._harness.config.provider,  # noqa: SLF001
                storage=JsonlSessionStorage(resume_record.path),
                session_id=resume_record.id,
                extension_runtime=session.extension_runtime,
            )
        )
        await session._adopt_replacement(replacement, reason="branch")

    assert len(created) == 2
    assert tuple(session._owned_providers) == tuple(created)

    await session.aclose()
    await session.aclose()

    assert [provider.close_calls for provider in created] == [1, 1]


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["new", "resume", "replacement"])
@pytest.mark.parametrize("seam", ["outgoing_shutdown", "incoming_start"])
@pytest.mark.parametrize("failure", ["cancel", "error"])
async def test_aborted_replacement_closes_only_candidate_provider_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    operation: str,
    seam: str,
    failure: str,
) -> None:
    from dataclasses import replace as dataclass_replace

    from tau_coding.extensions.runtime import ExtensionRuntime

    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    manager = SessionManager(tau_paths)
    cwd = tmp_path / "project"
    cwd.mkdir()
    record = manager.create_session(cwd=cwd, model="qwen", provider_name="local")
    resume_record = manager.create_session(cwd=cwd, model="qwen", provider_name="local")
    provider_config = OpenAICompatibleProviderConfig(
        name="local",
        base_url="http://localhost:11434/v1",
        api_key_env="LOCAL_API_KEY",
        models=("qwen",),
        default_model="qwen",
    )
    settings = ProviderSettings(default_provider="local", providers=(provider_config,))
    candidate_close_started = asyncio.Event()
    release_candidate_close = asyncio.Event()
    created: list[SwitchableFakeProvider] = []

    class ControlledProvider(SwitchableFakeProvider):
        def __init__(self, config: object, *, block_on_close: bool) -> None:
            super().__init__(config)
            self.block_on_close = block_on_close

        async def aclose(self) -> None:
            self.closed = True
            self.close_calls += 1
            if self.block_on_close:
                candidate_close_started.set()
                await release_candidate_close.wait()

    def create_provider(
        config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> ControlledProvider:
        del credential_store, model, thinking_level
        provider = ControlledProvider(config, block_on_close=bool(created))
        created.append(provider)
        return provider

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=cwd,
            session_id=record.id,
            session_manager=manager,
            provider_name="local",
            provider_settings=settings,
            runtime_provider_config=provider_config,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )
    active_provider = created[0]
    old_runtime = session.extension_runtime
    replacement = None
    reason = operation
    if operation == "replacement":
        reason = "branch"
        replacement = await CodingSession.load(
            dataclass_replace(
                session._config,  # noqa: SLF001 - direct adoption ownership seam
                provider=session._harness.config.provider,  # noqa: SLF001
                storage=JsonlSessionStorage(resume_record.path),
                session_id=resume_record.id,
                extension_runtime=old_runtime,
            )
        )

    seam_entered = asyncio.Event()
    real_shutdown = old_runtime.emit_session_shutdown
    real_start = ExtensionRuntime.emit_session_start

    async def controlled_shutdown(event_reason: str) -> None:
        if seam == "outgoing_shutdown" and event_reason == reason:
            seam_entered.set()
            if failure == "error":
                raise RuntimeError("outgoing shutdown failed")
            await asyncio.Future()
        await real_shutdown(event_reason)  # type: ignore[arg-type]

    async def controlled_start(runtime: ExtensionRuntime, event_reason: str) -> None:
        if seam == "incoming_start" and runtime is not old_runtime and event_reason == reason:
            seam_entered.set()
            if failure == "error":
                raise RuntimeError("incoming start failed")
            await asyncio.Future()
        await real_start(runtime, event_reason)  # type: ignore[arg-type]

    monkeypatch.setattr(old_runtime, "emit_session_shutdown", controlled_shutdown)
    monkeypatch.setattr(ExtensionRuntime, "emit_session_start", controlled_start)

    if operation == "new":
        lifecycle = asyncio.create_task(session.new_session())
    elif operation == "resume":
        lifecycle = asyncio.create_task(session.resume(resume_record.id))
    else:
        assert replacement is not None
        lifecycle = asyncio.create_task(session._adopt_replacement(replacement, reason="branch"))

    await asyncio.wait_for(seam_entered.wait(), timeout=1.0)
    assert len(created) == 2
    candidate_provider = created[1]
    if failure == "cancel":
        assert lifecycle.cancel() is True
    await asyncio.wait_for(candidate_close_started.wait(), timeout=1.0)

    assert lifecycle.done() is False
    assert active_provider.close_calls == 0
    assert candidate_provider.close_calls == 1
    assert session._harness.config.provider is active_provider  # noqa: SLF001
    assert tuple(session._owned_providers) == (active_provider,)  # noqa: SLF001

    release_candidate_close.set()
    expected_error = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(expected_error):
        await asyncio.wait_for(lifecycle, timeout=1.0)

    assert active_provider.close_calls == 0
    assert candidate_provider.close_calls == 1
    await session.aclose()
    await session.aclose()
    assert [provider.close_calls for provider in created] == [1, 1]


@pytest.mark.anyio
async def test_failed_cross_provider_switch_preserves_active_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen",),
                default_model="qwen",
            ),
        ),
    )
    initial_provider = FakeProvider([])
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=initial_provider,
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "failed-switch.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
        )
    )
    before = (
        session.provider_name,
        session.model,
        session.thinking_level,
        session.inference_provider,
        session._harness.config.provider,
        tuple(session._owned_providers),
    )

    def fail_provider_creation(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("candidate unavailable")

    monkeypatch.setattr(coding_session_module, "create_model_provider", fail_provider_creation)

    with pytest.raises(ProviderConfigError, match="candidate unavailable"):
        session.set_model_choice(ModelChoice(provider_name="local", model="qwen"))

    assert (
        session.provider_name,
        session.model,
        session.thinking_level,
        session.inference_provider,
        session._harness.config.provider,
        tuple(session._owned_providers),
    ) == before


@pytest.mark.anyio
async def test_session_switch_uses_session_credential_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    FileCredentialStore(tau_paths.home / "credentials.json").set("openai", "stored-key")
    credential_store_paths: list[Path] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del provider_config, model, thinking_level
        assert credential_store is not None
        credential_store_paths.append(credential_store.path)
        return SwitchableFakeProvider(object())

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen",),
                default_model="qwen",
            ),
            OpenAICompatibleProviderConfig(name="openai", credential_name="openai"),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "switch-store-session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    session.set_provider("openai")

    assert credential_store_paths == [tau_paths.home / "credentials.json"]


@pytest.mark.anyio
async def test_available_model_choices_hide_unusable_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(name="openai"),
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    assert session.available_models == ()
    assert session.available_providers == ("local",)
    assert [(choice.provider_name, choice.model) for choice in session.available_model_choices] == [
        ("local", "qwen"),
        ("local", "llama"),
    ]


@pytest.mark.anyio
async def test_available_model_choices_include_stored_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    FileCredentialStore(tau_paths.home / "credentials.json").set("openai", "stored-key")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(OpenAICompatibleProviderConfig(name="openai", credential_name="openai"),),
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "stored-session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    assert session.available_providers == ("openai",)
    assert ("openai", "gpt-5.4") in [
        (choice.provider_name, choice.model) for choice in session.available_model_choices
    ]


@pytest.mark.anyio
async def test_cross_provider_preview_uses_previewed_models_and_thinking_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        providers=(
            OpenAICompatibleProviderConfig(
                name="provider-a",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("alpha",),
                default_model="alpha",
                thinking_levels=("off", "high"),
            ),
            OpenAICompatibleProviderConfig(
                name="provider-b",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("beta", "no-think"),
                default_model="beta",
                thinking_levels=("off", "low"),
                thinking_models=("beta",),
            ),
        ),
    )
    storage = JsonlSessionStorage(tmp_path / "preview.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="alpha",
            system="Test",
            storage=storage,
            cwd=tmp_path,
            provider_name="provider-a",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("provider-a"),
            extensions_enabled=False,
        )
    )
    before = await storage.read_all()
    assert session._provider_registry.effective("provider-b") is not None

    session.preview_model_choice(ModelChoice("provider-b", "no-think"))
    assert session.available_models == ("beta", "no-think")
    assert session.available_thinking_levels == ()
    assert "provider-b:no-think" in (session.thinking_unavailable_reason or "")
    assert "thinking_models" in (session.thinking_unavailable_reason or "")

    session.preview_model_choice(ModelChoice("provider-b", "beta"))
    assert session.available_thinking_levels == ("default", "off", "low")
    assert session.preview_thinking_level("low") == "Thinking mode: low"
    result = session.handle_command("/model beta")
    assert result.model_selection_provider == "provider-b"
    assert result.model_selection_model == "beta"
    unknown = session.handle_command("/model alpha")
    assert "Unknown model for provider provider-b: alpha" in (unknown.message or "")
    assert "Available models: beta, no-think" in (unknown.message or "")
    assert session._harness.config.model == "alpha"
    assert await storage.read_all() == before


@pytest.mark.anyio
async def test_a_session_that_persists_no_settings_writes_none_of_its_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As a child is given them: its parent's settings, merged with a model
    # (``runtime-only``) that a catalog reported while the parent ran.
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "runtime-only"),
                default_model="qwen",
                thinking_levels=("off", "high"),
            ),
        ),
    )
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "child.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
            persist_provider_settings=False,
        )
    )
    monkeypatch.setattr(
        coding_session_module, "create_model_provider", lambda *a, **k: FakeProvider([])
    )

    await session.select_provider_model(ModelChoice("local", "runtime-only"), persist_default=True)
    await session.set_thinking_level("high")
    session.preview_model_choice(ModelChoice("local", "qwen"))
    await _collect_session_events(session.prompt("hello"))
    with pytest.raises(ProviderConfigError, match="does not save"):
        session.toggle_scoped_model(ModelChoice("local", "qwen"))

    assert session.model == "qwen"
    assert not (tau_paths.home / "providers.json").exists()


@pytest.mark.anyio
async def test_preview_selection_commit_persists_durable_default_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
    )
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    storage = JsonlSessionStorage(tmp_path / "persist-default.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    def create_provider(*args: object, **kwargs: object) -> FakeProvider:
        del args, kwargs
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session.preview_model_choice(ModelChoice("local", "llama"))
    assert not (tau_paths.home / "providers.json").exists()

    await _collect_session_events(session.prompt("hello"))

    saved = json.loads((tau_paths.home / "providers.json").read_text(encoding="utf-8"))
    assert saved["default_provider"] == "local"
    assert saved["provider_preferences"]["local"]["default_model"] == "llama"

    # Exercise the write guard both with and without a runtime model change.
    def unexpected_save(*args: object, **kwargs: object) -> None:
        pytest.fail("An unchanged durable default must not be rewritten")

    monkeypatch.setattr(provider_config_module, "save_provider_settings", unexpected_save)
    await session.select_provider_model(ModelChoice("local", "qwen"), persist_default=False)
    session.preview_model_choice(ModelChoice("local", "llama"))
    await _collect_session_events(session.prompt("back to the durable model"))

    # Committing the already-durable, already-active model must not rewrite settings.
    before_commit = (tau_paths.home / "providers.json").stat().st_mtime_ns
    session.preview_model_choice(ModelChoice("local", "llama"))
    await _collect_session_events(session.prompt("again"))
    saved_again = json.loads((tau_paths.home / "providers.json").read_text(encoding="utf-8"))
    assert saved_again["provider_preferences"]["local"]["default_model"] == "llama"
    assert (tau_paths.home / "providers.json").stat().st_mtime_ns == before_commit


@pytest.mark.anyio
async def test_committed_preview_thinking_survives_restart_but_unsent_preview_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "llama"),
                default_model="qwen",
                thinking_levels=("off", "low", "high"),
                thinking_models=("qwen", "llama"),
                thinking_default="low",
                thinking_parameter="reasoning_effort",
                thinking_defaults={"qwen": "low"},
            ),
        ),
    )
    save_provider_settings(settings, paths)

    def config(name: str, current: ProviderSettings) -> CodingSessionConfig:
        provider = current.get_provider(current.default_provider)
        return CodingSessionConfig(
            provider=FakeProvider([]),
            model=provider.default_model,
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / f"{name}.jsonl"),
            cwd=tmp_path,
            provider_name=current.default_provider,
            provider_settings=current,
            resource_paths=TauResourcePaths(root=paths.home, paths=paths),
        )

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args, kwargs
        return ClosableFakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)

    unsent = await CodingSession.load(config("unsent", settings))
    unsent.preview_model_choice(ModelChoice("local", "llama"))
    assert unsent.preview_thinking_level("high") == "Thinking mode: high"
    # The explicit level belongs to llama. Switching away before sending must
    # restore qwen's preference rather than carrying or saving llama's choice.
    unsent.preview_model_choice(ModelChoice("local", "qwen"))
    assert unsent.thinking_level == "low"
    unsent.preview_model_choice(ModelChoice("local", "llama"))
    assert unsent.preview_thinking_level("high") == "Thinking mode: high"
    await unsent.aclose()

    unchanged = load_provider_settings(paths)
    unchanged_provider = unchanged.get_provider("local")
    assert unchanged_provider.default_model == "qwen"
    assert unchanged_provider.thinking_defaults == {"qwen": "low"}

    committed = await CodingSession.load(config("committed", unchanged))
    committed.preview_model_choice(ModelChoice("local", "llama"))
    assert committed.preview_thinking_level("high") == "Thinking mode: high"
    await _collect_session_events(committed.prompt("remember this selection"))
    await committed.aclose()

    saved = load_provider_settings(paths)
    saved_provider = saved.get_provider("local")
    assert saved_provider.default_model == "llama"
    assert saved_provider.thinking_defaults == {"qwen": "low", "llama": "high"}

    restarted = await CodingSession.load(config("restarted", saved))
    try:
        assert restarted.model == "llama"
        assert restarted.thinking_level == "high"

        # Preferences are restored immediately when switching between models
        # whose supported levels overlap.
        restarted.preview_model_choice(ModelChoice("local", "qwen"))
        assert restarted.thinking_level == "low"
        await _collect_session_events(restarted.prompt("use qwen"))
        restarted.preview_model_choice(ModelChoice("local", "llama"))
        assert restarted.thinking_level == "high"
        await _collect_session_events(restarted.prompt("use llama"))

        # A pending explicit choice cannot leak onto a model switched through
        # a non-preview API before the next prompt.
        assert restarted.preview_thinking_level("off") == "Thinking mode: off"
        await restarted.select_provider_model(ModelChoice("local", "qwen"), persist_default=False)
        await _collect_session_events(restarted.prompt("do not leak llama's choice"))
        unchanged_preferences = load_provider_settings(paths).get_provider("local")
        assert unchanged_preferences.thinking_defaults == {"qwen": "low", "llama": "high"}
    finally:
        await restarted.aclose()


@pytest.mark.anyio
async def test_model_switch_constructs_request_provider_with_remembered_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    provider_config = OpenAICompatibleProviderConfig(
        name="local",
        api_key_env="LOCAL_API_KEY",
        credential_name=None,
        models=("model-a", "model-b"),
        default_model="model-a",
        thinking_levels=("low", "high"),
        thinking_models=("model-a", "model-b"),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
        thinking_defaults={"model-a": "low", "model-b": "high"},
    )
    paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    settings = ProviderSettings(providers=(provider_config,))
    save_provider_settings(settings, paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="model-a",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "runtime-thinking.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=paths.home, paths=paths),
        )
    )
    constructed: list[tuple[str, str | None, ClosableFakeProvider]] = []

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args
        model = str(kwargs["model"])
        runtime = ClosableFakeProvider(
            [[assistant_start(model=model), assistant_done(message=AssistantMessage(content="ok"))]]
        )
        thinking_level = kwargs.get("thinking_level")
        assert thinking_level is None or isinstance(thinking_level, str)
        constructed.append((model, thinking_level, runtime))
        return runtime

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    try:
        session.preview_model_choice(ModelChoice("local", "model-b"))
        assert session.thinking_level == "high"
        assert constructed == []

        await _collect_session_events(session.prompt("use remembered thinking"))
        assert [(model, level) for model, level, _runtime in constructed] == [("model-b", "high")]
        assert len(constructed[0][2].calls) == 1
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_model_preview_thinking_coercion_does_not_save_a_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("reasoner", "plain"),
                default_model="reasoner",
                thinking_levels=("off", "high"),
                thinking_models=("reasoner",),
                thinking_default="off",
                thinking_parameter="reasoning_effort",
                thinking_defaults={"reasoner": "high"},
            ),
        ),
    )
    save_provider_settings(settings, paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "coerced.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=paths.home, paths=paths),
        )
    )

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args, kwargs
        return ClosableFakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session.preview_model_choice(ModelChoice("local", "plain"))
    assert session.thinking_level == "off"
    await _collect_session_events(session.prompt("use the plain model"))

    saved = load_provider_settings(paths).get_provider("local")
    assert saved.default_model == "plain"
    assert saved.thinking_defaults == {"reasoner": "high"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("active_model", "target_provider", "target_model"),
    [
        ("alpha", "provider-b", "beta"),
        ("other", "provider-a", "other"),
    ],
    ids=["cross-provider-existing-default", "reselect-active-startup-model"],
)
async def test_preview_selection_persists_full_default_choice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_model: str,
    target_provider: str,
    target_model: str,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        default_provider="provider-a",
        providers=(
            OpenAICompatibleProviderConfig(
                name="provider-a",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("alpha", "other"),
                default_model="alpha",
            ),
            OpenAICompatibleProviderConfig(
                name="provider-b",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("beta",),
                default_model="beta",
            ),
        ),
    )
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    save_provider_settings(settings, tau_paths)
    storage = JsonlSessionStorage(tmp_path / "persist-choice.jsonl")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model=active_model,
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="provider-a",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    def create_provider(*args: object, **kwargs: object) -> FakeProvider:
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    # Merely using a different startup model must remain per-invocation.
    await _collect_session_events(session.prompt("use the startup model"))
    await session.select_provider_model(
        ModelChoice("provider-a", active_model), persist_default=False
    )
    assert load_provider_settings(tau_paths).get_provider("provider-a").default_model == "alpha"
    before = await storage.read_all()
    session.preview_model_choice(ModelChoice(target_provider, target_model))
    assert load_provider_settings(tau_paths).default_provider == "provider-a"
    assert await storage.read_all() == before

    await _collect_session_events(session.prompt("commit this choice"))

    saved = load_provider_settings(tau_paths)
    assert saved.default_provider == target_provider
    assert saved.get_provider(target_provider).default_model == target_model
    assert session.provider_name == target_provider
    assert session.model == target_model
    if active_model == target_model:
        # Saving an explicit preference does not require a duplicate history entry.
        entries = await storage.read_all()
        assert [entry for entry in entries if entry.type == "model_change"] == [
            entry for entry in before if entry.type == "model_change"
        ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "other_choice", [ModelChoice("provider-a", "other"), ModelChoice("provider-b", "beta")]
)
async def test_preview_selection_reloads_default_changed_by_another_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_choice: ModelChoice
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        default_provider="provider-a",
        providers=(
            OpenAICompatibleProviderConfig(
                name="provider-a",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("alpha", "other"),
                default_model="alpha",
            ),
            OpenAICompatibleProviderConfig(
                name="provider-b",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("beta",),
                default_model="beta",
            ),
        ),
    )
    paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    save_provider_settings(settings, paths)
    sessions = [
        await CodingSession.load(
            CodingSessionConfig(
                provider=FakeProvider([]),
                model="alpha",
                system="You are Tau.",
                storage=JsonlSessionStorage(tmp_path / f"session-{index}.jsonl"),
                cwd=tmp_path,
                provider_name="provider-a",
                provider_settings=settings,
                resource_paths=TauResourcePaths(root=paths.home, paths=paths),
            )
        )
        for index in range(2)
    ]

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        return ClosableFakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    first, second = sessions
    try:
        await second.select_provider_model(other_choice)
        changed = load_provider_settings(paths)
        assert changed.default_provider == other_choice.provider_name
        assert changed.get_provider(other_choice.provider_name).default_model == other_choice.model

        first.preview_model_choice(ModelChoice("provider-a", "alpha"))
        await _collect_session_events(first.prompt("restore my explicit preference"))

        saved = load_provider_settings(paths)
        assert saved.default_provider == "provider-a"
        assert saved.get_provider("provider-a").default_model == "alpha"
    finally:
        for session in sessions:
            await session.aclose()


@pytest.mark.anyio
async def test_preview_selection_commits_only_at_next_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "llama"),
                default_model="qwen",
                thinking_levels=("off", "high"),
                thinking_models=("llama",),
            ),
        ),
        scoped_models=(
            ScopedModelConfig(provider="local", model="qwen"),
            ScopedModelConfig(provider="local", model="llama"),
        ),
    )
    storage = JsonlSessionStorage(tmp_path / "preview.jsonl")
    config = CodingSessionConfig(
        provider=FakeProvider([]),
        model="qwen",
        system="You are Tau.",
        storage=storage,
        cwd=tmp_path,
        provider_name="local",
        provider_settings=settings,
        runtime_provider_config=settings.get_provider("local"),
    )
    session = await CodingSession.load(config)
    before = await storage.read_all()
    constructed: list[str] = []

    def create_provider(*args: object, **kwargs: object) -> FakeProvider:
        del args
        constructed.append(str(kwargs["model"]))
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    assert session.preview_cycle_scoped_model() == ModelChoice("local", "llama")
    assert session.preview_cycle_thinking_level() == "Thinking mode: high"
    assert session.model == "llama"
    assert session.thinking_level == "high"
    assert session.state.model == "qwen"
    assert await storage.read_all() == before
    assert constructed == []

    await _collect_session_events(session.prompt("hello"))
    entries = await storage.read_all()
    assert constructed == ["llama", "llama"]
    assert [
        (entry.type, getattr(entry, "model", getattr(entry, "thinking_level", "")))
        for entry in entries
        if entry.type in {"model_change", "thinking_level_change"}
    ][-2:] == [
        ("model_change", "llama"),
        ("thinking_level_change", "high"),
    ]
    assert session.state.model == "llama"

    # An invalid candidate must not send with the previous model or lose the
    # pending choice; the user can retry once the provider is available.
    session.preview_model_choice(ModelChoice("local", "qwen"))
    assert session.thinking_level == "off"
    before_failure = await storage.read_all()

    def fail_provider(*args: object, **kwargs: object) -> FakeProvider:
        del args, kwargs
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(coding_session_module, "create_model_provider", fail_provider)
    with pytest.raises(Exception, match="provider unavailable"):
        await _collect_session_events(session.prompt("retry later"))
    assert await storage.read_all() == before_failure
    assert session.has_pending_selection
    assert session.model == "qwen"
    assert session.state.model == "llama"

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    await _collect_session_events(session.prompt("retry now"))
    entries = await storage.read_all()
    assert session.state.thinking_level == "off"
    assert [
        (entry.type, getattr(entry, "thinking_level", None))
        for entry in entries
        if entry.type in {"model_change", "thinking_level_change"}
    ][-2:] == [
        ("model_change", None),
        ("thinking_level_change", "off"),
    ]


@pytest.mark.anyio
async def test_session_toggles_and_cycles_scoped_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
        scoped_models=(ScopedModelConfig(provider="local", model="qwen"),),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "scoped-session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    llama = ModelChoice(provider_name="local", model="llama")
    scoped = session.toggle_scoped_model(llama)
    choice = session.cycle_scoped_model()
    saved = json.loads((tau_paths.home / "providers.json").read_text(encoding="utf-8"))

    assert [(item.provider_name, item.model) for item in scoped] == [
        ("local", "qwen"),
        ("local", "llama"),
    ]
    assert choice == llama
    assert session.model == "llama"
    assert saved["scoped_models"] == [
        {"provider": "local", "model": "qwen"},
        {"provider": "local", "model": "llama"},
    ]

    session.toggle_scoped_model(llama)
    session.toggle_scoped_model(ModelChoice(provider_name="local", model="qwen"))
    with pytest.raises(ProviderConfigError) as cycled:
        session.cycle_scoped_model()
    with pytest.raises(ProviderConfigError) as previewed:
        session.preview_cycle_scoped_model()
    assert str(cycled.value) == str(previewed.value) == "No starred models."


@requires_posix_shell
@pytest.mark.anyio
async def test_session_resume_preserves_shell_command_prefix(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    second_storage = JsonlSessionStorage(second_record.path)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            shell_command_prefix="shopt -s expand_aliases\nalias greet='printf resumed-alias'",
        )
    )
    await second_storage.append(SessionInfoEntry(cwd=str(second_record.cwd)))
    await second_storage.append(ModelChangeEntry(model="fake"))

    await session.resume(second_record.id)
    result = await session.run_terminal_command("greet", add_to_context=False)

    assert result.output == "resumed-alias"


@pytest.mark.anyio
async def test_session_resume_preserves_cli_append_system_prompt_paths(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    second_storage = JsonlSessionStorage(second_record.path)
    append_paths = (tmp_path / "team-rules.md",)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            cli_append_system_prompt_paths=append_paths,
        )
    )
    await second_storage.append(SessionInfoEntry(cwd=str(second_record.cwd)))
    await second_storage.append(ModelChangeEntry(model="fake"))

    await session.resume(second_record.id)

    assert session.cli_append_system_prompt_paths == append_paths


@pytest.mark.anyio
async def test_session_resume_preserves_thinking_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    first_record = manager.create_session(
        cwd=first_cwd, model="reasoner", provider_name="openai", title="First"
    )
    second_record = manager.create_session(
        cwd=second_cwd, model="reasoner", provider_name="openai", title="Second"
    )
    provider_config = _thinking_override_provider_config(thinking_defaults={"reasoner": "low"})
    settings = ProviderSettings(providers=(provider_config,))
    second_storage = JsonlSessionStorage(second_record.path)
    info = SessionInfoEntry(cwd=str(second_record.cwd))
    model = ModelChangeEntry(parent_id=info.id, model="reasoner", provider="openai")
    await second_storage.append(info)
    await second_storage.append(model)
    await second_storage.append(ThinkingLevelChangeEntry(parent_id=model.id, thinking_level="low"))
    constructed_thinking: list[object] = []

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args
        constructed_thinking.append(kwargs.get("thinking_level"))
        return ClosableFakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            thinking_level_override="high",
        )
    )

    await session.resume(second_record.id)

    assert session.thinking_level == "high"
    assert session._config.thinking_level_override == "high"
    assert constructed_thinking[-1] == "high"


@pytest.mark.anyio
async def test_session_resumes_indexed_session(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    first_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_cwd = tmp_path / "second"
    second_cwd.mkdir(parents=True)
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    first_storage = JsonlSessionStorage(first_record.path)
    second_storage = JsonlSessionStorage(second_record.path)
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Second answer")),
            ]
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=first_storage,
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
        )
    )
    info_entry = SessionInfoEntry(cwd=str(second_record.cwd))
    model_entry = ModelChangeEntry(parent_id=info_entry.id, model="fake")
    user_entry = MessageEntry(parent_id=model_entry.id, message=UserMessage(content="Earlier"))
    await second_storage.append(info_entry)
    await second_storage.append(model_entry)
    await second_storage.append(user_entry)
    await second_storage.append(
        MessageEntry(parent_id=user_entry.id, message=AssistantMessage(content="Restored"))
    )

    message = await session.resume(second_record.id)
    _events = await _collect_session_events(session.prompt("Continue."))

    assert message == f"Resumed session: {second_record.id}"
    assert session.session_id == second_record.id
    assert session.cwd == second_record.cwd
    assert [item.text for item in session.messages[:2]] == ["Earlier", "Restored"]
    _assert_messages(
        provider.calls[0][2],
        [
            UserMessage(content="Earlier"),
            AssistantMessage(content="Restored"),
            UserMessage(content="Continue."),
        ],
    )
    # The replacement session's persistence listener must be detached on
    # adoption, or every message after resume is persisted twice.
    entries = await second_storage.read_all()
    persisted_texts = [entry.message.text for entry in entries if entry.type == "message"]
    assert persisted_texts == ["Earlier", "Restored", "Continue.", "Second answer"]


@pytest.mark.anyio
async def test_session_toggle_scoped_model_preserves_newer_provider_file_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    monkeypatch.setenv("REMOTE_API_KEY", "remote-key")
    tau_paths = TauPaths(home=tmp_path / "tau-home", agents_home=tmp_path / "agents-home")
    loaded_settings = ProviderSettings(
        default_provider="local",
        providers=(
            OpenAICompatibleProviderConfig(
                name="local",
                api_key_env="LOCAL_API_KEY",
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
        scoped_models=(ScopedModelConfig(provider="local", model="qwen"),),
    )
    newer_settings = ProviderSettings(
        default_provider="local",
        providers=(
            loaded_settings.get_provider("local"),
            OpenAICompatibleProviderConfig(
                name="remote",
                api_key_env="REMOTE_API_KEY",
                models=("sonnet",),
                default_model="sonnet",
            ),
        ),
        scoped_models=(
            ScopedModelConfig(provider="local", model="qwen"),
            ScopedModelConfig(provider="remote", model="sonnet"),
        ),
    )
    save_provider_settings(newer_settings, tau_paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="qwen",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "scoped-session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=loaded_settings,
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    session.toggle_scoped_model(ModelChoice(provider_name="local", model="llama"))

    saved = coding_session_module.load_provider_settings(tau_paths)
    assert saved.get_provider("remote").default_model == "sonnet"
    assert saved.scoped_models == (
        ScopedModelConfig(provider="local", model="qwen"),
        ScopedModelConfig(provider="remote", model="sonnet"),
        ScopedModelConfig(provider="local", model="llama"),
    )


@pytest.mark.anyio
async def test_session_set_model_rejects_model_not_declared_for_provider(tmp_path: Path) -> None:
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("gpt-5",),
        default_model="gpt-5",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
        )
    )

    with pytest.raises(
        coding_session_module.ProviderConfigError,
        match="Model is not configured for provider openai: gpt-5.5",
    ):
        session.set_model("gpt-5.5")

    assert session.model == "gpt-5"


@pytest.mark.anyio
async def test_session_load_falls_back_when_persisted_model_does_not_match_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(SessionInfoEntry(cwd=str(tmp_path)))
    await storage.append(ModelChangeEntry(model="gpt-5"))
    provider_config = OpenAICodexProviderConfig(
        models=("gpt-5.5",),
        default_model="gpt-5.5",
    )

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5.5",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=ProviderSettings(
                default_provider="openai-codex",
                providers=(provider_config,),
            ),
            runtime_provider_config=provider_config,
        )
    )

    assert session.state.model == "gpt-5"
    assert session.model == "gpt-5.5"
    assert created == [("openai-codex", "gpt-5.5")]


@pytest.mark.anyio
async def test_session_set_model_persists_default_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("gpt-5", "gpt-5-mini"),
        default_model="gpt-5",
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    session.set_model("gpt-5-mini")

    saved = coding_session_module.load_provider_settings(tau_paths)
    assert saved.default_provider == "openai"
    assert saved.get_provider("openai").default_model == "gpt-5-mini"


@pytest.mark.anyio
async def test_session_set_model_choice_persists_default_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
    )
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )
    created.clear()

    session.set_model_choice(ModelChoice(provider_name="local", model="llama"))

    saved = coding_session_module.load_provider_settings(tau_paths)
    assert saved.default_provider == "local"
    assert saved.get_provider("local").default_model == "llama"
    assert created == [("local", "llama")]


@pytest.mark.anyio
async def test_session_set_model_choice_switches_provider_model_directly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_API_KEY", "local-key")
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen", "llama"),
                default_model="qwen",
            ),
        ),
        scoped_models=(
            ScopedModelConfig(provider="openai", model="gpt-5"),
            ScopedModelConfig(provider="local", model="llama"),
        ),
    )
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )
    created.clear()

    choice = session.cycle_scoped_model()

    assert choice == ModelChoice(provider_name="local", model="llama")
    assert session.provider_name == "local"
    assert session.model == "llama"
    assert created == [("local", "llama")]


@pytest.mark.anyio
async def test_session_set_model_preserves_newer_provider_file_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    loaded_provider = OpenAICompatibleProviderConfig(
        name="openai",
        models=("gpt-5", "gpt-5-mini"),
        default_model="gpt-5",
    )
    newer_settings = ProviderSettings(
        default_provider="openai",
        providers=(
            loaded_provider,
            OpenAICompatibleProviderConfig(
                name="openrouter",
                api_key_env="OPENROUTER_API_KEY",
                credential_name="openrouter",
                models=("openai/gpt-5.5",),
                default_model="openai/gpt-5.5",
                headers={"X-Title": "Tau"},
            ),
        ),
        scoped_models=(ScopedModelConfig(provider="openrouter", model="openai/gpt-5.5"),),
    )
    save_provider_settings(newer_settings, tau_paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(loaded_provider,)),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    session.set_model("gpt-5-mini")

    saved = coding_session_module.load_provider_settings(tau_paths)
    assert saved.get_provider("openai").default_model == "gpt-5-mini"
    assert saved.get_provider("openrouter").headers == {"X-Title": "Tau"}
    assert saved.scoped_models == (
        ScopedModelConfig(provider="openrouter", model="openai/gpt-5.5"),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("owns_initial_provider", [False, True])
async def test_session_new_session_uses_default_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, owns_initial_provider: bool
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    current_record = manager.create_session(
        cwd=tmp_path,
        model="openai/gpt-5.5",
        provider_name="openrouter",
    )
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                models=("openai/gpt-5.5",),
                default_model="openai/gpt-5.5",
            ),
        ),
    )
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        inference_provider: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level, inference_provider
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    old_provider = SwitchableFakeProvider(settings.get_provider("openrouter"))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=old_provider,
            owns_initial_provider=owns_initial_provider,
            model="openai/gpt-5.5",
            system="You are Tau.",
            storage=JsonlSessionStorage(current_record.path),
            cwd=current_record.cwd,
            session_id=current_record.id,
            session_manager=manager,
            provider_name="openrouter",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openrouter"),
        )
    )
    created.clear()

    message = await session.new_session()

    assert message.startswith("Started new session: ")
    assert session.provider_name == "openai"
    assert session.model == "gpt-5"
    assert manager.get_session(session.session_id) is None
    assert created == [("openai", "gpt-5")]
    assert session.provider is not old_provider
    assert session.provider.config.name == "openai"


async def _session_on_openai_with_openrouter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    persist_provider_settings: bool = True,
    extension_paths: tuple[Path, ...] = (),
) -> tuple[CodingSession, SessionManager, TauPaths]:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    tau_paths = TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents")
    manager = SessionManager(tau_paths)
    record = manager.create_session(cwd=tmp_path, model="gpt-5", provider_name="openai")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
                thinking_levels=("low", "high"),
                thinking_models=("gpt-5",),
            ),
            OpenAICompatibleProviderConfig(
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                models=("openai/gpt-5.5",),
                default_model="openai/gpt-5.5",
            ),
        ),
    )
    monkeypatch.setattr(
        coding_session_module,
        "create_model_provider",
        lambda provider_config, **_kwargs: SwitchableFakeProvider(provider_config),
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=SwitchableFakeProvider(settings.get_provider("openai")),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            cwd=record.cwd,
            session_id=record.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
            persist_provider_settings=persist_provider_settings,
            extension_paths=extension_paths,
            extensions_enabled=False,
        )
    )
    return session, manager, tau_paths


@pytest.mark.anyio
async def test_session_new_session_starts_on_a_pending_model_pick(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model picked in the TUI but not yet sent a prompt carries into /new."""
    session, manager, tau_paths = await _session_on_openai_with_openrouter(monkeypatch, tmp_path)
    session.preview_model_choice(ModelChoice("openrouter", "openai/gpt-5.5"))

    await session.new_session()

    assert (session.provider_name, session.model) == ("openrouter", "openai/gpt-5.5")
    assert session.provider.config.name == "openrouter"
    # The pick is the default, as the next prompt would have made it, and the
    # new session is still unindexed until its first message.
    saved = load_provider_settings(tau_paths)
    assert saved.default_provider == "openrouter"
    assert manager.get_session(session.session_id) is None


@pytest.mark.anyio
async def test_session_new_session_starts_on_a_pending_pick_when_choices_are_not_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With saving switched off, the pick still carries into /new, unsaved."""
    session, _manager, tau_paths = await _session_on_openai_with_openrouter(
        monkeypatch, tmp_path, persist_provider_settings=False
    )
    session.preview_model_choice(ModelChoice("openrouter", "openai/gpt-5.5"))

    await session.new_session()

    assert (session.provider_name, session.model) == ("openrouter", "openai/gpt-5.5")
    assert session.provider.config.name == "openrouter"
    assert load_provider_settings(tau_paths).default_provider != "openrouter"


@pytest.mark.anyio
async def test_session_new_session_starts_on_a_pending_extension_provider_pick(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pending pick of an extension-registered provider carries into /new.

    Such a provider is not in the provider settings, so it is not saved as the
    default, and /new must not look it up there.
    """
    extension = tmp_path / "local_provider.py"
    extension.write_text(
        """
from tau_coding.extensions import DynamicProvider, OpenAICompatibleTransport, ProviderModel


def setup_loop(tau):
    tau.register_provider(DynamicProvider(
        id="local",
        display_name="Local",
        models=(ProviderModel("reasoner"), ProviderModel("tiny")),
        default_model="tiny",
        transport=OpenAICompatibleTransport(base_url="http://example.test/v1"),
    ))
""".lstrip(),
        encoding="utf-8",
    )
    session, _manager, tau_paths = await _session_on_openai_with_openrouter(
        monkeypatch, tmp_path, extension_paths=(extension,)
    )
    made = FakeProvider([])

    async def create_dynamic(provider: DynamicProvider, **kwargs: object) -> FakeProvider:
        return made

    monkeypatch.setattr(coding_session_module, "create_dynamic_model_provider", create_dynamic)
    session.preview_model_choice(ModelChoice("local", "reasoner"))

    await session.new_session()

    assert (session.provider_name, session.model) == ("local", "reasoner")
    assert session.provider is made
    assert load_provider_settings(tau_paths).default_provider != "local"


@pytest.mark.anyio
async def test_session_new_session_starts_on_a_pending_thinking_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A thinking level picked but not yet sent a prompt carries into /new."""
    session, _manager, _tau_paths = await _session_on_openai_with_openrouter(monkeypatch, tmp_path)
    session.preview_thinking_level("low")
    session.preview_thinking_level("high")

    await session.new_session()

    assert session.thinking_level == "high"
    assert not session.has_pending_selection


@pytest.mark.anyio
async def test_session_new_session_is_indexed_after_first_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    current_record = manager.create_session(cwd=tmp_path, model="fake", provider_name="fake")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
        ),
    )

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> FakeProvider:
        del provider_config, credential_store, model, thinking_level
        return FakeProvider(
            [
                [
                    assistant_start(model="gpt-5"),
                    assistant_done(message=AssistantMessage(content="Done")),
                ],
                [
                    assistant_start(model="gpt-5"),
                    assistant_done(message=AssistantMessage(content="Greeting")),
                ],
            ]
        )

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(current_record.path),
            cwd=current_record.cwd,
            session_id=current_record.id,
            session_manager=manager,
            provider_name="fake",
            provider_settings=settings,
        )
    )

    _message = await session.new_session()
    pending_id = session.session_id

    assert pending_id is not None
    assert manager.get_session(pending_id) is None
    assert all(record.id != pending_id for record in manager.list_sessions(tmp_path))

    _events = await _collect_session_events(session.prompt("Hello"))
    await session.wait_for_session_name()

    indexed = manager.get_session(pending_id)
    assert indexed is not None
    assert indexed.provider_name == "openai"
    assert indexed.model == "gpt-5"
    assert indexed.title == "Greeting"
    assert indexed.path.exists()


@pytest.mark.anyio
async def test_session_name_indexes_pending_session_without_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    current_record = manager.create_session(cwd=tmp_path, model="fake", provider_name="fake")
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
        ),
    )

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> FakeProvider:
        del provider_config, credential_store, model, thinking_level
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(current_record.path),
            cwd=current_record.cwd,
            session_id=current_record.id,
            session_manager=manager,
            provider_name="fake",
            provider_settings=settings,
        )
    )

    _message = await session.new_session()
    pending_id = session.session_id

    assert pending_id is not None
    assert manager.get_session(pending_id) is None

    result = session.handle_command("/name Customer bugfix")
    assert result.session_name == "Customer bugfix"
    renamed = await session.set_session_name(result.session_name)

    indexed = manager.get_session(pending_id)
    assert result.message == "Session renamed: Customer bugfix"
    assert renamed == "Customer bugfix"
    assert indexed is not None
    assert indexed.title == "Customer bugfix"
    assert indexed.provider_name == "openai"
    assert indexed.model == "gpt-5"
    assert indexed.path.exists()
    assert await JsonlSessionStorage(indexed.path).read_all()


@pytest.mark.anyio
async def test_session_resume_uses_target_session_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    first_cwd.mkdir()
    first_record = manager.create_session(
        cwd=first_cwd,
        model="gpt-5",
        provider_name="openai",
        title="First",
    )
    second_cwd = tmp_path / "second"
    second_cwd.mkdir(parents=True)
    second_record = manager.create_session(
        cwd=second_cwd,
        model="qwen",
        provider_name="local",
        title="Second",
    )
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen",),
                default_model="qwen",
            ),
        ),
    )
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    second_storage = JsonlSessionStorage(second_record.path)
    await second_storage.append(SessionInfoEntry(cwd=str(second_record.cwd)))
    await second_storage.append(ModelChangeEntry(model="qwen"))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
        )
    )
    created.clear()

    await session.resume(second_record.id)

    assert session.provider_name == "local"
    assert session.model == "qwen"
    assert created == [("local", "qwen")]


@pytest.mark.anyio
async def test_session_resume_missing_provider_preserves_active_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    first_cwd.mkdir()
    first_record = manager.create_session(
        cwd=first_cwd,
        model="gpt-5",
        provider_name="openai",
        title="First",
    )
    second_cwd = tmp_path / "second"
    second_cwd.mkdir(parents=True)
    second_record = manager.create_session(
        cwd=second_cwd,
        model="qwen",
        provider_name=None,
        title="Legacy second",
    )
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen",),
                default_model="qwen",
            ),
        ),
    )
    created: list[tuple[str, str | None]] = []

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, thinking_level
        created.append((provider_config.name, model))  # type: ignore[attr-defined]
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    second_storage = JsonlSessionStorage(second_record.path)
    await second_storage.append(SessionInfoEntry(cwd=str(second_record.cwd)))
    await second_storage.append(ModelChangeEntry(model="qwen"))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
        )
    )
    created.clear()

    await session.resume(second_record.id)

    assert session.provider_name == "openai"
    assert session.model == "gpt-5"
    assert created == [("openai", "gpt-5"), ("openai", "gpt-5")]


@pytest.mark.anyio
async def test_session_resume_rejects_incompatible_provider_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    first_cwd.mkdir()
    first_record = manager.create_session(
        cwd=first_cwd,
        model="gpt-5",
        provider_name="openai",
        title="First",
    )
    second_cwd = tmp_path / "second"
    second_cwd.mkdir(parents=True)
    second_record = manager.create_session(
        cwd=second_cwd,
        model="gpt-5.5",
        provider_name="local",
        title="Bad second",
    )
    settings = ProviderSettings(
        default_provider="openai",
        providers=(
            OpenAICompatibleProviderConfig(
                name="openai",
                models=("gpt-5",),
                default_model="gpt-5",
            ),
            OpenAICompatibleProviderConfig(
                name="local",
                base_url="http://localhost:11434/v1",
                api_key_env="LOCAL_API_KEY",
                models=("qwen",),
                default_model="qwen",
            ),
        ),
    )

    def create_provider(
        provider_config: object,
        *,
        credential_store: FileCredentialStore | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> SwitchableFakeProvider:
        del credential_store, model, thinking_level
        return SwitchableFakeProvider(provider_config)

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="gpt-5",
            system="You are Tau.",
            storage=JsonlSessionStorage(first_record.path),
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=settings.get_provider("openai"),
        )
    )

    with pytest.raises(
        ProviderConfigError,
        match="Model is not configured for provider local: gpt-5.5",
    ):
        await session.resume(second_record.id)

    assert session.provider_name == "openai"
    assert session.model == "gpt-5"


@pytest.mark.anyio
async def test_session_context_usage_recalculates_after_resume(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    first_cwd = tmp_path / "first"
    first_cwd.mkdir()
    first_record = manager.create_session(cwd=first_cwd, model="fake", title="First")
    second_cwd = tmp_path / "second"
    second_cwd.mkdir(parents=True)
    second_record = manager.create_session(cwd=second_cwd, model="fake", title="Second")
    first_storage = JsonlSessionStorage(first_record.path)
    second_storage = JsonlSessionStorage(second_record.path)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=first_storage,
            cwd=first_record.cwd,
            session_id=first_record.id,
            session_manager=manager,
        )
    )
    before_resume_usage = session.context_usage
    info_entry = SessionInfoEntry(cwd=str(second_record.cwd))
    model_entry = ModelChangeEntry(parent_id=info_entry.id, model="fake")
    user_entry = MessageEntry(
        parent_id=model_entry.id,
        message=UserMessage(content="Earlier " * 20),
    )
    await second_storage.append(info_entry)
    await second_storage.append(model_entry)
    await second_storage.append(user_entry)
    await second_storage.append(
        MessageEntry(
            parent_id=user_entry.id,
            message=AssistantMessage(content="Restored " * 20),
        )
    )

    _message = await session.resume(second_record.id)
    after_resume_usage = session.context_usage

    assert before_resume_usage.message_count == 0
    assert after_resume_usage.message_count == 2
    assert after_resume_usage.total_tokens > before_resume_usage.total_tokens
    assert session.context_token_estimate == after_resume_usage.total_tokens


def test_custom_prompt_template_retains_precedence_over_other_commands(tmp_path: Path) -> None:
    session = CodingSession(
        _config(tmp_path, FakeProvider([]), JsonlSessionStorage(tmp_path / "session.jsonl")),
        state=object(),  # type: ignore[arg-type]
        harness=object(),  # type: ignore[arg-type]
        last_parent_id=None,
        prompt_templates=(
            PromptTemplate(name="new", path=tmp_path / "new.md", content="Custom workflow"),
        ),
    )

    result = session.handle_command("/new")

    assert result.handled is False
    assert session.expand_prompt_text("/new") == "Custom workflow"


def test_minimal_commands_are_handled(tmp_path: Path) -> None:
    session = CodingSession(
        _config(tmp_path, FakeProvider([]), JsonlSessionStorage(tmp_path / "session.jsonl")),
        state=object(),  # type: ignore[arg-type]
        harness=object(),  # type: ignore[arg-type]
        last_parent_id=None,
    )

    assert session.handle_command("hello").handled is False
    assert session.handle_command("/new").new_session_requested is True
    assert session.handle_command("/clear").handled is False
    assert session.handle_command("/quit").exit_requested is True
    assert session.handle_command("/exit").exit_requested is True
    assert session.handle_command("/unknown").handled is False


def _thinking_override_provider_config(  # noqa: D103
    thinking_defaults: dict[str, str] | None = None,
) -> OpenAICompatibleProviderConfig:
    return OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner",),
        default_model="reasoner",
        thinking_levels=("off", "low", "high"),
        thinking_models=("reasoner",),
        thinking_default="low",
        thinking_parameter="reasoning_effort",
        thinking_defaults=thinking_defaults or {},  # type: ignore[arg-type]
    )


@pytest.mark.anyio
async def test_prepared_provider_uses_resumed_thinking_for_first_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = _thinking_override_provider_config(thinking_defaults={"reasoner": "low"})
    storage = JsonlSessionStorage(tmp_path / "resumed.jsonl")
    info = SessionInfoEntry(id="info", cwd=str(tmp_path))
    model = ModelChangeEntry(
        id="model",
        parent_id=info.id,
        provider="openai",
        model="reasoner",
    )
    thinking = ThinkingLevelChangeEntry(
        id="thinking",
        parent_id=model.id,
        thinking_level="high",
    )
    for entry in (
        info,
        model,
        thinking,
        LeafEntry(parent_id=thinking.id, entry_id=thinking.id),
    ):
        await storage.append(entry)

    runtime = ClosableFakeProvider(
        [
            [
                assistant_start(model="reasoner"),
                assistant_done(message=AssistantMessage(content="ok")),
            ]
        ]
    )
    constructed: list[tuple[str | None, str | None, ClosableFakeProvider]] = []

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args
        model_name = kwargs.get("model")
        thinking_level = kwargs.get("thinking_level")
        assert model_name is None or isinstance(model_name, str)
        assert thinking_level is None or isinstance(thinking_level, str)
        constructed.append((model_name, thinking_level, runtime))
        return runtime

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=None,
            model="reasoner",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(
                default_provider="openai",
                providers=(provider_config,),
            ),
        )
    )
    try:
        assert session.thinking_level == "high"
        assert constructed == [("reasoner", "high", runtime)]
        assert session.provider is runtime

        await _collect_session_events(session.prompt("use resumed thinking"))

        assert len(runtime.calls) == 1
        assert constructed == [("reasoner", "high", runtime)]
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_prepared_provider_uses_thinking_override_for_first_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = _thinking_override_provider_config(thinking_defaults={"reasoner": "low"})
    runtime = ClosableFakeProvider(
        [
            [
                assistant_start(model="reasoner"),
                assistant_done(message=AssistantMessage(content="ok")),
            ]
        ]
    )
    constructed: list[tuple[str | None, str | None, ClosableFakeProvider]] = []

    def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        del args
        model_name = kwargs.get("model")
        thinking_level = kwargs.get("thinking_level")
        assert model_name is None or isinstance(model_name, str)
        assert thinking_level is None or isinstance(thinking_level, str)
        constructed.append((model_name, thinking_level, runtime))
        return runtime

    monkeypatch.setattr(coding_session_module, "create_model_provider", create_provider)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=None,
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "override.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(
                default_provider="openai",
                providers=(provider_config,),
            ),
            thinking_level_override="high",
        )
    )
    try:
        assert session.thinking_level == "high"
        assert constructed == [("reasoner", "high", runtime)]
        assert session.provider is runtime

        await _collect_session_events(session.prompt("use override thinking"))

        assert len(runtime.calls) == 1
        assert constructed == [("reasoner", "high", runtime)]
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_new_session_initial_thinking_respects_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = _thinking_override_provider_config(thinking_defaults={"reasoner": "low"})
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            thinking_level_override="high",
        )
    )

    # The override beats the remembered per-model default ("low").
    assert session.thinking_level == "high"
    await session._ensure_session_initialized()
    entries = await JsonlSessionStorage(tmp_path / "session.jsonl").read_all()
    thinking_entries = [entry for entry in entries if entry.type == "thinking_level_change"]
    assert thinking_entries[0].thinking_level == "high"


@pytest.mark.anyio
async def test_thinking_override_does_not_change_default_without_explicit_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    paths = TauPaths(home=tmp_path / ".tau")
    provider_config = _thinking_override_provider_config(thinking_defaults={"reasoner": "low"})
    settings = ProviderSettings(providers=(provider_config,))
    save_provider_settings(settings, paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            thinking_level_override="high",
            resource_paths=TauResourcePaths(root=paths.home, paths=paths),
        )
    )

    await _collect_session_events(session.prompt("do not save the override"))
    assert load_provider_settings(paths).get_provider("openai").thinking_defaults == {
        "reasoner": "low"
    }

    # An explicit same-as-effective choice is user intent, even though the
    # one-run override already made this the active level.
    assert session.preview_thinking_level("high") == "Thinking mode: high"
    await _collect_session_events(session.prompt("save my explicit choice"))
    assert load_provider_settings(paths).get_provider("openai").thinking_defaults == {
        "reasoner": "high"
    }


@pytest.mark.anyio
async def test_default_thinking_override_survives_a_switch_to_a_model_without_levels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    paths = TauPaths(home=tmp_path / ".tau")
    provider_config = OpenAICompatibleProviderConfig(
        name="openai",
        models=("reasoner", "plain"),
        default_model="reasoner",
        thinking_levels=("off", "low", "high"),
        thinking_models=("reasoner",),
        thinking_parameter="reasoning_effort",
    )
    settings = ProviderSettings(providers=(provider_config,))
    save_provider_settings(settings, paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=settings,
            runtime_provider_config=provider_config,
            thinking_level_override="default",
            resource_paths=TauResourcePaths(root=paths.home, paths=paths),
        )
    )
    session.set_model("plain")

    assert session.model == "plain"
    assert session.available_thinking_levels == ()


@pytest.mark.anyio
async def test_resumed_session_thinking_override_is_ephemeral(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = _thinking_override_provider_config()
    storage_path = tmp_path / "session.jsonl"

    def config(thinking_level_override: object = None) -> CodingSessionConfig:
        return CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="You are Tau.",
            storage=JsonlSessionStorage(storage_path),
            cwd=tmp_path,
            provider_name="openai",
            provider_settings=ProviderSettings(providers=(provider_config,)),
            thinking_level_override=thinking_level_override,  # type: ignore[arg-type]
        )

    first = await CodingSession.load(config())
    assert first.thinking_level == "low"
    await first._ensure_session_initialized()

    resumed = await CodingSession.load(config(thinking_level_override="high"))
    assert resumed.thinking_level == "high"

    # The override is ephemeral: a later resume without it uses the stored level.
    plain = await CodingSession.load(config())
    assert plain.thinking_level == "low"

    # Resuming with an unsupported override is a strict error, not a fallback.
    with pytest.raises(ProviderConfigError, match='Thinking mode "medium" is not available'):
        await CodingSession.load(config(thinking_level_override="medium"))


@pytest.mark.anyio
async def test_thinking_override_unsupported_level_raises_on_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)
    provider_config = _thinking_override_provider_config()

    with pytest.raises(ProviderConfigError, match='Thinking mode "medium" is not available'):
        await CodingSession.load(
            CodingSessionConfig(
                provider=FakeProvider([]),
                model="reasoner",
                system="You are Tau.",
                storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
                cwd=tmp_path,
                provider_name="openai",
                provider_settings=ProviderSettings(providers=(provider_config,)),
                thinking_level_override="medium",
            )
        )


def _dynamic_thinking_override_config(
    tmp_path: Path,
    *,
    thinking_level_override: object,
) -> CodingSessionConfig:
    extension = tmp_path / "dynamic_provider.py"
    extension.write_text(
        """
from tau_coding.extensions import DynamicProvider, OpenAICompatibleTransport, ProviderModel


def setup_loop(tau):
    tau.register_provider(DynamicProvider(
        id="local",
        display_name="Local",
        models=(ProviderModel("reasoner", thinking_levels=("off", "high")),),
        default_model="reasoner",
        transport=OpenAICompatibleTransport(base_url="http://example.test/v1"),
    ))
""".lstrip(),
        encoding="utf-8",
    )
    return CodingSessionConfig(
        provider=None,
        model="reasoner",
        system="You are Tau.",
        storage=JsonlSessionStorage(tmp_path / "dynamic-session.jsonl"),
        cwd=tmp_path,
        provider_name="local",
        requested_provider="local",
        requested_model="reasoner",
        provider_settings=ProviderSettings(),
        extension_paths=(extension,),
        extensions_enabled=False,
        thinking_level_override=thinking_level_override,  # type: ignore[arg-type]
    )


@pytest.mark.anyio
async def test_dynamic_provider_accepts_supported_thinking_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)

    session = await CodingSession.load(
        _dynamic_thinking_override_config(tmp_path, thinking_level_override="high")
    )

    assert session.thinking_level == "high"
    assert session.available_thinking_levels == ("off", "high")
    await session.aclose()


@pytest.mark.anyio
async def test_reselect_active_dynamic_model_does_not_persist_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = await CodingSession.load(
        _dynamic_thinking_override_config(tmp_path, thinking_level_override=None)
    )

    def unexpected_save(*args: object, **kwargs: object) -> None:
        pytest.fail("Dynamic model choices must not be saved as durable defaults")

    monkeypatch.setattr(coding_session_module, "save_default_provider_model", unexpected_save)
    try:
        result = await session.select_provider_model(ModelChoice("local", "reasoner"))
        assert not result.changed
        assert not (tmp_path / ".tau" / "providers.json").exists()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_pending_dynamic_reselection_does_not_persist_after_provider_removal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def create_provider(*args: object, **kwargs: object) -> ClosableFakeProvider:
        return ClosableFakeProvider([])

    def unexpected_save(*args: object, **kwargs: object) -> None:
        pytest.fail("Removed dynamic providers must not be saved as durable defaults")

    monkeypatch.setattr(coding_session_module, "create_dynamic_model_provider", create_provider)
    monkeypatch.setattr(coding_session_module, "save_default_provider_model", unexpected_save)
    session = await CodingSession.load(
        _dynamic_thinking_override_config(tmp_path, thinking_level_override=None)
    )
    try:
        original_provider = session.provider
        session.preview_model_choice(ModelChoice("local", "reasoner"))
        (tmp_path / "dynamic_provider.py").write_text(
            "def setup_loop(tau):\n    pass\n", encoding="utf-8"
        )
        await session.reload()
        assert session.has_pending_selection
        assert session._active_dynamic_provider is None

        await _collect_session_events(session.prompt("keep using the active runtime"))

        assert session.provider is original_provider
        assert session.model == "reasoner"
        assert not session.has_pending_selection
        assert not (tmp_path / ".tau" / "providers.json").exists()
    finally:
        await session.aclose()


@pytest.mark.anyio
async def test_dynamic_provider_rejects_unsupported_thinking_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_home(monkeypatch, tmp_path)

    with pytest.raises(
        ProviderConfigError,
        match=(
            r'Thinking mode "max" is not available for local:reasoner\. '
            r"Available modes: off, high"
        ),
    ):
        await CodingSession.load(
            _dynamic_thinking_override_config(tmp_path, thinking_level_override="max")
        )


@pytest.mark.anyio
async def test_session_reports_a_prompt_cache_miss_after_earlier_cache_hits(
    tmp_path: Path,
) -> None:
    def reply(text: str, usage: Usage) -> list[AssistantMessageEvent]:
        message = AssistantMessage(content=text, provider="llama", model="fake", usage=usage)
        return [assistant_start(model="fake"), assistant_done(message=message)]

    provider = FakeProvider(
        [
            reply("warm", Usage(input=20_000)),
            reply("hit", Usage(input=300, cache_read=20_000)),
            reply("miss", Usage(input=20_600)),
        ]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )

    quiet = [
        *(await _collect_session_events(session.prompt("one"))),
        *(await _collect_session_events(session.prompt("two"))),
    ]
    third = await _collect_session_events(session.prompt("three"))

    assert not any(isinstance(event, PromptCacheMissEvent) for event in quiet)
    misses = [event for event in third if isinstance(event, PromptCacheMissEvent)]
    assert misses == [PromptCacheMissEvent(provider="llama", model="fake", prompt_tokens=20_600)]


@pytest.mark.anyio
async def test_session_switch_does_not_inherit_prompt_cache_history(tmp_path: Path) -> None:
    def reply(text: str, usage: Usage) -> list[AssistantMessageEvent]:
        message = AssistantMessage(content=text, provider="llama", model="fake", usage=usage)
        return [assistant_start(model="fake"), assistant_done(message=message)]

    provider = FakeProvider(
        [reply("hit", Usage(input=100, cache_read=20_000)), reply("cold", Usage(input=20_600))]
    )
    session = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "session.jsonl"))
    )
    await _collect_session_events(session.prompt("one"))

    replacement = await CodingSession.load(
        _config(tmp_path, provider, JsonlSessionStorage(tmp_path / "other.jsonl"))
    )
    await session._adopt_replacement(replacement, reason="branch")  # noqa: SLF001
    events = await _collect_session_events(session.prompt("two"))

    assert not any(isinstance(event, PromptCacheMissEvent) for event in events)


@pytest.mark.anyio
async def test_session_notifies_when_its_request_waits_for_a_concurrency_limited_provider(
    tmp_path: Path,
) -> None:
    from dataclasses import replace as dataclass_replace

    from tau_coding.extensions.api import NotifyLevel, StderrUiBridge
    from tau_coding.request_gate import ConcurrencyLimitedProvider, RequestQueued, _notify

    class RecordingNotifications(StderrUiBridge):
        def __init__(self) -> None:
            self.notices: list[str] = []

        def notify(self, message: str, level: NotifyLevel = "info") -> None:
            self.notices.append(message)

    class HeldProvider:
        def __init__(self) -> None:
            self.release = asyncio.Event()

        def stream_response(self, **kwargs: object) -> AsyncIterator[AssistantMessageEvent]:
            async def iterator() -> AsyncIterator[AssistantMessageEvent]:
                yield assistant_start()
                await self.release.wait()
                yield assistant_done(message=AssistantMessage(content="held"))

            return iterator()

    held = HeldProvider()
    other_session = ConcurrencyLimitedProvider(held, provider_name="llama", limit=1)
    gated = ConcurrencyLimitedProvider(
        FakeProvider([[assistant_start(), assistant_done(message=AssistantMessage(content="ok"))]]),
        provider_name="llama",
        limit=1,
    )
    session = await CodingSession.load(
        dataclass_replace(
            _config(tmp_path, gated, JsonlSessionStorage(tmp_path / "session.jsonl")),
            session_id="session-1",
        )
    )
    ui = RecordingNotifications()
    session.extension_runtime.set_ui_bridge(ui)

    # Another session's request holds the only slot, so this session's prompt waits.
    blocker = other_session.stream_response(
        model="fake", system="", messages=[], tools=[], session_id="session-2"
    )
    await anext(blocker)
    prompt = asyncio.create_task(_collect_session_events(session.prompt("hello")))
    for _ in range(20):
        await asyncio.sleep(0)
    # Notices about other sessions' requests are not this session's to show.
    _notify(RequestQueued(provider_name="llama", session_id="session-2", limit=1, ahead=1))

    assert ui.notices == ["Waiting for llama: 1 request ahead (max_concurrent_requests=1)"]
    assert not prompt.done()

    held.release.set()
    _ = [event async for event in blocker]
    await asyncio.wait_for(prompt, timeout=5)
    await session.aclose()
    _notify(RequestQueued(provider_name="llama", session_id="session-1", limit=1, ahead=1))
    assert len(ui.notices) == 1


@pytest.mark.anyio
async def test_session_switch_keeps_a_single_queued_request_notice(tmp_path: Path) -> None:
    from dataclasses import replace as dataclass_replace

    from tau_coding.extensions.api import NotifyLevel, StderrUiBridge
    from tau_coding.request_gate import ConcurrencyLimitedProvider, RequestQueued, _notify

    class RecordingNotifications(StderrUiBridge):
        def __init__(self) -> None:
            self.notices: list[str] = []

        def notify(self, message: str, level: NotifyLevel = "info") -> None:
            self.notices.append(message)

    gated = ConcurrencyLimitedProvider(FakeProvider([]), provider_name="llama", limit=1)
    session = await CodingSession.load(
        dataclass_replace(
            _config(tmp_path, gated, JsonlSessionStorage(tmp_path / "session.jsonl")),
            session_id="session-1",
        )
    )
    replacement = await CodingSession.load(
        dataclass_replace(
            _config(tmp_path, gated, JsonlSessionStorage(tmp_path / "other.jsonl")),
            session_id="session-2",
        )
    )
    await session._adopt_replacement(replacement, reason="branch")  # noqa: SLF001
    ui = RecordingNotifications()
    session.extension_runtime.set_ui_bridge(ui)

    _notify(RequestQueued(provider_name="llama", session_id="session-2", limit=1, ahead=1))

    assert ui.notices == ["Waiting for llama: 1 request ahead (max_concurrent_requests=1)"]
    await session.aclose()


@pytest.mark.anyio
async def test_terminal_command_output_is_buffered_like_a_tool_result(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))

    result = await session.run_terminal_command("seq 1 100000", add_to_context=True)

    # The loop's record of the output, and the copy the workspace kept, which
    # is the one the marker sends the model to.
    [buffer] = list((tmp_path / "session.outputs").iterdir())
    assert buffer.read_text().splitlines()[-1] == "100000"
    kept = tmp_path / "session.exec" / "outputs" / "bash-terminal-command.txt"
    assert kept.read_text() == buffer.read_text()
    assert result.output.startswith(
        "[Output cut: 100,000 lines, middle omitted, see marker below.]\n1\n2\n"
    )
    assert f"full output: {kept}. Page it with read offset/limit or grep it.]" in result.output
    assert result.output.endswith("\n99999\n100000\n") and "\n5000\n" not in result.output
    assert len((tmp_path / "session.jsonl").read_text()) < 100_000


@pytest.mark.anyio
async def test_adopted_session_binds_the_tool_result_hook_to_itself(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    session = await CodingSession.load(_config(tmp_path, FakeProvider([]), storage))
    replacement = await CodingSession.load(
        _config(tmp_path, FakeProvider([]), JsonlSessionStorage(tmp_path / "next.jsonl"))
    )

    await session._adopt_replacement(replacement, reason="new")  # noqa: SLF001

    hook = session._harness.config.after_tool_call  # noqa: SLF001
    assert hook == session._after_tool_call  # noqa: SLF001
    before = session._harness.config.before_tool_call  # noqa: SLF001
    assert before == session._refuse_unproductive_call  # noqa: SLF001
    await session.aclose()


def _fetch_tool(text: str) -> AgentTool:
    async def fetch(
        tool_call_id: object,
        arguments: object,
        signal: object = None,
        on_update: object = None,
    ) -> AgentToolResult:
        return AgentToolResult(content=[TextContent(text=text)])

    return AgentTool(
        name="fetch",
        label="Fetch",
        description="Return a large document.",
        parameters={"type": "object"},
        execute_fn=fetch,
    )


@pytest.mark.anyio
async def test_session_buffers_an_oversized_tool_result_beside_the_session(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tool_call = ToolCall(id="call-1", name="fetch", arguments={})
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content=assistant_content("Fetching.", [tool_call]),
                        stop_reason="toolUse",
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    output = "\n".join(f"event {i}" for i in range(100_000))
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            tools=[_fetch_tool(output)],
        )
    )

    await _collect_session_events(session.prompt("Fetch it."))

    [buffer] = list((tmp_path / "session.outputs").iterdir())
    assert buffer.name == "fetch-call-1.txt"
    assert buffer.read_text() == output
    [result] = [m for m in provider.calls[1][2] if m.role == "toolResult"]
    assert "event 99999" in result.text and "event 0\n" in result.text
    assert "event 5000\n" not in result.text
    assert f"full output: {buffer}" in result.text
    assert len(result.text) < 60_000
    assert "event 5000\n" not in (tmp_path / "session.jsonl").read_text()


@pytest.mark.anyio
async def test_session_auto_compacts_at_next_turn_start_when_threshold_is_exceeded(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    large_prompt = "Explain sessions.\n" + ("old context " * 12_000)
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="First answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Second answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Generated automatic summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Third answer")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=1,
        )
    )
    _first_events = await _collect_session_events(session.prompt(large_prompt))

    _second_events = await _collect_session_events(session.prompt("Continue."))
    # Over the threshold now, but the session is idle: nothing is summarized
    # until the next turn is about to send the context again.
    assert len(provider.calls) == 2
    assert not [entry for entry in await storage.read_all() if entry.type == "compaction"]
    _third_events = await _collect_session_events(session.prompt("Next."))

    entries = await storage.read_all()
    compactions = [entry for entry in entries if entry.type == "compaction"]

    assert len(compactions) == 1
    assert _model_summary(compactions[0].summary) == "Generated automatic summary"
    assert compactions[0].replaces_entry_ids == []
    assert compactions[0].first_kept_entry_id in session.state.context_entry_ids
    assert compactions[0].tokens_before is not None
    assert compactions[0].tokens_before > 0
    assert "Explain sessions." in provider.calls[2][2][0].content
    _assert_messages(
        provider.calls[3][2],
        [
            UserMessage(content=f"Previous conversation summary:\n{compactions[0].summary}"),
            UserMessage(content="Continue."),
            AssistantMessage(content="Second answer"),
            UserMessage(content="Next."),
        ],
    )


@pytest.mark.anyio
async def test_session_continue_auto_compacts_before_the_run_not_after(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(
        MessageEntry(id="old", message=UserMessage(content="Old " + ("context " * 12_000)))
    )
    await storage.append(
        MessageEntry(id="answer", parent_id="old", message=AssistantMessage(content="Answer"))
    )
    await storage.append(
        MessageEntry(id="user", parent_id="answer", message=UserMessage(content="Continue me"))
    )
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Continue summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Continued")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=1,
        )
    )

    _events = await _collect_session_events(session.continue_())

    # One summary before the run, and none after it although the context is
    # still over the threshold.
    assert len(provider.calls) == 2
    # The summary is asked of the live conversation: same system prompt.
    assert provider.calls[0][1] == provider.calls[1][1]
    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert [_model_summary(entry.summary) for entry in compactions] == ["Continue summary"]


@pytest.mark.anyio
async def test_session_auto_compacts_between_turns_of_a_long_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # An unattended run is one prompt and many tool turns: a threshold checked
    # only at prompt start let it grow until the provider refused it.
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    tool_call = ToolCall(id="call-1", name="fetch", arguments={})
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="First answer")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(
                    message=AssistantMessage(
                        content=assistant_content("Fetching.", [tool_call]),
                        stop_reason="toolUse",
                    )
                ),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Mid-run summary")),
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Done")),
            ],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.",
            storage=storage,
            cwd=tmp_path,
            # The fetch is buffered down to a window, so the threshold sits just
            # above the first prompt rather than counting on the whole result.
            tools=[_fetch_tool("fetched " * 6_000)],
            auto_compact_token_threshold=37_000,
        )
    )
    extension_events = _record_extension_events(session, monkeypatch)
    _first_events = await _collect_session_events(
        session.prompt("Explain.\n" + ("old context " * 12_000))
    )
    assert not [entry for entry in await storage.read_all() if entry.type == "compaction"]
    extension_events.clear()

    events = await _collect_session_events(session.prompt("Fetch it."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert [_model_summary(entry.summary) for entry in compactions] == ["Mid-run summary"]
    assert provider.calls[2][1] == provider.calls[1][1]
    sent = provider.calls[3][2]
    assert _sent_summary(sent[0].text) == "Previous conversation summary:\nMid-run summary"
    assert [message.role for message in sent[1:]] == ["user", "assistant", "toolResult"]
    assert sent[1].text == "Fetch it."
    assert [getattr(event, "type", None) for event in events].count("compaction_end") == 1
    types = [getattr(event, "type", None) for event in extension_events]
    assert types.index("compaction_start") < types.index("compaction_end")
    assert types.index("compaction_end") < types.index("agent_end")
    # The harness kept every message of the run, after the compaction too.
    assert session.messages[-1].text == "Done"


@pytest.mark.anyio
async def test_queue_prompt_queues_only_while_the_agent_is_running(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    # Idle: the message is refused, and no turn starts for it.
    assert await session.queue_prompt("Too early", streaming_behavior="steer") == QueuePromptResult(
        "refused"
    )
    assert provider.calls == []
    assert session.messages == ()

    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()
    assert await session.queue_prompt("Steer", streaming_behavior="steer") == QueuePromptResult(
        "queued"
    )
    assert await session.queue_prompt(
        "Follow up", streaming_behavior="follow_up"
    ) == QueuePromptResult("queued")
    assert session.queue_update_event() == QueueUpdateEvent(
        steering=("Steer",), follow_up=("Follow up",)
    )
    provider.release.set()
    await task

    assert await session.queue_prompt(
        "Too late", streaming_behavior="follow_up"
    ) == QueuePromptResult("refused")
    texts = [message.text for message in session.messages if isinstance(message, UserMessage)]
    assert texts == ["Hello", "Steer", "Follow up"]


@pytest.mark.anyio
async def test_queue_prompt_refuses_once_the_run_has_read_its_queues_for_the_last_time(
    tmp_path: Path,
) -> None:
    # The agent still reports running while its `agent_end` event is handled.
    # A message queued then would stay in the queue with no run to deliver it.
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [[assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Hi"))]]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    at_agent_end: list[tuple[bool, bool, QueuePromptResult]] = []

    async for event in session.prompt("Hello"):
        if getattr(event, "type", None) == "agent_end":
            at_agent_end.append(
                (
                    session.is_running,
                    session.can_queue_messages,
                    await session.queue_prompt("Too late", streaming_behavior="follow_up"),
                )
            )

    assert at_agent_end == [(True, False, QueuePromptResult("refused"))]
    assert session.queue_update_event() == QueueUpdateEvent()
    assert len(provider.calls) == 1


@pytest.mark.anyio
async def test_queue_prompt_refuses_when_the_agent_stops_during_input_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent can stop while hooks are awaited; that must not start a turn."""
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    in_hook = asyncio.Event()
    leave_hook = asyncio.Event()
    run_input_hooks = session.extension_runtime.run_input_hooks

    async def slow_input_hooks(text: str, **kwargs: object) -> InputHookOutcome:
        if text == "Late steer":
            in_hook.set()
            await leave_hook.wait()
        return await run_input_hooks(text, **kwargs)

    monkeypatch.setattr(session.extension_runtime, "run_input_hooks", slow_input_hooks)

    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()
    queueing = asyncio.create_task(session.queue_prompt("Late steer", streaming_behavior="steer"))
    await in_hook.wait()
    provider.release.set()
    await task
    calls_after_run = len(provider.calls)
    leave_hook.set()

    assert await queueing == QueuePromptResult("refused", prepared_text="Late steer")
    assert len(provider.calls) == calls_after_run
    assert session.queue_update_event() == QueueUpdateEvent()
    texts = [message.text for message in session.messages if isinstance(message, UserMessage)]
    assert texts == ["Hello"]


@pytest.mark.anyio
async def test_queue_prompt_refusal_after_input_hooks_starts_a_turn_without_rerunning_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused message's hooks and expansion ran; its turn must not repeat them.

    A hook can log, count, or rewrite, and expanding an expanded prompt can
    expand it further, so a second pass would act twice on one message.
    """
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    in_hook = asyncio.Event()
    leave_hook = asyncio.Event()
    hooked: list[tuple[str, object]] = []
    expanded: list[str] = []

    async def rewriting_input_hooks(text: str, **kwargs: object) -> InputHookOutcome:
        hooked.append((text, kwargs.get("source")))
        if text == "Late steer":
            in_hook.set()
            await leave_hook.wait()
        return InputHookOutcome(handled=False, text=f"hooked({text})")

    def nesting_expansion(text: str) -> str:
        expanded.append(text)
        return f"expanded({text})"

    monkeypatch.setattr(session.extension_runtime, "run_input_hooks", rewriting_input_hooks)
    monkeypatch.setattr(session, "expand_prompt_text", nesting_expansion)

    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()
    queueing = asyncio.create_task(
        session.queue_prompt("Late steer", streaming_behavior="steer", source="extension")
    )
    await in_hook.wait()
    provider.release.set()
    await task
    leave_hook.set()
    refused = await queueing
    assert refused == QueuePromptResult("refused", prepared_text="expanded(hooked(Late steer))")
    assert refused.prepared_text is not None

    # The agent is still stopped, so offering the prepared text again is
    # refused again, and the text comes back as it went in.
    assert (
        await session.queue_prompt(
            refused.prepared_text, streaming_behavior="steer", source="extension", prepared=True
        )
        == refused
    )
    events = await _collect_session_events(
        session.prompt(refused.prepared_text, source="extension", prepared=True)
    )

    assert hooked == [("Hello", "interactive"), ("Late steer", "extension")]
    assert expanded == ["hooked(Hello)", "hooked(Late steer)"]
    assert isinstance(events[-1], AgentSettledEvent)
    reloaded = await JsonlSessionStorage(tmp_path / "session.jsonl").read_all()
    user_entries = [
        entry
        for entry in reloaded
        if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage)
    ]
    assert [(entry.message.text, entry.delivery, entry.source) for entry in user_entries] == [
        ("expanded(hooked(Hello))", "prompt", "interactive"),
        ("expanded(hooked(Late steer))", "prompt", "extension"),
    ]


@pytest.mark.anyio
async def test_queue_prompt_queues_prepared_text_without_running_input_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A message refused once can be queued with a later agent run as it is."""
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    hooked: list[str] = []
    run_input_hooks = session.extension_runtime.run_input_hooks

    async def recording_input_hooks(text: str, **kwargs: object) -> InputHookOutcome:
        hooked.append(text)
        return await run_input_hooks(text, **kwargs)

    monkeypatch.setattr(session.extension_runtime, "run_input_hooks", recording_input_hooks)

    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()
    result = await session.queue_prompt("Prepared steer", streaming_behavior="steer", prepared=True)
    assert result == QueuePromptResult("queued")
    assert session.queue_update_event().steering == ("Prepared steer",)
    provider.release.set()
    await task

    assert hooked == ["Hello"]


@pytest.mark.anyio
async def test_queued_messages_persist_as_own_entries_marked_with_delivery_and_source(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = WaitingProvider()
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    task = asyncio.create_task(_collect_session_events(session.prompt("Hello")))
    await provider.started.wait()
    await _collect_session_events(session.prompt("Human steer", streaming_behavior="steer"))
    session.queue_steering_message("Extension steer")
    await _collect_session_events(session.prompt("Human follow-up", streaming_behavior="follow_up"))
    session.queue_follow_up_message("Extension follow-up")
    provider.release.set()
    await task

    reloaded = await JsonlSessionStorage(tmp_path / "session.jsonl").read_all()
    user_entries = [
        entry
        for entry in reloaded
        if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage)
    ]
    assert [(entry.message.text, entry.delivery, entry.source) for entry in user_entries] == [
        ("Hello", "prompt", "interactive"),
        ("Human steer", "steer", "interactive"),
        ("Extension steer", "steer", "extension"),
        ("Human follow-up", "follow_up", "interactive"),
        ("Extension follow-up", "follow_up", "extension"),
    ]
    assistant_entries = [
        entry
        for entry in reloaded
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage)
    ]
    assert all(entry.delivery is None and entry.source is None for entry in assistant_entries)
    assert session._message_origins == {}


def test_message_entry_origin_fields_are_omitted_when_unset() -> None:
    line = entry_to_json_line(MessageEntry(message=UserMessage(content="hi")))
    assert "delivery" not in line
    assert "source" not in line


@pytest.mark.anyio
async def test_session_compaction_on_a_small_window_lands_under_the_threshold(
    tmp_path: Path,
) -> None:
    # Run 8: with a 34k threshold and 20k of recent context always kept, each
    # compaction left the context over the threshold, so it ran again every turn.
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    parent: str | None = None
    for index in range(20):
        role_message = (
            UserMessage(content=f"ask {index} " + "word " * 1_600)
            if index % 2 == 0
            else AssistantMessage(content=f"answer {index} " + "word " * 1_600)
        )
        await storage.append(MessageEntry(id=f"m{index}", parent_id=parent, message=role_message))
        parent = f"m{index}"
    provider = FakeProvider(
        [
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="S"))],
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Ok"))],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            # The system prompt and tools are kept by every compaction.
            system="You are Tau.\n" + "rule " * 9_600,
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=34_000,
        )
    )
    assert session.context_token_estimate > 34_000

    await _collect_session_events(session.prompt("Next."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert session.context_token_estimate < 34_000 * 3 // 4


@pytest.mark.anyio
async def test_compaction_leaves_half_threshold_headroom(tmp_path: Path) -> None:
    # A kept tail plus the system prompt and summary can reach most of a small
    # threshold, and then every few turns compact again.
    threshold = 34_000
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    entries: list[AgentMessage] = [UserMessage(content="Implement the module.")]
    for index in range(12):
        call = ToolCall(id=f"call-{index}", name="read", arguments={"path": f"f{index}.py"})
        entries.append(
            AssistantMessage(content=assistant_content(f"step {index} " + "plan " * 1_600, [call]))
        )
        entries.append(
            ToolResultMessage(
                tool_call_id=f"call-{index}", tool_name="read", content="line " * 1_600
            )
        )
    entries.append(AssistantMessage(content="Done reading."))
    parent: str | None = None
    for index, message in enumerate(entries):
        await storage.append(MessageEntry(id=f"m{index}", parent_id=parent, message=message))
        parent = f"m{index}"
    provider = FakeProvider(
        [
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="S"))],
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Ok"))],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.\n" + "rule " * 9_600,
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=threshold,
        )
    )
    assert session.context_token_estimate > threshold
    rows = tuple(zip(session._state.context_entry_ids, session._state.messages, strict=True))
    tail_only_cut = coding_session_module._first_recent_context_index(
        rows, keep_recent_tokens=coding_session_module._keep_recent_tokens(threshold)
    )
    tail_only_context = estimate_context_tokens(
        system=session.system_prompt,
        messages=(
            UserMessage(content="Previous conversation summary:\nS"),
            *(message for _entry_id, message in rows[tail_only_cut:]),
        ),
        tools=tuple(session.tools),
    )
    assert tail_only_context > threshold // 2

    await _collect_session_events(session.prompt("Next."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    _model, system, sent, tools = provider.calls[1]
    assert _sent_summary(sent[0].text) == "Previous conversation summary:\nS"
    assert sent[-1].text == "Next."
    after = estimate_context_tokens(system=system, messages=tuple(sent[:-1]), tools=tuple(tools))
    assert after <= threshold // 2
    kept = sent[1:-1]
    assert kept, "the last exchange is always kept"
    assert kept[-1].text == "Done reading."
    assert kept[0].role != "toolResult"


@pytest.mark.anyio
async def test_compaction_headroom_holds_for_a_long_summary(tmp_path: Path) -> None:
    # A summary can run well past its template, so a fine-grained tail cut to
    # the template's size would leave over half the threshold in use.
    threshold = 34_000
    summary = "## Goal\n" + "Implement the module, keeping every detail.\n" * 93
    assert 3_900 <= len(summary) <= 4_200
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    entries: list[AgentMessage] = [UserMessage(content="Implement the module.")]
    for index in range(130):
        call = ToolCall(id=f"call-{index}", name="read", arguments={"path": f"f{index}.py"})
        entries.append(
            AssistantMessage(content=assistant_content(f"step {index} " + "plan " * 80, [call]))
        )
        entries.append(
            ToolResultMessage(tool_call_id=f"call-{index}", tool_name="read", content="line " * 80)
        )
    entries.append(AssistantMessage(content="Done reading."))
    parent: str | None = None
    for index, message in enumerate(entries):
        await storage.append(MessageEntry(id=f"m{index}", parent_id=parent, message=message))
        parent = f"m{index}"
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content=summary)),
            ],
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Ok"))],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.\n" + "rule " * 9_600,
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=threshold,
        )
    )
    assert session.context_token_estimate > threshold

    await _collect_session_events(session.prompt("Next."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    _model, system, sent, tools = provider.calls[1]
    assert _sent_summary(sent[0].text) == "Previous conversation summary:\n" + summary.strip()
    assert sent[-1].text == "Next."
    after = estimate_context_tokens(system=system, messages=tuple(sent[:-1]), tools=tuple(tools))
    assert after <= threshold // 2
    kept = sent[1:-1]
    assert kept[-1].text == "Done reading."
    assert kept[0].role != "toolResult"


@pytest.mark.anyio
async def test_compaction_summary_over_cap_is_truncated_with_marker(tmp_path: Path) -> None:
    cap = coding_session_module.COMPACTION_SUMMARY_MAX_CHARS
    marker = coding_session_module.COMPACTION_SUMMARY_TRUNCATED
    threshold = 34_000
    line = "Implement the module, keeping every detail.\n"
    summary = "## Goal\n" + line * 300
    assert len(summary) > cap + len(line)
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    entries: list[AgentMessage] = [UserMessage(content="Implement the module.")]
    for index in range(130):
        call = ToolCall(id=f"call-{index}", name="read", arguments={"path": f"f{index}.py"})
        entries.append(
            AssistantMessage(content=assistant_content(f"step {index} " + "plan " * 80, [call]))
        )
        entries.append(
            ToolResultMessage(tool_call_id=f"call-{index}", tool_name="read", content="line " * 80)
        )
    entries.append(AssistantMessage(content="Done reading."))
    parent: str | None = None
    for index, message in enumerate(entries):
        await storage.append(MessageEntry(id=f"m{index}", parent_id=parent, message=message))
        parent = f"m{index}"
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content=summary)),
            ],
            [assistant_start(model="fake"), assistant_done(message=AssistantMessage(content="Ok"))],
        ]
    )
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=provider,
            model="fake",
            system="You are Tau.\n" + "rule " * 9_600,
            storage=storage,
            cwd=tmp_path,
            auto_compact_token_threshold=threshold,
        )
    )
    assert session.context_token_estimate > threshold

    await _collect_session_events(session.prompt("Next."))

    compactions = [entry for entry in await storage.read_all() if entry.type == "compaction"]
    assert len(compactions) == 1
    _model, system, sent, tools = provider.calls[1]
    prefix = "Previous conversation summary:\n"
    assert sent[0].text.startswith(prefix)
    held = _model_summary(sent[0].text[len(prefix) :])
    assert held.endswith(marker)
    assert len(held) <= cap
    head = held[: -len(marker)]
    assert summary.startswith(head)
    assert head.endswith("keeping every detail.")
    assert summary[len(head)] == "\n"
    assert len(head) + len(line) + len(marker) > cap
    assert sent[-1].text == "Next."
    after = estimate_context_tokens(system=system, messages=tuple(sent[:-1]), tools=tuple(tools))
    assert after <= threshold // 2
    kept = sent[1:-1]
    assert kept[-1].text == "Done reading."
    assert kept[0].role != "toolResult"


@pytest.mark.anyio
@pytest.mark.parametrize(("reply_source", "carried"), [("extension", True), ("interactive", False)])
async def test_compaction_carries_forward_an_unanswered_assistant_question_verbatim(
    tmp_path: Path, reply_source: Literal["interactive", "extension"], carried: bool
) -> None:
    question = "I can delete `old-branch` or archive it.\n\nWhich do you want?"
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    await storage.append(MessageEntry(id="ask", message=UserMessage(content="Tidy branches")))
    await storage.append(
        MessageEntry(id="question", parent_id="ask", message=AssistantMessage(content=question))
    )
    await storage.append(
        MessageEntry(
            id="injected",
            parent_id="question",
            message=UserMessage(content="Job report " + ("context " * 13_000)),
            delivery="follow_up",
            source=reply_source,
        )
    )
    await storage.append(
        MessageEntry(id="ack", parent_id="injected", message=AssistantMessage(content="Noted."))
    )
    provider = FakeProvider(
        [
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="## Goal\nTidy branches")),
            ]
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    result = await session.compact_detailed()

    assert result.first_kept_entry_id == "injected"
    compaction = next(entry for entry in await storage.read_all() if entry.type == "compaction")
    assert compaction.summary == result.summary
    if carried:
        assert _model_summary(compaction.summary) == (
            "## Goal\nTidy branches\n\n## Open Question to User\n"
            "The assistant asked this and the user has not answered yet (verbatim):\n\n"
            f"{question}"
        )
    else:
        assert _model_summary(compaction.summary) == "## Goal\nTidy branches"


@pytest.mark.anyio
async def test_extension_started_prompt_is_marked_as_extension_source(tmp_path: Path) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider([[assistant_start(), assistant_done(AssistantMessage(content="ok"))]])
    session = await CodingSession.load(_config(tmp_path, provider, storage))

    await _collect_session_events(
        session.prompt("wake up", source="extension", custom_type="myext:wake")
    )

    entries = await storage.read_all()
    custom_entries = [entry for entry in entries if isinstance(entry, CustomMessageEntry)]
    assert [(entry.delivery, entry.source) for entry in custom_entries] == [("prompt", "extension")]


def test_llama_cpp_context_size_error_is_an_overflow() -> None:
    message = AssistantMessage(
        stop_reason="error",
        error_message=(
            "llama request failed with status 400 for model m: request (98498 tokens) "
            "exceeds the available context size (98304 tokens), try increasing it"
        ),
    )

    assert is_context_overflow_error(message)


def test_an_overflow_error_states_the_window_it_ran_into() -> None:
    def error(text: str) -> AssistantMessage:
        return AssistantMessage(stop_reason="error", error_message=text)

    assert (
        stated_context_window(
            error(
                "request (49241 tokens) exceeds the available context size (49152 tokens), "
                "try increasing it"
            )
        )
        == 49152
    )
    assert (
        stated_context_window(error("This model's maximum context length is 32768 tokens."))
        == 32768
    )
    assert stated_context_window(error("maximum context length was exceeded")) is None


@pytest.mark.anyio
async def test_an_overflow_that_states_a_smaller_window_sets_it_for_the_session(
    tmp_path: Path,
) -> None:
    storage = JsonlSessionStorage(tmp_path / "session.jsonl")
    provider = FakeProvider(
        [
            [
                assistant_error(
                    message=(
                        "request (49241 tokens) exceeds the available context size "
                        "(49152 tokens), try increasing it"
                    )
                )
            ],
            [
                assistant_start(model="fake"),
                assistant_done(message=AssistantMessage(content="Answer")),
            ],
        ]
    )
    session = await CodingSession.load(_config(tmp_path, provider, storage))
    assert session.context_window_tokens > 49152

    await _collect_session_events(session.prompt("Trigger overflow."))

    assert session.context_window_tokens == 49152
    assert session.context_window_source == "stated by the provider's overflow error"
    assert session.auto_compact_token_threshold == auto_compaction_threshold_for_context_window(
        49152
    )


@pytest.mark.anyio
async def test_a_cancelled_run_does_not_compact_between_turns(tmp_path: Path) -> None:
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
        )
    )
    turn = TurnEndEvent(
        message=AssistantMessage(content=[ToolCall(id="c", name="bash", arguments={})]),
        continuation="continue",
    )
    assert session.run_continues_after(turn)

    signal = SimpleCancellationToken()
    signal.cancel()
    session._harness._current_signal = signal

    assert not session.run_continues_after(turn)


async def _session_with_two_providers(
    tmp_path: Path, *, thinking_levels: tuple[ThinkingLevel, ...] | None = None
) -> CodingSession:
    settings = ProviderSettings(
        providers=(
            OpenAICompatibleProviderConfig(
                name="main",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("big", "small"),
                default_model="big",
                thinking_levels=thinking_levels,
                thinking_parameter="reasoning_effort" if thinking_levels else None,
            ),
            OpenAICompatibleProviderConfig(
                name="other",
                api_key_env="LOCAL_API_KEY",
                credential_name=None,
                models=("qwen",),
                default_model="qwen",
            ),
        )
    )
    return await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="small",
            provider_name="main",
            provider_settings=settings,
            system="Test",
            cwd=tmp_path,
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            extensions_enabled=False,
        )
    )


@pytest.mark.anyio
async def test_create_model_provider_defaults_to_the_sessions_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An extension's side request runs on the model the session runs, on a
    # provider of its own, at the session's thinking level unless it names one.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)
    created: list[tuple[str, str, object]] = []
    made = FakeProvider([])

    def create(provider: object, **kwargs: object) -> FakeProvider:
        created.append(
            (getattr(provider, "name", ""), str(kwargs["model"]), kwargs["thinking_level"])
        )
        return made

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)

    first = await session.create_model_provider()
    await session.create_model_provider(thinking_level="high")

    assert (first.provider, first.provider_name, first.model) == (made, "main", "small")
    assert created == [("main", "small", session.thinking_level), ("main", "small", "high")]
    assert session._harness.config.provider is not made


@pytest.mark.anyio
async def test_create_model_provider_takes_another_providers_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The session's model is inherited only on its own provider: another
    # provider may not serve a model of that name.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)
    created: list[tuple[str, str]] = []

    def create(provider: object, **kwargs: object) -> FakeProvider:
        created.append((getattr(provider, "name", ""), str(kwargs["model"])))
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)

    other = await session.create_model_provider(provider="other")
    await session.create_model_provider(provider="main", model="big")

    assert (other.provider_name, other.model) == ("other", "qwen")
    assert created == [("other", "qwen"), ("main", "big")]


@pytest.mark.anyio
async def test_create_model_provider_moves_a_level_the_model_does_not_offer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # As a model switch does: "off" on a model that cannot turn thinking off
    # becomes a level it offers, rather than an error.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path, thinking_levels=("low", "high"))
    levels: list[object] = []

    def create(provider: object, **kwargs: object) -> FakeProvider:
        levels.append(kwargs["thinking_level"])
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)

    await session.create_model_provider(thinking_level="off")
    await session.create_model_provider(thinking_level="high")

    assert levels[1] == "high"
    assert levels[0] in ("low", "high")


@pytest.mark.anyio
async def test_create_model_provider_keeps_the_sessions_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The session's own model is made as the session has it, pinned route and
    # all; another model gets its configured route.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)
    session._inference_provider = "pinned"
    session._inference_provider_mode = "fixed"
    routes: list[tuple[str, object]] = []

    def create(provider: object, **kwargs: object) -> FakeProvider:
        routes.append((str(kwargs["model"]), kwargs.get("inference_provider")))
        return FakeProvider([])

    monkeypatch.setattr(coding_session_module, "create_model_provider", create)

    await session.create_model_provider()
    await session.create_model_provider(model="big")

    assert routes == [("small", "pinned"), ("big", None)]


@pytest.mark.anyio
async def test_create_model_provider_makes_an_extension_registered_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)
    session.extension_runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner"), ProviderModel("tiny")),
            default_model="tiny",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )
    made = FakeProvider([])
    asked: list[str] = []

    async def create_dynamic(provider: DynamicProvider, **kwargs: object) -> FakeProvider:
        asked.append(str(kwargs["model"]))
        return made

    monkeypatch.setattr(coding_session_module, "create_dynamic_model_provider", create_dynamic)

    created = await session.create_model_provider(provider="local")

    assert (created.provider, created.provider_name, created.model) == (made, "local", "tiny")
    assert asked == ["tiny"]
    with pytest.raises(ProviderConfigError):
        await session.create_model_provider(provider="local", model="absent")


@pytest.mark.anyio
async def test_create_model_provider_refuses_an_unknown_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)

    with pytest.raises(ProviderConfigError):
        await session.create_model_provider(provider="nowhere")
    with pytest.raises(ProviderConfigError):
        await session.create_model_provider(model="unlisted")
    with pytest.raises(ValueError, match="Unknown thinking mode"):
        await session.create_model_provider(thinking_level="hgih")


@pytest.mark.anyio
async def test_create_model_provider_defaults_on_a_session_running_a_registered_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The no-argument call on a session whose own provider an extension
    # registered: it is not in the provider settings at all.
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="reasoner",
            system="Test",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="local",
            provider_settings=ProviderSettings(),
            extensions_enabled=False,
        )
    )
    session.extension_runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner"),),
            default_model="reasoner",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )
    made = FakeProvider([])

    async def create_dynamic(provider: DynamicProvider, **kwargs: object) -> FakeProvider:
        return made

    monkeypatch.setattr(coding_session_module, "create_dynamic_model_provider", create_dynamic)

    created = await session.create_model_provider()

    assert (created.provider, created.provider_name, created.model) == (made, "local", "reasoner")
    await session.aclose()


@pytest.mark.anyio
async def test_resolve_model_choice_takes_the_defaults_create_model_provider_takes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A tool checks a choice before it reports a start: the same defaults as
    # `create_model_provider`, and no provider made.
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)

    def refuse(*args: object, **kwargs: object) -> FakeProvider:
        raise AssertionError("resolve_model_choice made a provider")

    monkeypatch.setattr(coding_session_module, "create_model_provider", refuse)

    assert session.resolve_model_choice() == ModelChoice("main", "small")
    assert session.resolve_model_choice(model="big") == ModelChoice("main", "big")
    assert session.resolve_model_choice(provider="other") == ModelChoice("other", "qwen")
    await session.aclose()


@pytest.mark.anyio
async def test_resolve_model_choice_refuses_what_create_model_provider_would(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)

    with pytest.raises(ProviderConfigError):
        session.resolve_model_choice(provider="nowhere")
    with pytest.raises(ProviderConfigError):
        session.resolve_model_choice(model="unlisted")
    with pytest.raises(ProviderConfigError):
        session.resolve_model_choice(provider="other", model="unlisted")
    await session.aclose()


@pytest.mark.anyio
async def test_resolve_model_choice_refuses_another_provider_without_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The session's own provider passes: the session is using it.
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    session = await _session_with_two_providers(tmp_path)

    assert session.resolve_model_choice() == ModelChoice("main", "small")
    with pytest.raises(ProviderConfigError, match="no credentials"):
        session.resolve_model_choice(provider="other")
    await session.aclose()


@pytest.mark.anyio
async def test_resolve_model_choice_sees_an_extension_registered_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)
    session.extension_runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner"), ProviderModel("tiny")),
            default_model="tiny",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )

    assert session.resolve_model_choice(provider="local") == ModelChoice("local", "tiny")
    assert session.resolve_model_choice(provider="local", model="reasoner") == ModelChoice(
        "local", "reasoner"
    )
    with pytest.raises(ProviderConfigError):
        session.resolve_model_choice(provider="local", model="absent")
    await session.aclose()


@pytest.mark.anyio
async def test_provider_settings_are_the_ones_the_session_was_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_API_KEY", "test-key")
    session = await _session_with_two_providers(tmp_path)

    settings = session.provider_settings

    assert settings is not None
    assert [provider.name for provider in settings.providers] == ["main", "other"]
    await session.aclose()


@pytest.mark.anyio
async def test_provider_settings_carry_the_catalog_resolve_model_choice_checks(
    tmp_path: Path,
) -> None:
    # A model only the provider's own catalog lists passes the check, so the
    # settings a child is given must hold it too, with its window; otherwise
    # the child would size its context by Tau's default.
    tau_paths = TauPaths(home=tmp_path / ".tau")
    FileCredentialStore(tau_paths.home / "credentials.json").set_oauth(
        "openai-codex",
        OAuthCredential(
            access="access-token",
            refresh="refresh-token",
            expires=4_000_000_000,
            account_id="account-1",
        ),
    )
    live = RuntimeModelCatalog(
        (RuntimeModel(id="live-model", limits=RuntimeModelLimits(context_window=500_000)),)
    )
    save_codex_model_catalog(live, account_id="account-1", paths=tau_paths)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=ModelCatalogFakeProvider([], catalog=RuntimeModelCatalog(())),
            model="static-model",
            system="You are Tau.",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="openai-codex",
            provider_settings=ProviderSettings(
                default_provider="openai-codex",
                providers=(
                    OpenAICodexProviderConfig(
                        models=("static-model",), default_model="static-model"
                    ),
                ),
            ),
            resource_paths=TauResourcePaths(root=tau_paths.home, paths=tau_paths),
        )
    )

    try:
        assert session.resolve_model_choice(model="live-model") == ModelChoice(
            "openai-codex", "live-model"
        )
        settings = session.provider_settings
        assert settings is not None
        codex = settings.get_provider("openai-codex")
        assert codex.context_windows == {"live-model": 500_000}
    finally:
        await session.aclose()


async def _switch_by_selection(session: CodingSession, choice: ModelChoice) -> None:
    await session.select_provider_model(choice, persist_default=False)


async def _switch_by_choice(session: CodingSession, choice: ModelChoice) -> None:
    session.set_model_choice(choice)


@pytest.mark.anyio
@pytest.mark.parametrize("switch", [_switch_by_selection, _switch_by_choice])
async def test_a_switch_falls_to_the_models_default_when_it_lacks_the_current_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: Any
) -> None:
    # Saving nothing, so no later sync with saved settings moves the level.
    session, _ = await model_default_session(
        tmp_path,
        monkeypatch,
        thinking_defaults={"reasoner": "high"},
        persist_provider_settings=False,
        start=ModelChoice("other", "plain"),
    )
    # `other:plain` has no levels; the level it holds is not one `reasoner` offers.
    assert session.thinking_level not in ("default", "low", "high")

    await switch(session, ModelChoice("openai", "reasoner"))

    assert session.model == "reasoner"
    assert session.thinking_level == "high"


@pytest.mark.anyio
@pytest.mark.parametrize("switch", [_switch_by_selection, _switch_by_choice])
async def test_a_switch_ignores_a_model_default_the_model_does_not_offer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: Any
) -> None:
    # Saving nothing, so no later sync with saved settings moves the level.
    session, _ = await model_default_session(
        tmp_path,
        monkeypatch,
        thinking_defaults={"reasoner": "medium"},
        persist_provider_settings=False,
        start=ModelChoice("other", "plain"),
    )

    await switch(session, ModelChoice("openai", "reasoner"))

    # The provider's default, as with no model default at all.
    assert session.thinking_level == "low"


@pytest.mark.anyio
@pytest.mark.parametrize("switch", [_switch_by_selection, _switch_by_choice])
async def test_a_switch_starts_at_the_models_default_over_the_current_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: Any
) -> None:
    # The model offers the current level too; its remembered one still wins.
    session, _ = await model_default_session(
        tmp_path,
        monkeypatch,
        thinking_defaults={"reasoner": "high"},
        persist_provider_settings=False,
        start=ModelChoice("other", "deep"),
    )
    await session.set_thinking_level("low", persist_preference=False)

    await switch(session, ModelChoice("openai", "reasoner"))

    assert session.model == "reasoner"
    assert session.thinking_level == "high"


@pytest.mark.anyio
async def test_the_default_thinking_level_follows_the_models_saved_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ = await model_default_session(
        tmp_path,
        monkeypatch,
        thinking_defaults={"reasoner": "high"},
        persist_provider_settings=False,
    )
    assert session.default_thinking_level is None  # `plain` has no levels

    session.preview_model_choice(ModelChoice("openai", "reasoner"))
    session.preview_thinking_level("low")

    assert session.thinking_level == "low"
    assert session.default_thinking_level == "high"
    await session.aclose()


@pytest.mark.anyio
async def test_a_thinking_default_is_saved_cleared_and_leaves_the_model_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, tau_paths = await model_default_session(tmp_path, monkeypatch)
    reasoner = ModelChoice("openai", "reasoner")
    client = LocalSessionClient(session)

    await client.set_thinking_default(reasoner, "high")

    assert session.model == "plain"
    saved = load_provider_settings(tau_paths).get_provider("openai")
    assert saved.thinking_defaults == {"reasoner": "high"}
    (info,) = await client.describe_models([reasoner])
    assert info.thinking_default == "high"

    await client.set_thinking_default(reasoner, None)

    saved = load_provider_settings(tau_paths).get_provider("openai")
    assert saved.thinking_defaults == {}
    (info,) = await client.describe_models([reasoner])
    assert info.thinking_default is None
    await session.aclose()


@pytest.mark.anyio
async def test_a_thinking_default_the_model_does_not_offer_is_refused_and_not_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, tau_paths = await model_default_session(tmp_path, monkeypatch)

    with pytest.raises(ProviderConfigError, match="not available"):
        session.set_thinking_default(ModelChoice("openai", "reasoner"), "medium")
    with pytest.raises(ProviderConfigError, match="has no thinking levels"):
        session.set_thinking_default(ModelChoice("openai", "plain"), "low")
    with pytest.raises(ProviderConfigError, match="not saved in the provider settings"):
        session.set_thinking_default(ModelChoice("openai", "absent"), "low")

    assert not (tau_paths.home / "providers.json").exists()
    await session.aclose()


@pytest.mark.anyio
async def test_a_session_that_saves_no_provider_settings_writes_no_thinking_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, tau_paths = await model_default_session(
        tmp_path, monkeypatch, persist_provider_settings=False
    )
    reasoner = ModelChoice("openai", "reasoner")

    with pytest.raises(ProviderConfigError, match="does not save provider settings"):
        session.set_thinking_default(reasoner, "high")

    (info,) = await LocalSessionClient(session).describe_models([reasoner])
    assert (info.can_star, info.can_set_thinking_default) == (False, False)
    assert not (tau_paths.home / "providers.json").exists()
    await session.aclose()


@pytest.mark.anyio
async def test_a_model_is_described_with_its_thinking_levels_default_and_starring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ = await model_default_session(
        tmp_path, monkeypatch, thinking_defaults={"reasoner": "high"}
    )

    plain, reasoner, missing = await LocalSessionClient(session).describe_models(
        [
            ModelChoice("openai", "plain"),
            ModelChoice("openai", "reasoner"),
            ModelChoice("openai", "absent"),
        ]
    )

    assert (plain.thinking_levels, plain.thinking_default) == ((), None)
    assert (reasoner.thinking_levels, reasoner.thinking_default) == (
        ("default", "low", "high"),
        "high",
    )
    assert (reasoner.can_star, reasoner.can_set_thinking_default) == (True, True)
    assert (plain.can_star, plain.can_set_thinking_default) == (True, False)
    assert (missing.can_star, missing.can_set_thinking_default) == (False, False)
    # The setter refuses exactly where the description says it would.
    for info in (plain, missing):
        with pytest.raises(ProviderConfigError):
            session.set_thinking_default(ModelChoice(info.provider_name, info.model), "low")
    await session.aclose()


@pytest.mark.anyio
async def test_a_dynamic_provider_has_no_saved_thinking_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, tau_paths = await model_default_session(tmp_path, monkeypatch)
    session.extension_runtime.provider_registry.register(
        "test",
        DynamicProvider(
            id="local",
            display_name="Local",
            models=(ProviderModel("reasoner", reasoning=True, thinking_levels=("off", "high")),),
            default_model="reasoner",
            transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
        ),
    )
    dynamic = ModelChoice("local", "reasoner")

    with pytest.raises(ProviderConfigError, match="Dynamic provider local"):
        session.set_thinking_default(dynamic, "high")

    (info,) = await LocalSessionClient(session).describe_models([dynamic])
    assert (info.can_set_thinking_default, info.thinking_default) == (False, None)
    assert not (tau_paths.home / "providers.json").exists()
    await session.aclose()


@pytest.mark.anyio
async def test_a_session_outlives_the_removal_of_the_provider_it_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # As when a named llama.cpp server is removed in `/local`.
    class Closable(FakeProvider):
        async def aclose(self) -> None:
            pass

    def says(text: str) -> FakeProvider:
        message = AssistantMessage(content=text)
        return Closable([[assistant_start(model="gemma"), assistant_done(message=message)]])

    session = await CodingSession.load(
        CodingSessionConfig(
            provider=says("Still here."),
            model="gemma",
            system="Test",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=tmp_path,
            provider_name="gone",
            provider_settings=ProviderSettings(),
            extensions_enabled=False,
        )
    )
    registry = session.extension_runtime.provider_registry
    for name in ("gone", "kept"):
        registry.register(
            "test",
            DynamicProvider(
                id=name,
                display_name=name,
                models=(ProviderModel("gemma"),),
                transport=OpenAICompatibleTransport("http://localhost:8080/v1"),
            ),
        )
    assert not session.has_stale_active_model
    assert registry.unregister("gone", "test")

    assert session.has_stale_active_model
    assert ModelChoice("gone", "gemma") not in session.available_model_choices
    await _collect_session_events(session.prompt("Hello?"))
    assert session.messages[-1].text == "Still here."

    async def create_dynamic(provider: DynamicProvider, **kwargs: object) -> FakeProvider:
        return says("Hello from kept.")

    monkeypatch.setattr(coding_session_module, "create_dynamic_model_provider", create_dynamic)
    session.preview_model_choice(ModelChoice("kept", "gemma"))
    await _collect_session_events(session.prompt("And now?"))
    assert session.messages[-1].text == "Hello from kept."
    assert session.provider_name == "kept"
    await session.aclose()
