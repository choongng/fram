"""How the adapter host gets the session that runs one wake of a scope.

Every instance is a `CodingSession`: it persists its own transcript, compacts
it when it grows past the model's window, retries a provider's transient
failures, and can be watched like any other session. What it may do is still
the host's to say. The host hands the factory the tools the scope's plan
allows and the transcript to keep, and the factory makes a session that
discovers nothing of its own (`CodingSessionConfig.discover_resources`), so
the session has those tools and no others: no shell, no files, no extensions.

The factory is where a run's provider and model come from. `CodingInstances`
is the simple one, a single provider for every scope; a launch config builds
one per session type (`dev-notes/design/launch-config.md`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from tau_agent.provider import ModelProvider
from tau_agent.session import JsonlSessionStorage
from tau_agent.tools import AgentTool
from tau_coding.adapters.policy import SessionPlan
from tau_coding.session import CodingSession, CodingSessionConfig
from tau_coding.thinking import ThinkingLevel
from tau_coding.tool_proxy import DEFAULT_MODEL_HINTS
from tau_exec import ModelHints
from tau_exec.adapters import ScopeRef


@dataclass(frozen=True, slots=True)
class InstanceRequest:
    """What the host asks of a factory for one wake of one scope."""

    ref: ScopeRef
    session_id: str
    plan: SessionPlan
    tools: tuple[AgentTool, ...]
    """Every tool the session may have; the factory adds none."""
    storage: JsonlSessionStorage
    """The scope's transcript, which the session loads and appends to."""


class InstanceFactory(Protocol):
    async def open(self, request: InstanceRequest) -> CodingSession:
        """A loaded session for `request`, which the host closes after the wake."""
        ...

    def hints(self, ref: ScopeRef) -> ModelHints:
        """What the model of `ref`'s session takes, for its scope tools' results."""
        ...


@dataclass(frozen=True, slots=True)
class CodingInstances:
    """Every scope's session on one provider, model and working directory."""

    provider: ModelProvider
    model: str
    cwd: Path | None = None
    """The sessions' working directory: the workspace of a type with local tools.

    None uses the directory of the scope's transcript.
    """
    provider_name: str = "openai"
    model_hints: ModelHints = DEFAULT_MODEL_HINTS
    auto_compact: bool = True
    auto_compact_threshold: int | None = None
    """Compact when the context passes this many tokens; None leaves it to the model's window."""
    cache_keepalive: bool | None = None
    """Keep an idle session's prompt cache warm; None leaves it to the model's catalog entry."""
    timed_compaction: bool | None = None
    """Compact before an idle session's prompt cache lapses; None leaves it to the model."""
    thinking: ThinkingLevel | None = None
    withheld: frozenset[str] = field(default_factory=frozenset)
    """Names of the host's tools these sessions do not get.

    A launch config lists the tools a session type and an adapter section
    allow; the host offers every tool its plan allows, and this takes away the
    rest.
    """
    extensions: tuple[Path, ...] = ()
    """Extension files the sessions load, the only ones they do."""
    tools: tuple[AgentTool, ...] = ()
    """Tools every session gets besides those it is opened with: a launch
    config type's local tools (`read`, `bash`, ...) on its workspace."""

    def hints(self, ref: ScopeRef) -> ModelHints:
        del ref
        return self.model_hints

    async def open(self, request: InstanceRequest) -> CodingSession:
        return await self.open_session(
            session_id=request.session_id,
            system=request.plan.system,
            tools=request.tools,
            storage=request.storage,
            max_turns=request.plan.max_turns,
            model=request.plan.model,
        )

    async def open_session(
        self,
        *,
        session_id: str,
        system: str | None,
        tools: Sequence[AgentTool],
        storage: JsonlSessionStorage,
        max_turns: int | None,
        model: str | None = None,
    ) -> CodingSession:
        """A loaded session with `tools` and no others, on this factory's model.

        A scope's wake and a shared instance both open their sessions here.
        """
        cwd = self.cwd or storage.path.parent
        cwd.mkdir(parents=True, exist_ok=True)
        model = model or self.model
        kept = [tool for tool in (*tools, *self.tools) if tool.name not in self.withheld]
        session = await CodingSession.load(
            CodingSessionConfig(
                provider=self.provider,
                provider_name=self.provider_name,
                model=model,
                system=system,
                tools=kept,
                # An extension it loads may hook these tools, or replace one of
                # them, but adds none: what the session may do stays a list
                # the host wrote (a shell only with `allow_shell`).
                allowed_tool_names=frozenset(tool.name for tool in kept),
                storage=storage,
                cwd=cwd,
                session_id=session_id,
                max_turns=max_turns,
                discover_resources=False,
                extension_paths=self.extensions,
                extensions_enabled=False,
                skills_enabled=False,
                persist_provider_settings=False,
                thinking_level_override=self.thinking,
                auto_compact_enabled=self.auto_compact,
                auto_compact_token_threshold=self.auto_compact_threshold,
                cache_keepalive=self.cache_keepalive,
                timed_compaction=self.timed_compaction,
                # A scope's session waits on its events, often for longer than
                # the short prompt-cache lifetime.
                long_lived=True,
            )
        )
        try:
            # A resumed transcript remembers the model it last ran on, and a
            # session with no provider settings would keep it; the factory's
            # (or the plan's) model is the one this wake runs.
            await session.apply_startup_model_override(model)
        except BaseException:
            await session.aclose()
            raise
        return session


__all__ = ["CodingInstances", "InstanceFactory", "InstanceRequest"]
