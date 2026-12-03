"""The adapter types and registry in `tau_exec.adapters`."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pytest

from tau_exec import ModelHints, ToolInputError, ToolOutcome, UnknownToolError
from tau_exec.adapters import (
    AdapterRegistry,
    Audience,
    CredentialedAdapterRefused,
    Grant,
    InboundEvent,
    PrivateScopes,
    ScopeCallContext,
    ScopeHost,
    ScopeRef,
    ScopeTools,
    require_str,
    text_outcome,
)

pytestmark = pytest.mark.anyio

HINTS = ModelHints(accepts_images=False, max_image_bytes=None, keep_copy_over_bytes=10_000)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class _Adapter:
    name: str
    credentialed: bool = False

    async def poll(self, cursor: str | None) -> tuple[Sequence[InboundEvent], str | None]:
        return (), cursor

    async def open_scope(self, ref: ScopeRef, grant: Grant) -> ScopeHost:
        return ScopeTools(ref, Audience("owner"))


def test_registry_refuses_a_credentialed_adapter_where_credentials_are_not_allowed() -> None:
    beside_workspace = AdapterRegistry(allow_credentialed=False)
    beside_workspace.add(_Adapter("kanban"))

    with pytest.raises(CredentialedAdapterRefused, match="discord"):
        beside_workspace.add(_Adapter("discord", credentialed=True))

    alone = AdapterRegistry(allow_credentialed=True)
    alone.add(_Adapter("discord", credentialed=True))
    assert [adapter.name for adapter in alone] == ["discord"]
    assert [adapter.name for adapter in beside_workspace] == ["kanban"]


def test_registry_refuses_a_second_adapter_with_the_same_name() -> None:
    registry = AdapterRegistry(allow_credentialed=False)
    registry.add(_Adapter("kanban"))

    with pytest.raises(ValueError, match="already registered"):
        registry.add(_Adapter("kanban"))
    with pytest.raises(LookupError):
        registry.get("receipts")
    assert registry.get("kanban").name == "kanban"


async def _echo(arguments: Mapping[str, object], ctx: ScopeCallContext) -> ToolOutcome:
    return text_outcome(f"{ctx.tool_call_id}: {require_str(arguments, 'text')}")


def _tools() -> ScopeTools:
    tools = ScopeTools(ScopeRef("chat", "t1"), Audience("channel:c1"))
    schema = {"type": "object", "properties": {"text": {"type": "string"}}}
    tools.add("reply", "Reply in the thread.", schema, _echo)
    tools.add("react", "React to a message.", schema, _echo)
    return tools


async def test_scope_tools_calls_its_tools() -> None:
    tools = _tools()
    assert isinstance(tools, ScopeHost)
    ctx = ScopeCallContext(tool_call_id="call-1", hints=HINTS)

    outcome = await tools.call_tool("reply", {"text": "hi"}, ctx)
    assert outcome.content[0].text == "call-1: hi"  # type: ignore[union-attr]
    with pytest.raises(ToolInputError):
        await tools.call_tool("reply", {"text": ""}, ctx)

    assert [spec.name for spec in tools.tool_specs()] == ["reply", "react"]
    with pytest.raises(UnknownToolError):
        await tools.call_tool("wave", {"text": "hi"}, ctx)


async def test_scope_tools_close_runs_closers_once_in_reverse() -> None:
    tools = _tools()
    closed: list[str] = []

    async def first() -> None:
        closed.append("first")

    async def second() -> None:
        closed.append("second")

    tools.on_close(first)
    tools.on_close(second)
    await tools.close()
    await tools.close()

    assert closed == ["second", "first"]


def test_an_adapter_with_private_scopes_is_recognised() -> None:
    class Direct:
        async def private_scope(self, user: str) -> ScopeRef | None:
            return ScopeRef("chat", f"dm-{user}")

        async def send(self, ref: ScopeRef, text: str) -> None:
            del ref, text

    assert isinstance(Direct(), PrivateScopes)
    assert not isinstance(object(), PrivateScopes)
