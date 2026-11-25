"""Trusted extension declarations bundled with Tau."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import iscoroutinefunction
from typing import TYPE_CHECKING

import httpx

from tau_coding.credentials import CredentialStore
from tau_coding.paths import TauPaths

if TYPE_CHECKING:
    from tau_coding.extensions.api import ExecutorAPI, ExtensionAPI, FrontendAPI, LoopAPI


@dataclass(frozen=True, slots=True)
class BuiltInExtensionContext:
    """Trusted runtime dependencies supplied only to bundled extensions.

    Filesystem extensions receive the ordinary :class:`ExtensionAPI` only. The
    context exists so a bundled integration uses the session's Tau home,
    credential store, environment snapshot, and deterministic HTTP client
    rather than silently reaching process-global defaults.
    """

    paths: TauPaths
    credential_store: CredentialStore
    environment: Mapping[str, str]
    http_client: httpx.AsyncClient | None = None


BuiltInExtensionSetup = Callable[["ExtensionAPI"], None]
BuiltInExtensionContextSetup = Callable[["ExtensionAPI", BuiltInExtensionContext], None]
BuiltInLoopSetup = Callable[["LoopAPI"], None]
BuiltInLoopContextSetup = Callable[["LoopAPI", BuiltInExtensionContext], None]
BuiltInExecutorSetup = Callable[["ExecutorAPI"], None]
BuiltInFrontendSetup = Callable[["FrontendAPI"], None]


@dataclass(frozen=True, slots=True)
class BuiltInExtension:
    """One trusted extension shipped as part of Tau.

    Built-ins use the normal extension APIs and runtime lifecycle. They differ
    only in provenance: Tau declares their entry points directly, loads them
    before filesystem extensions, and may hide them from ordinary extension
    listings. A declaration gives any of `setup_loop`, `setup_executor` and
    `setup_frontend`; `setup_loop_with_context`, when given, is called in place
    of `setup_loop` with the trusted runtime dependencies. `setup` and
    `setup_with_context` are the old single entry point.
    """

    name: str
    setup: BuiltInExtensionSetup | None = None
    hidden: bool = True
    setup_with_context: BuiltInExtensionContextSetup | None = None
    setup_loop: BuiltInLoopSetup | None = None
    setup_executor: BuiltInExecutorSetup | None = None
    setup_frontend: BuiltInFrontendSetup | None = None
    setup_loop_with_context: BuiltInLoopContextSetup | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Built-in extension name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError("Built-in extension name must not have surrounding whitespace")
        if not isinstance(self.hidden, bool):
            raise ValueError("Built-in extension hidden flag must be a boolean")
        entry_points = {
            "setup": self.setup,
            "setup_loop": self.setup_loop,
            "setup_executor": self.setup_executor,
            "setup_frontend": self.setup_frontend,
        }
        if all(entry_point is None for entry_point in entry_points.values()):
            raise ValueError("Built-in extension setup must be callable")
        for label, entry_point in entry_points.items():
            _check_entry_point(entry_point, f"extension {label}")
        _check_entry_point(self.setup_with_context, "contextual setup")
        _check_entry_point(self.setup_loop_with_context, "contextual setup_loop")
        if self.setup_loop_with_context is not None and self.setup_loop is None:
            raise ValueError("Built-in contextual setup_loop needs a setup_loop beside it")

    @property
    def source_id(self) -> str:
        """Return the stable host-owned source identity for this declaration."""
        return f"built-in:{self.name}"


def _check_entry_point(entry_point: object, label: str) -> None:
    """Raise unless `entry_point` is absent or a sync callable."""
    if entry_point is None:
        return
    if not callable(entry_point):
        raise ValueError(f"Built-in {label} must be callable")
    if iscoroutinefunction(entry_point) or iscoroutinefunction(type(entry_point).__call__):
        raise ValueError(f"Built-in {label} must be a sync function")


def _llama_cpp_setup_loop(api: LoopAPI) -> None:
    """Load the product extension with its normal process dependencies."""
    from tau_coding.extensions.builtins.llama_cpp import setup_loop

    setup_loop(api)


def _llama_cpp_setup_loop_with_context(
    api: LoopAPI,
    context: BuiltInExtensionContext,
) -> None:
    """Load the product extension lazily with trusted runtime dependencies."""
    from tau_coding.extensions.builtins.llama_cpp import setup_loop

    setup_loop(api, context)


# Product capabilities are declared explicitly so filesystem discovery or
# project inputs cannot change what Tau treats as trusted.
BUILT_IN_EXTENSIONS: tuple[BuiltInExtension, ...] = (
    BuiltInExtension(
        name="llama.cpp",
        hidden=True,
        setup_loop=_llama_cpp_setup_loop,
        setup_loop_with_context=_llama_cpp_setup_loop_with_context,
    ),
)

__all__ = [
    "BUILT_IN_EXTENSIONS",
    "BuiltInExtension",
    "BuiltInExtensionContext",
    "BuiltInExtensionContextSetup",
    "BuiltInExtensionSetup",
]
