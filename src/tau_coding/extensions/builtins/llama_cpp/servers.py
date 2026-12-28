"""The llama.cpp servers a home knows: the unnamed one, and any named ones.

Each server has a `LlamaCppService` and a state file of its own. The unnamed
server is always there; a named one exists as long as its file does.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

from tau_coding.built_in_extensions import BuiltInExtensionContext
from tau_coding.extensions.providers import DynamicProvider
from tau_coding.local_backends import (
    LocalBackend,
    LocalConfigureResult,
    LocalDiagnostic,
    LocalOperationContext,
)
from tau_coding.provider_config import forget_dynamic_provider

from .service import LlamaCppService
from .state import LlamaCppStateStore

#: A name is part of a provider id and of a file name.
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")


class LlamaCppServers:
    """Make the service of every saved server, and set up new ones."""

    def __init__(
        self,
        dependencies: BuiltInExtensionContext,
        *,
        register_provider: Callable[[DynamicProvider], None],
        update_provider: Callable[[DynamicProvider], bool],
        register_backend: Callable[[LocalBackend], None],
    ) -> None:
        self._dependencies = dependencies
        self._register_provider = register_provider
        self._update_provider = update_provider
        self._register_backend = register_backend

    def register_all(self) -> None:
        """Register the unnamed server, then the named ones by name."""
        for name in (None, *self.names()):
            service = self._service(name)
            self._register_provider(service.provider())
            self._register_backend(service.backend())

    def names(self) -> tuple[str, ...]:
        """The names of the saved servers, sorted."""
        directory = self._dependencies.paths.llama_cpp_servers_dir
        return tuple(
            sorted(path.stem for path in directory.glob("*.json") if _NAME.fullmatch(path.stem))
        )

    def referenced_credentials(self) -> frozenset[str]:
        """The stored keys any server uses.

        Raises `LlamaCppStateError` if a server's file cannot be read, since
        its key would then look unused.
        """
        return frozenset().union(
            *(self._store(name).referenced_credentials() for name in (None, *self.names()))
        )

    async def add(
        self, values: Mapping[str, str], context: LocalOperationContext
    ) -> LocalConfigureResult:
        """Save a new named server, which registers its provider and backend."""
        name = values.get("name", "").strip().lower()
        if not _NAME.fullmatch(name):
            return _refused(
                "A server name is up to 32 letters, digits, hyphens and underscores, "
                "and starts with a letter or digit."
            )
        if name in self.names():
            return _refused(f"There is already a llama.cpp server named {name}.")
        service = self._service(name)
        result = await service.configure(values, context)
        if not result.committed:
            return result
        return LocalConfigureResult(
            committed=True,
            backend_status=result.backend_status,
            message=f"Added {service.display_name}.",
            diagnostics=result.diagnostics,
            credential_orphaned=result.credential_orphaned,
            added_backend_id=service.provider_id,
        )

    def _store(self, name: str | None) -> LlamaCppStateStore:
        paths = self._dependencies.paths
        if name is None:
            return LlamaCppStateStore(paths=paths)
        return LlamaCppStateStore(paths.llama_cpp_servers_dir / f"{name}.json")

    def _forget_provider(self, provider_id: str) -> None:
        forget_dynamic_provider(provider_id, self._dependencies.paths)

    def _service(self, name: str | None) -> LlamaCppService:
        return LlamaCppService(
            state_store=self._store(name),
            credential_store=self._dependencies.credential_store,
            environment=self._dependencies.environment,
            client=self._dependencies.http_client,
            register_provider=self._register_provider,
            update_provider=self._update_provider,
            register_backend=self._register_backend,
            name=name,
            add_server=self.add,
            referenced_credentials=self.referenced_credentials,
            forget_provider=self._forget_provider,
        )


def _refused(reason: str) -> LocalConfigureResult:
    return LocalConfigureResult(diagnostics=(LocalDiagnostic(reason, "error", "name"),))


__all__ = ["LlamaCppServers"]
