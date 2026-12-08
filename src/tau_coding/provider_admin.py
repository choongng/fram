"""The providers one Tau home knows, to list, edit and probe for models.

A provider is defined by the catalog: the built-in one, overlaid by the
user's (`catalog.toml` in the home), where a custom provider is defined
whole. Its key is in the home's `credentials.json` or an environment
variable, and its default model is a preference in `providers.json`.

These functions write the home they are given. A frontend does not call them
itself: it asks its `SessionClient`, so that the session's own home is
written, which for `tau attach` is not the frontend's.

- `list_providers` says what each provider is and whether it has a key.
- `save_provider_edit` saves what the providers screen edits: a custom
  provider's name, URL and key variable, written in place in the user
  catalog; any provider's default model; and a key.
- `probe_provider_models` asks a custom OpenAI-compatible server what it
  serves, and writes nothing: a server may serve models that are not for
  chat, such as an embedding model, so which to add is the user's choice.
- `add_provider_models` adds the models chosen to the catalog, with the
  windows the server reported. A listed model the server no longer serves is
  named by the probe, not removed: the catalog may say things about it worth
  keeping.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import environ

from tau_coding.catalog_edit import ProviderValue, save_context_windows, save_provider_values
from tau_coding.catalog_loader import builtin_catalog, effective_catalog
from tau_coding.credentials import FileCredentialStore, credentials_path
from tau_coding.paths import TauPaths
from tau_coding.provider_catalog import ProviderCatalogEntry
from tau_coding.provider_config import (
    load_provider_settings,
    provider_config_from_entry,
    provider_has_usable_credentials,
    save_provider_settings,
    set_default_provider_model,
)
from tau_coding.served_models import fetch_served_models


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """One provider, as the providers screen shows it."""

    name: str
    display_name: str
    kind: str
    base_url: str
    api_key_env: str
    models: tuple[str, ...]
    default_model: str
    #: Defined by the user catalog alone, not the built-in one: all of it can be edited.
    custom: bool
    #: Tau has a key for it, saved or in its environment variable.
    has_key: bool
    #: A key can be saved for it.
    takes_key: bool
    #: Its server can be asked what models it serves.
    probeable: bool


@dataclass(frozen=True, slots=True)
class ProviderEdit:
    """What the providers screen saves for one provider.

    `display_name`, `base_url` and `api_key_env` are saved only for a custom
    provider. An empty `api_key` keeps the key there is.
    """

    name: str
    display_name: str
    base_url: str
    api_key_env: str
    default_model: str
    api_key: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class ServedModel:
    """A model a server serves, and the context window it reports, if any."""

    model: str
    window: int | None = None


@dataclass(frozen=True, slots=True)
class ProviderProbe:
    """What a provider's server said it serves, against what the catalog lists."""

    provider: str
    served: tuple[ServedModel, ...]
    #: Served models the catalog does not list.
    new: tuple[str, ...]
    #: Listed models the server did not name.
    unserved: tuple[str, ...]

    def summary(self) -> str:
        """Say what the server said, in a line."""
        count = len(self.served)
        text = f"{self.provider} serves {count} model{'' if count == 1 else 's'}"
        text += f", {len(self.new)} not listed" if self.new else ", all listed"
        if self.unserved:
            text += f". Listed but not served: {', '.join(self.unserved)}"
        return text + "."


def list_providers(paths: TauPaths) -> tuple[ProviderInfo, ...]:
    """Return the providers `paths` knows: custom ones, those with a key, the rest.

    A provider's default model is the one `providers.json` keeps, if it keeps
    one of the provider's models.
    """
    builtin = {entry.name for entry in builtin_catalog()}
    store = FileCredentialStore(credentials_path(paths))
    defaults = _saved_defaults(paths)
    infos = [
        _info(entry, entry.name not in builtin, store, defaults.get(entry.name))
        for entry in effective_catalog(paths)
    ]
    return tuple(
        sorted(
            infos,
            key=lambda info: (not info.custom, not info.has_key, info.display_name.lower()),
        )
    )


def provider_edit_problem(edit: ProviderEdit, info: ProviderInfo) -> str | None:
    """Return why `edit` of the provider `info` cannot be saved, or None."""
    edit = _normalised(edit)
    if info.custom:
        if not edit.base_url:
            return "Base URL is required."
        if not edit.base_url.startswith(("http://", "https://")):
            return "Base URL starts with http:// or https://."
        if not edit.api_key_env:
            return "Key variable is required."
    if edit.default_model not in info.models:
        return f"{edit.default_model or 'No model'} is not one of {info.name}'s models."
    if edit.api_key and not info.takes_key:
        return f"{info.name} takes no saved key."
    for value in (edit.display_name, edit.base_url, edit.api_key_env, edit.api_key):
        if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
            return "A value is one line, without control characters."
    return None


def save_provider_edit(edit: ProviderEdit, *, paths: TauPaths) -> None:
    """Save `edit` in `paths`, writing only what changed.

    Three files may be written, in this order: the user catalog, the key in
    the credential store, and the default model in `providers.json`. Each
    write is whole and valid alone, so a failure part way leaves the earlier
    ones made and the later ones not. Raises `ValueError`, having written
    nothing, for an unknown provider or what `provider_edit_problem` finds.
    """
    info = _find(edit.name, paths)
    problem = provider_edit_problem(edit, info)
    if problem is not None:
        raise ValueError(problem)
    edit = _normalised(edit)
    entry = _entry(info.name, paths)
    if info.custom:
        values: dict[str, ProviderValue] = {}
        # A URL left as it was is not rewritten, trailing slash and all.
        base_url = edit.base_url if edit.base_url == info.base_url else edit.base_url.rstrip("/")
        for key, before, after in (
            ("display_name", info.display_name, edit.display_name or info.name),
            ("base_url", info.base_url, base_url),
            ("api_key_env", info.api_key_env, edit.api_key_env),
        ):
            if after != before:
                values[key] = after
        if edit.api_key and entry.credential_name is None:
            # The key is read under the catalog's credential_name: without
            # one, a saved key would never be found.
            values["credential_name"] = entry.name
        if values:
            save_provider_values(info.name, values, paths=paths)
    if edit.api_key:
        FileCredentialStore(credentials_path(paths)).set(
            entry.credential_name or entry.name, edit.api_key
        )
    if edit.default_model != info.default_model:
        _save_default_model(info.name, edit.default_model, paths)


async def probe_provider_models(name: str, *, paths: TauPaths) -> ProviderProbe:
    """Ask `name`'s server what it serves. Nothing is written.

    Raises `ValueError` for a provider whose server is not asked, and
    `ServedModelsError` when the server cannot be asked.
    """
    info = _find(name, paths)
    if not info.probeable:
        raise ValueError(
            f"{name} is not probed: only a custom OpenAI-compatible server is asked what it serves."
        )
    entry = _entry(name, paths)
    store = FileCredentialStore(credentials_path(paths))
    stored = store.get(entry.credential_name) if entry.credential_name else None
    served = await fetch_served_models(
        entry.base_url, api_key=stored or environ.get(entry.api_key_env), headers=entry.headers
    )
    return ProviderProbe(
        provider=name,
        served=tuple(ServedModel(model, window) for model, window in served.items()),
        new=tuple(model for model in served if model not in entry.models),
        unserved=tuple(model for model in entry.models if model not in served),
    )


def add_provider_models(name: str, served: Sequence[ServedModel], *, paths: TauPaths) -> None:
    """List `served` in `name`'s catalog entry, with the windows reported.

    The models the entry does not list are added after those it does; a
    window reported for any of them replaces the catalog's. Raises
    `ValueError` for a provider that is not custom, having written nothing.
    """
    info = _find(name, paths)
    if not info.custom:
        raise ValueError(f"{name} is built in: its models come from the catalog.")
    entry = _entry(name, paths)
    added = tuple(dict.fromkeys(item.model for item in served if item.model not in entry.models))
    if added:
        save_provider_values(name, {"models": (*entry.models, *added)}, paths=paths)
    known = entry.context_windows or {}
    windows = {
        item.model: item.window
        for item in served
        if item.window is not None and known.get(item.model) != item.window
    }
    if windows:
        save_context_windows(name, windows, paths=paths)


def _save_default_model(name: str, model: str, paths: TauPaths) -> None:
    """Keep `model` as `name`'s default in `providers.json`.

    Only that provider's default changes: the home's default provider stays
    as it is, since editing a provider is not choosing it.
    """
    settings = load_provider_settings(paths)
    updated = set_default_provider_model(settings, provider_name=name, model=model)
    updated = replace(updated, default_provider=settings.default_provider)
    if updated != settings:
        save_provider_settings(updated, paths)


def _info(
    entry: ProviderCatalogEntry, custom: bool, store: FileCredentialStore, default: str | None
) -> ProviderInfo:
    config = provider_config_from_entry(entry)
    return ProviderInfo(
        name=entry.name,
        display_name=entry.display_name or entry.name,
        kind=entry.kind,
        base_url=entry.base_url,
        api_key_env=entry.api_key_env,
        models=entry.models,
        default_model=default if default in entry.models else entry.default_model,
        custom=custom,
        has_key=provider_has_usable_credentials(config, credential_reader=store),
        takes_key=entry.credential_name is not None or custom,
        probeable=custom and entry.kind == "openai-compatible",
    )


def _find(name: str, paths: TauPaths) -> ProviderInfo:
    for info in list_providers(paths):
        if info.name == name:
            return info
    raise ValueError(f"Unknown provider: {name}")


def _saved_defaults(paths: TauPaths) -> dict[str, str]:
    """The default model `providers.json` keeps for each provider."""
    try:
        settings = load_provider_settings(paths)
    except ValueError:
        return {}
    return {provider.name: provider.default_model for provider in settings.providers}


def _entry(name: str, paths: TauPaths) -> ProviderCatalogEntry:
    for entry in effective_catalog(paths):
        if entry.name == name:
            return entry
    raise ValueError(f"Unknown provider: {name}")


def _normalised(edit: ProviderEdit) -> ProviderEdit:
    return ProviderEdit(
        name=edit.name.strip(),
        display_name=edit.display_name.strip(),
        base_url=edit.base_url.strip(),
        api_key_env=edit.api_key_env.strip(),
        default_model=edit.default_model.strip(),
        api_key=edit.api_key.strip(),
    )


__all__ = [
    "ProviderEdit",
    "ProviderInfo",
    "ProviderProbe",
    "ServedModel",
    "add_provider_models",
    "list_providers",
    "probe_provider_models",
    "provider_edit_problem",
    "save_provider_edit",
]
