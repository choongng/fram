"""Saving and forgetting provider logins in one Tau home.

A login is a credential in the home's `credentials.json` and the provider's
entry in its `providers.json`; a custom provider adds its definition to the
user catalog too. These functions write the home they are given. A frontend
does not call them itself: it asks its `SessionClient`, so that the session's
own home is written, which for `tau attach` is not the frontend's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tau_coding.catalog_loader import CatalogError, effective_catalog, save_user_catalog_entries
from tau_coding.credentials import FileCredentialStore, OAuthCredential, credentials_path
from tau_coding.extensions.builtins.llama_cpp.state import LLAMA_CPP_CREDENTIAL_PREFIX
from tau_coding.paths import TauPaths
from tau_coding.provider_catalog import (
    BUILTIN_PROVIDER_CATALOG,
    ProviderCatalogEntry,
    builtin_provider_entry,
)
from tau_coding.provider_config import (
    OpenAICompatibleProviderConfig,
    load_provider_settings,
    provider_config_from_catalog_entry,
    save_provider_settings,
    upsert_openai_compatible_provider,
    upsert_saved_provider,
)


@dataclass(frozen=True, slots=True)
class CustomProviderLogin:
    """An OpenAI-compatible provider to define, and the API key to keep for it."""

    provider_name: str
    display_name: str
    base_url: str
    api_key_env: str
    models: tuple[str, ...]
    default_model: str
    api_key: str


type CustomProviderField = Literal[
    "provider_name", "base_url", "api_key_env", "models", "default_model", "api_key"
]


@dataclass(frozen=True, slots=True)
class CustomProviderProblem:
    """Why a `CustomProviderLogin` cannot be saved, and the field at fault."""

    field: CustomProviderField
    message: str


def custom_provider_problem(login: CustomProviderLogin) -> CustomProviderProblem | None:
    """Return the first reason `login` cannot be saved, in the dialog's order, or None.

    The TUI's dialog asks this, and `save_custom_provider` refuses what it
    says, so a caller of the wire is held to the dialog's rules. The login is
    judged as `save_custom_provider` would save it, its values stripped.
    """
    login = _normalised(login)
    required: tuple[tuple[CustomProviderField, str, str], ...] = (
        ("provider_name", login.provider_name, "Provider name"),
        ("base_url", login.base_url, "Base URL"),
        ("api_key_env", login.api_key_env, "API key environment variable"),
    )
    for field, value, label in required:
        if not value:
            return CustomProviderProblem(field, f"{label} is required.")
        if field == "provider_name" and _is_builtin_name(value):
            return CustomProviderProblem(
                field, f"{value} is a built-in provider; choose another name."
            )
    if not login.models or any(not model for model in login.models):
        return CustomProviderProblem("models", "At least one model id is required.")
    if len(set(login.models)) != len(login.models):
        return CustomProviderProblem("models", "Each model id may be listed only once.")
    if not login.default_model:
        return CustomProviderProblem("default_model", "Default model is required.")
    if login.default_model not in login.models:
        return CustomProviderProblem(
            "default_model", "Default model must be included in the model list."
        )
    if not login.api_key:
        return CustomProviderProblem("api_key", "API key is required.")
    return None


def _normalised(login: CustomProviderLogin) -> CustomProviderLogin:
    """Return `login` with each value stripped, as it is checked and saved."""
    return CustomProviderLogin(
        provider_name=login.provider_name.strip(),
        display_name=login.display_name.strip(),
        base_url=login.base_url.strip(),
        api_key_env=login.api_key_env.strip(),
        models=tuple(model.strip() for model in login.models),
        default_model=login.default_model.strip(),
        api_key=login.api_key.strip(),
    )


def _is_builtin_name(name: str) -> bool:
    """Whether `name` is a built-in provider's, in any case."""
    folded = name.casefold()
    return any(entry.name.casefold() == folded for entry in BUILTIN_PROVIDER_CATALOG)


@dataclass(frozen=True, slots=True)
class LogoutResult:
    """What a logout did: whether a credential was deleted, and what then failed.

    The credential is gone once `removed` is true, even when the reload of
    the session's provider settings that follows it fails; `reload_error`
    says how.
    """

    removed: bool
    reload_error: str | None = None


def stored_credential_names(paths: TauPaths) -> tuple[str, ...]:
    """Return the names of the credentials a logout of `paths` may forget.

    These are API keys and OAuth credentials alike. A llama.cpp server's key
    is left out: `/local` keeps it, and the server's state still names it.
    """
    return tuple(
        name
        for name in FileCredentialStore(credentials_path(paths)).names()
        if not name.startswith(LLAMA_CPP_CREDENTIAL_PREFIX)
    )


def save_api_key_login(provider_name: str, api_key: str, *, paths: TauPaths) -> None:
    """Keep `api_key` for a built-in provider and save the provider's settings."""
    entry = _login_entry(provider_name)
    assert entry.credential_name is not None
    FileCredentialStore(credentials_path(paths)).set(entry.credential_name, api_key)
    upsert_saved_provider(
        provider_config_from_catalog_entry(entry.name), set_default=False, paths=paths
    )


def save_oauth_login(provider_name: str, credential: OAuthCredential, *, paths: TauPaths) -> None:
    """Keep an OAuth `credential` for a built-in provider and save its settings."""
    entry = _login_entry(provider_name)
    assert entry.credential_name is not None
    FileCredentialStore(credentials_path(paths)).set_oauth(entry.credential_name, credential)
    upsert_saved_provider(
        provider_config_from_catalog_entry(entry.name), set_default=False, paths=paths
    )


def forget_login(provider_name: str, *, paths: TauPaths) -> bool:
    """Delete a provider's stored credential. False when there was none.

    The provider is a built-in one, or else the name is first taken for the
    name of a stored credential, which is what a logout picker shows: a
    custom provider's key, a key whose provider was removed, or one kept
    under a credential name that is not its provider's. Only when nothing is
    stored under the name is it looked up as a custom provider `paths`
    defines, to forget the key that provider names. Environment variables,
    `providers.json` and the custom provider's catalog entry are left as they
    are, so a custom provider stays defined and still reads its key's
    environment variable.

    Raises `ValueError` for a llama.cpp server's key, which `/local` keeps.
    """
    if provider_name.startswith(LLAMA_CPP_CREDENTIAL_PREFIX):
        raise ValueError(f"{provider_name} is a llama.cpp server's key; /local keeps it.")
    store = FileCredentialStore(credentials_path(paths))
    stored = store.names()
    credential_name = _forget_credential_name(provider_name, stored, paths)
    if credential_name not in stored:
        return False
    store.delete(credential_name)
    return True


def _forget_credential_name(provider_name: str, stored: tuple[str, ...], paths: TauPaths) -> str:
    if builtin_provider_entry(provider_name) is not None:
        entry = _login_entry(provider_name)
        assert entry.credential_name is not None
        return entry.credential_name
    if provider_name in stored:
        return provider_name
    try:
        catalog = effective_catalog(paths)
    except CatalogError:
        # A catalog that does not load names no key; the name is the key's.
        return provider_name
    for entry in catalog:
        if entry.name == provider_name and entry.credential_name is not None:
            return entry.credential_name
    return provider_name


def save_custom_provider(login: CustomProviderLogin, *, paths: TauPaths) -> None:
    """Define an OpenAI-compatible provider, keep its key, and save its settings.

    The login's values are saved stripped. Raises `ValueError`, having
    written nothing, for what `custom_provider_problem` finds.
    """
    problem = custom_provider_problem(login)
    if problem is not None:
        raise ValueError(problem.message)
    login = _normalised(login)
    provider = OpenAICompatibleProviderConfig(
        name=login.provider_name,
        base_url=login.base_url.rstrip("/"),
        api_key_env=login.api_key_env,
        credential_name=login.provider_name,
        models=login.models,
        default_model=login.default_model,
    )
    entry = ProviderCatalogEntry(
        name=provider.name,
        display_name=login.display_name or login.provider_name,
        kind="openai-compatible",
        base_url=provider.base_url,
        api_key_env=provider.api_key_env,
        credential_name=provider.credential_name,
        models=provider.models,
        default_model=provider.default_model,
        docs_url=provider.base_url,
    )
    save_user_catalog_entries((entry,), paths)
    FileCredentialStore(credentials_path(paths)).set(
        provider.credential_name or provider.name, login.api_key
    )
    settings = upsert_openai_compatible_provider(
        load_provider_settings(paths), provider, set_default=False
    )
    save_provider_settings(settings, paths)


def _login_entry(provider_name: str) -> ProviderCatalogEntry:
    entry = builtin_provider_entry(provider_name)
    if entry is None:
        raise ValueError(f"Unknown provider: {provider_name}")
    if entry.credential_name is None:
        raise ValueError(f"Provider {entry.name} does not support saved credentials.")
    return entry


__all__ = [
    "CustomProviderField",
    "CustomProviderLogin",
    "CustomProviderProblem",
    "LogoutResult",
    "custom_provider_problem",
    "forget_login",
    "save_api_key_login",
    "save_custom_provider",
    "save_oauth_login",
    "stored_credential_names",
]
