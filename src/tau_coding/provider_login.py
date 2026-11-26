"""Saving and forgetting provider logins in one Tau home.

A login is a credential in the home's `credentials.json` and the provider's
entry in its `providers.json`; a custom provider adds its definition to the
user catalog too. These functions write the home they are given. A frontend
does not call them itself: it asks its `SessionClient`, so that the session's
own home is written, which for `tau attach` is not the frontend's.
"""

from __future__ import annotations

from dataclasses import dataclass

from tau_coding.catalog_loader import save_user_catalog_entries
from tau_coding.credentials import FileCredentialStore, OAuthCredential, credentials_path
from tau_coding.paths import TauPaths
from tau_coding.provider_catalog import ProviderCatalogEntry, builtin_provider_entry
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


def stored_credential_names(paths: TauPaths) -> tuple[str, ...]:
    """Return the names of the credentials `paths` keeps, API keys and OAuth alike."""
    return FileCredentialStore(credentials_path(paths)).names()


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
    """Delete a built-in provider's stored credential. False when there was none.

    Environment variables and `providers.json` are left as they are.
    """
    entry = _login_entry(provider_name)
    assert entry.credential_name is not None
    store = FileCredentialStore(credentials_path(paths))
    if entry.credential_name not in store.names():
        return False
    store.delete(entry.credential_name)
    return True


def save_custom_provider(login: CustomProviderLogin, *, paths: TauPaths) -> None:
    """Define an OpenAI-compatible provider, keep its key, and save its settings."""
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
        display_name=login.display_name,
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
    "CustomProviderLogin",
    "forget_login",
    "save_api_key_login",
    "save_custom_provider",
    "save_oauth_login",
    "stored_credential_names",
]
