"""What an OpenAI-compatible server reports about the models it serves.

A local server knows the context window it was started with; the model's
name does not. llama.cpp's `/v1/models`, and llama-swap in front of it, list
`context_length` (and llama-swap also `context_window`) for a model once it
has been loaded. That number is the running server's window, so the same model
on two hosts can report two windows. Tau takes it only when a server reports
it, and never guesses one from a model family or a convention.
"""

from __future__ import annotations

from collections.abc import Mapping
from os import environ
from typing import TYPE_CHECKING

import httpx2

from tau_ai.http import create_async_client

if TYPE_CHECKING:
    from tau_coding.provider_config import CredentialReader, OpenAICompatibleProviderConfig

SERVED_MODELS_TIMEOUT_SECONDS = 10.0
#: Loading a large model can take minutes; `/model-probe` waits this long.
LOAD_TIMEOUT_SECONDS = 900.0


class ServedModelsError(RuntimeError):
    """The server could not be asked, or did not answer with a model list."""


def reported_context_window(item: Mapping[str, object]) -> int | None:
    """Return the window one `/v1/models` entry reports, if it reports one."""
    for key in ("context_window", "context_length"):
        value = item.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def parse_served_models(payload: object) -> dict[str, int | None]:
    """Map each model id in a `/v1/models` body to its reported window, or None.

    Raises `ServedModelsError` for a body that is not a model list.
    """
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, list):
        raise ServedModelsError("the server's /models answer has no model list")
    served: dict[str, int | None] = {}
    for item in data:
        if not isinstance(item, Mapping):
            continue
        model_id = item.get("id")
        if isinstance(model_id, str) and model_id:
            served[model_id] = reported_context_window(item)
    return served


async def fetch_served_models(
    base_url: str,
    *,
    api_key: str | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_seconds: float = SERVED_MODELS_TIMEOUT_SECONDS,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> dict[str, int | None]:
    """Ask `<base_url>/models` what it serves and the window each model reports.

    Raises `ServedModelsError` when the server cannot be reached, refuses, or
    answers with something that is not a model list.
    """
    request_headers = dict(headers or {})
    if api_key:
        request_headers.setdefault("Authorization", f"Bearer {api_key}")
    url = base_url.rstrip("/") + "/models"
    try:
        async with create_async_client(timeout=timeout_seconds, transport=transport) as client:
            response = await client.get(url, headers=request_headers)
    except httpx2.HTTPError as exc:
        raise ServedModelsError(f"could not reach {url}: {exc}") from exc
    if response.status_code != 200:
        raise ServedModelsError(f"{url} answered HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise ServedModelsError(f"{url} did not answer with JSON") from exc
    return parse_served_models(payload)


async def served_context_window(
    provider: OpenAICompatibleProviderConfig,
    model: str,
    *,
    credential_store: CredentialReader | None = None,
    timeout_seconds: float = SERVED_MODELS_TIMEOUT_SECONDS,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> int | None:
    """Return the window `provider`'s server reports for `model`, or None.

    Asking never loads a model. A llama-swap host reports a window only for a
    model it has loaded since it started, so None can mean "not loaded yet".
    Raises `ServedModelsError` when the server cannot be asked.
    """
    served = await fetch_served_models(
        provider.base_url,
        api_key=_api_key(provider, credential_store),
        headers=provider.headers,
        timeout_seconds=timeout_seconds,
        transport=transport,
    )
    return served.get(model)


async def load_served_model(
    provider: OpenAICompatibleProviderConfig,
    model: str,
    *,
    credential_store: CredentialReader | None = None,
    timeout_seconds: float = LOAD_TIMEOUT_SECONDS,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> None:
    """Make `provider`'s server load `model`, by asking it for one token.

    A llama-swap host loads a model on its first request, and may unload
    another to do it; a large one can take minutes. Raises `ServedModelsError`
    when the server cannot be reached or refuses.
    """
    request_headers = dict(provider.headers)
    api_key = _api_key(provider, credential_store)
    if api_key:
        request_headers.setdefault("Authorization", f"Bearer {api_key}")
    url = provider.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "."}],
        "max_tokens": 1,
        "stream": False,
    }
    try:
        async with create_async_client(timeout=timeout_seconds, transport=transport) as client:
            response = await client.post(url, headers=request_headers, json=body)
    except httpx2.HTTPError as exc:
        raise ServedModelsError(f"could not load {model} at {url}: {exc}") from exc
    if response.status_code != 200:
        detail = response.text.strip()[:200]
        raise ServedModelsError(
            f"{url} answered HTTP {response.status_code} loading {model}"
            + (f": {detail}" if detail else "")
        )


def _api_key(
    provider: OpenAICompatibleProviderConfig, credential_store: CredentialReader | None
) -> str | None:
    stored = (
        credential_store.get(provider.credential_name)
        if credential_store is not None and provider.credential_name
        else None
    )
    return stored or environ.get(provider.api_key_env)


__all__ = [
    "LOAD_TIMEOUT_SECONDS",
    "SERVED_MODELS_TIMEOUT_SECONDS",
    "ServedModelsError",
    "fetch_served_models",
    "load_served_model",
    "parse_served_models",
    "reported_context_window",
    "served_context_window",
]
