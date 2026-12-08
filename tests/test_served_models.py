from __future__ import annotations

import json

import httpx2
import pytest

from tau_coding.provider_config import OpenAICompatibleProviderConfig
from tau_coding.served_models import (
    ServedModelsError,
    fetch_served_models,
    load_served_model,
    parse_served_models,
    served_context_window,
)


def _models_body() -> dict[str, object]:
    return {
        "object": "list",
        "data": [
            # llama-swap, for a model it has loaded: both names.
            {"id": "loaded", "context_length": 49152, "context_window": 49152},
            # llama-swap, for a model it has not loaded yet: neither.
            {"id": "unloaded", "status": {"value": "unloaded"}},
            # llama.cpp alone reports context_length only.
            {"id": "plain", "context_length": 65536},
            {"id": "nonsense", "context_length": True, "context_window": -1},
        ],
    }


def test_parse_takes_only_windows_a_model_reports() -> None:
    assert parse_served_models(_models_body()) == {
        "loaded": 49152,
        "unloaded": None,
        "plain": 65536,
        "nonsense": None,
    }


def test_parse_refuses_a_body_without_a_model_list() -> None:
    with pytest.raises(ServedModelsError):
        parse_served_models({"error": "nope"})


@pytest.mark.anyio
async def test_fetch_asks_the_models_endpoint_with_the_key() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=_models_body())

    served = await fetch_served_models(
        "http://lab.invalid/v1/",
        api_key="secret",
        transport=httpx2.MockTransport(handler),
    )

    assert served["loaded"] == 49152
    assert str(seen[0].url) == "http://lab.invalid/v1/models"
    assert seen[0].headers["Authorization"] == "Bearer secret"


@pytest.mark.anyio
async def test_fetch_reports_a_refusal_as_its_own_error() -> None:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(401, json={}))

    with pytest.raises(ServedModelsError, match="HTTP 401"):
        await fetch_served_models("http://lab.invalid/v1", transport=transport)


@pytest.mark.anyio
async def test_fetch_reports_an_unreachable_server_as_its_own_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(ServedModelsError, match="could not reach"):
        await fetch_served_models("http://lab.invalid/v1", transport=httpx2.MockTransport(handler))


@pytest.mark.anyio
async def test_a_providers_window_is_asked_for_with_its_stored_key() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=_models_body())

    class Store:
        def get(self, name: str) -> str | None:
            return {"lab": "stored-key"}.get(name)

    provider = OpenAICompatibleProviderConfig(
        name="lab",
        base_url="http://lab.invalid/v1",
        credential_name="lab",
        models=("loaded", "unloaded"),
        default_model="loaded",
        headers={"X-Host": "lab"},
    )
    transport = httpx2.MockTransport(handler)

    assert (
        await served_context_window(
            provider, "loaded", credential_store=Store(), transport=transport
        )
        == 49152
    )
    assert (
        await served_context_window(
            provider, "unloaded", credential_store=Store(), transport=transport
        )
        is None
    )
    assert seen[0].headers["Authorization"] == "Bearer stored-key"
    assert seen[0].headers["X-Host"] == "lab"


def _lab() -> OpenAICompatibleProviderConfig:
    return OpenAICompatibleProviderConfig(
        name="lab",
        base_url="http://lab.invalid/v1",
        api_key_env="LAB_TEST_KEY",
        models=("unloaded",),
        default_model="unloaded",
        headers={"X-Host": "lab"},
    )


@pytest.mark.anyio
async def test_loading_a_model_asks_it_for_one_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_TEST_KEY", "env-key")
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json={"choices": []})

    await load_served_model(_lab(), "unloaded", transport=httpx2.MockTransport(handler))

    (request,) = seen
    assert request.method == "POST"
    assert str(request.url) == "http://lab.invalid/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer env-key"
    assert request.headers["X-Host"] == "lab"
    body = json.loads(request.content)
    assert body["model"] == "unloaded"
    assert body["max_tokens"] == 1


@pytest.mark.anyio
async def test_a_refused_load_says_what_the_server_said() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404, text="no router for requested model")

    with pytest.raises(ServedModelsError, match="404 loading unloaded: no router"):
        await load_served_model(_lab(), "unloaded", transport=httpx2.MockTransport(handler))
