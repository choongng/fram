"""Several named llama.cpp servers, each a provider of its own."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest

from tau_coding.credentials import FileCredentialStore
from tau_coding.extensions import ExtensionRuntime
from tau_coding.extensions.builtins.llama_cpp.service import (
    LLAMA_CPP_API_KEY_ENV,
    LLAMA_CPP_ENDPOINT_ENV,
)
from tau_coding.extensions.builtins.llama_cpp.state import LLAMA_CPP_CREDENTIAL_PREFIX
from tau_coding.local_backends import LocalOperationResult
from tau_coding.paths import TauPaths
from tau_coding.resources import TauResourcePaths

pytestmark = pytest.mark.anyio

GPU = "http://gpu.test:8080"
CPU = "http://cpu.test:9090"
ENVIRONMENT = {
    LLAMA_CPP_ENDPOINT_ENV: "http://env.test:7070",
    LLAMA_CPP_API_KEY_ENV: "env-key",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Home:
    """A home whose servers each serve one model, named after their host."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.paths = TauPaths(home=tmp_path / "tau", agents_home=tmp_path / "agents")
        self.credentials = FileCredentialStore(self.paths.home / "credentials.json")
        self.requests: list[httpx2.Request] = []
        #: Set by a test for servers that take a request and never answer.
        self.hanging = False
        self.asked = asyncio.Event()

    async def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.asked.set()
        if self.hanging:
            await asyncio.Event().wait()
        if request.url.host == "off.test":
            raise httpx2.ConnectError("refused", request=request)
        if request.url.path == "/health":
            return httpx2.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            model = f"{request.url.host.split('.')[0]}-model"
            return httpx2.Response(200, json={"object": "list", "data": [{"id": model}]})
        return httpx2.Response(404)

    def start(self) -> ExtensionRuntime:
        """Load the extensions, as a new process does."""
        runtime = ExtensionRuntime(
            paths=self.paths,
            credentials=self.credentials,
            built_in_credentials=self.credentials,
            environment=ENVIRONMENT,
            built_in_http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._answer)),
        )
        runtime.load(
            TauResourcePaths(
                root=self.paths.home,
                agents_root=self.paths.agents_home,
                paths=self.paths,
                cwd=self.tmp_path / "project",
            ),
            include_resource_dirs=False,
            include_user_dir=False,
        )
        return runtime

    def keys(self) -> set[str | None]:
        names = self.credentials.names(prefix=LLAMA_CPP_CREDENTIAL_PREFIX)
        return {self.credentials.get(name) for name in names}

    def server_file(self, name: str) -> Path:
        return self.paths.llama_cpp_servers_dir / f"{name}.json"


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path)


async def _add(
    runtime: ExtensionRuntime, name: str, endpoint: str, key: str = ""
) -> LocalOperationResult:
    return await runtime.local_backend_registry.add_server(
        "llama.cpp", {"name": name, "endpoint": endpoint, "api_key": key}
    )


def _models(runtime: ExtensionRuntime) -> dict[str, tuple[str, ...]]:
    return {
        item.definition.id: tuple(model.id for model in item.definition.models)
        for item in runtime.provider_registry.effective_providers()
    }


async def test_each_added_server_is_a_provider_that_outlives_the_process(home: Home) -> None:
    runtime = home.start()
    gpu = await _add(runtime, "GPU", GPU, "gpu-key")
    cpu = await _add(runtime, "cpu", CPU)

    assert (gpu.committed, gpu.added_backend_id) == (True, "llama.cpp-gpu")
    assert (cpu.committed, cpu.added_backend_id) == (True, "llama.cpp-cpu")
    expected = {
        "llama.cpp": (),
        "llama.cpp-cpu": ("cpu-model",),
        "llama.cpp-gpu": ("gpu-model",),
    }
    assert _models(runtime) == expected

    again = home.start()
    assert _models(again) == expected
    view = again.local_backend_registry.effective("llama.cpp-gpu")
    assert view is not None
    assert view.backend.display_name == "llama.cpp (gpu)"
    assert not view.backend.recommended
    assert view.backend.reset is None
    # Starting again keeps the keys the named servers use.
    assert home.keys() == {"gpu-key"}
    assert "gpu-key" not in home.server_file("gpu").read_text()


async def test_the_environments_key_and_address_are_only_the_unnamed_servers(home: Home) -> None:
    runtime = home.start()
    await _add(runtime, "gpu", GPU, "gpu-key")
    await _add(runtime, "cpu", CPU)
    await runtime.local_backend_registry.refresh("llama.cpp")

    sent = {
        request.url.host: request.headers.get("authorization")
        for request in home.requests
        if request.url.path == "/v1/models"
    }
    assert sent == {
        "gpu.test": "Bearer gpu-key",
        "cpu.test": None,
        "env.test": "Bearer env-key",
    }


@pytest.mark.parametrize("name", ["../up", "has space", "dot.ted", "-dash", "x" * 33])
async def test_a_name_that_cannot_be_an_id_is_refused(home: Home, name: str) -> None:
    runtime = home.start()
    result = await _add(runtime, name, GPU, "key")

    assert not result.committed
    assert "server name" in result.diagnostics[0].message
    assert list(_models(runtime)) == ["llama.cpp"]
    assert home.keys() == set()


async def test_cancelling_an_addition_leaves_nothing_of_the_server(home: Home) -> None:
    runtime = home.start()
    home.hanging = True
    home.asked.clear()
    adding = asyncio.create_task(_add(runtime, "gpu", GPU, "gpu-key"))
    await asyncio.wait_for(home.asked.wait(), 5)
    assert runtime.local_backend_registry.cancel("llama.cpp", "add_server")
    result = await adding

    assert (result.cancelled, result.committed) == (True, False)
    assert not home.server_file("gpu").exists()
    assert home.keys() == set()
    assert "llama.cpp-gpu" not in _models(runtime)
    assert runtime.local_backend_registry.effective("llama.cpp-gpu") is None

    # So the name is free to try again.
    home.hanging = False
    assert (await _add(runtime, "gpu", GPU, "gpu-key")).committed
    assert _models(runtime)["llama.cpp-gpu"] == ("gpu-model",)


async def test_a_server_that_is_down_can_still_be_added(home: Home) -> None:
    runtime = home.start()
    result = await _add(runtime, "off", "http://off.test:1")
    assert result.committed
    assert runtime.local_backend_registry.effective("llama.cpp-off") is not None


async def test_a_taken_name_leaves_the_server_that_has_it_alone(home: Home) -> None:
    runtime = home.start()
    await _add(runtime, "gpu", GPU, "first")
    result = await _add(runtime, "gpu", CPU, "second")

    assert not result.committed
    assert "already" in result.diagnostics[0].message
    assert _models(runtime)["llama.cpp-gpu"] == ("gpu-model",)
    assert home.keys() == {"first"}


async def test_removing_a_server_takes_its_provider_file_and_key(home: Home) -> None:
    runtime = home.start()
    await _add(runtime, "gpu", GPU, "gpu-key")
    await _add(runtime, "cpu", CPU, "cpu-key")

    result = await runtime.local_backend_registry.remove_server("llama.cpp-gpu")

    assert result.committed
    assert result.message == "Removed llama.cpp (gpu)."
    assert list(_models(runtime)) == ["llama.cpp", "llama.cpp-cpu"]
    assert runtime.local_backend_registry.effective("llama.cpp-gpu") is None
    assert not home.server_file("gpu").exists()
    assert home.keys() == {"cpu-key"}
    # Its name is free again, and the unnamed server cannot be removed.
    assert (await _add(runtime, "gpu", GPU)).committed
    refused = await runtime.local_backend_registry.remove_server("llama.cpp")
    assert not refused.committed


async def test_a_damaged_file_breaks_its_own_server_only(home: Home) -> None:
    runtime = home.start()
    await _add(runtime, "gpu", GPU, "gpu-key")
    await _add(runtime, "cpu", CPU, "cpu-key")
    home.server_file("gpu").write_text("{ not json")
    home.requests.clear()

    again = home.start()
    # Whose key the damaged file names is unknown, so no key is cleaned up.
    assert home.keys() == {"gpu-key", "cpu-key"}
    assert _models(again)["llama.cpp-cpu"] == ("cpu-model",)

    result = await again.local_backend_registry.refresh("llama.cpp-gpu")
    assert home.requests == []  # not the default address in its place
    status = result.backend_status
    assert status is not None
    assert any("Remove this server" in item.message for item in status.diagnostics)

    assert (await again.local_backend_registry.remove_server("llama.cpp-gpu")).committed
    home.start()
    assert home.keys() == {"cpu-key"}


async def test_a_refresh_does_not_bring_back_a_server_removed_elsewhere(home: Home) -> None:
    first = home.start()
    await _add(first, "gpu", GPU)
    second = home.start()
    await second.local_backend_registry.remove_server("llama.cpp-gpu")

    await first.local_backend_registry.refresh("llama.cpp-gpu")

    assert not home.server_file("gpu").exists()
