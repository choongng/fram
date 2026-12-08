"""The providers screen's home-level calls: list, edit, probe and add models."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from tau_coding import provider_admin
from tau_coding.catalog_loader import user_catalog_path
from tau_coding.credentials import FileCredentialStore, credentials_path
from tau_coding.paths import TauPaths
from tau_coding.provider_admin import (
    ProviderEdit,
    ServedModel,
    add_provider_models,
    list_providers,
    probe_provider_models,
    provider_edit_problem,
    save_provider_edit,
)
from tau_coding.provider_config import load_provider_settings
from tau_coding.served_models import ServedModelsError

CATALOG = """\
schema_version = 1

# The box under the desk.
[[providers]]
name = "box"
display_name = "Box"
kind = "openai-compatible"
base_url = "http://box:8080/v1"
api_key_env = "BOX_KEY"
credential_name = "box"
models = ["small", "large"]
default_model = "small"
docs_url = "http://box:8080/v1"

[providers.context_windows]
small = 32768  # set by hand
"""


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TauPaths:
    monkeypatch.delenv("BOX_KEY", raising=False)
    paths = TauPaths(home=tmp_path / "home")
    path = user_catalog_path(paths)
    path.parent.mkdir(parents=True)
    path.write_text(CATALOG, encoding="utf-8")
    return paths


def _box(paths: TauPaths) -> provider_admin.ProviderInfo:
    return next(info for info in list_providers(paths) if info.name == "box")


def _catalog(paths: TauPaths) -> dict[str, object]:
    text = user_catalog_path(paths).read_text(encoding="utf-8")
    return next(p for p in tomllib.loads(text)["providers"] if p["name"] == "box")


def _edit(**change: str) -> ProviderEdit:
    values = {
        "name": "box",
        "display_name": "Box",
        "base_url": "http://box:8080/v1",
        "api_key_env": "BOX_KEY",
        "default_model": "small",
    }
    return ProviderEdit(**{**values, **change})


def test_a_custom_provider_is_listed_first_and_can_be_probed(paths: TauPaths) -> None:
    infos = list_providers(paths)
    assert infos[0].name == "box"
    box = infos[0]
    assert box.custom and box.probeable and box.takes_key and not box.has_key
    assert box.models == ("small", "large")
    anthropic = next(info for info in infos if info.name == "anthropic")
    assert not anthropic.custom and not anthropic.probeable


def test_an_edit_writes_what_changed_in_place(paths: TauPaths) -> None:
    save_provider_edit(
        _edit(base_url=" http://box:9090/v1/ ", default_model="large", api_key="sk-box"),
        paths=paths,
    )
    text = user_catalog_path(paths).read_text(encoding="utf-8")
    assert "# The box under the desk." in text and "set by hand" in text
    assert _catalog(paths)["base_url"] == "http://box:9090/v1"
    assert load_provider_settings(paths).get_provider("box").default_model == "large"
    assert FileCredentialStore(credentials_path(paths)).get("box") == "sk-box"
    box = _box(paths)
    assert box.has_key and box.default_model == "large"


def test_a_built_in_provider_keeps_its_definition(paths: TauPaths) -> None:
    anthropic = next(info for info in list_providers(paths) if info.name == "anthropic")
    model = anthropic.models[-1]
    save_provider_edit(
        ProviderEdit(
            name="anthropic",
            display_name="Mine now",
            base_url="http://elsewhere/v1",
            api_key_env="ANTHROPIC_API_KEY",
            default_model=model,
        ),
        paths=paths,
    )
    assert "elsewhere" not in user_catalog_path(paths).read_text(encoding="utf-8")
    assert load_provider_settings(paths).get_provider("anthropic").default_model == model


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"base_url": ""}, "Base URL is required"),
        ({"base_url": "box:8080"}, "starts with http"),
        ({"api_key_env": " "}, "Key variable is required"),
        ({"default_model": "huge"}, "huge is not one of box's models"),
        ({"display_name": "two\nlines"}, "one line"),
        ({"display_name": "bell\x07"}, "without control characters"),
    ],
)
def test_an_edit_the_screen_would_refuse_writes_nothing(
    paths: TauPaths, change: dict[str, str], problem: str
) -> None:
    edit = _edit(**change)
    found = provider_edit_problem(edit, _box(paths))
    assert found is not None and problem in found
    with pytest.raises(ValueError, match=problem):
        save_provider_edit(edit, paths=paths)
    assert user_catalog_path(paths).read_text(encoding="utf-8") == CATALOG


@pytest.mark.anyio
async def test_a_probe_says_what_is_served_and_writes_nothing(
    paths: TauPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str | None]] = []

    async def served(
        base_url: str, *, api_key: str | None, headers: object
    ) -> dict[str, int | None]:
        asked.append((base_url, api_key))
        return {"small": 65536, "embed": None, "new": 8192}

    monkeypatch.setattr(provider_admin, "fetch_served_models", served)
    FileCredentialStore(credentials_path(paths)).set("box", "sk-box")
    probe = await probe_provider_models("box", paths=paths)
    assert asked == [("http://box:8080/v1", "sk-box")]
    assert probe.new == ("embed", "new") and probe.unserved == ("large",)
    assert probe.summary() == "box serves 3 models, 2 not listed. Listed but not served: large."
    assert user_catalog_path(paths).read_text(encoding="utf-8") == CATALOG

    add_provider_models("box", [ServedModel("new", 8192), ServedModel("small", 65536)], paths=paths)
    box = _catalog(paths)
    assert box["models"] == ["small", "large", "new"]
    assert box["context_windows"] == {"small": 65536, "new": 8192}
    # The window set by hand is replaced in place, its comment kept.
    assert "small = 65536  # set by hand\n" in user_catalog_path(paths).read_text(encoding="utf-8")
    assert "# The box under the desk." in user_catalog_path(paths).read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_only_a_custom_server_is_probed(
    paths: TauPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unreachable(*_: object, **__: object) -> dict[str, int | None]:
        raise ServedModelsError("could not reach http://box:8080/v1/models")

    monkeypatch.setattr(provider_admin, "fetch_served_models", unreachable)
    with pytest.raises(ValueError, match="only a custom OpenAI-compatible server"):
        await probe_provider_models("anthropic", paths=paths)
    with pytest.raises(ServedModelsError, match="could not reach"):
        await probe_provider_models("box", paths=paths)
    with pytest.raises(ValueError, match="built in"):
        add_provider_models("anthropic", [ServedModel("x")], paths=paths)


def test_a_default_model_edit_leaves_the_home_s_default_provider(paths: TauPaths) -> None:
    before = load_provider_settings(paths).default_provider
    assert before != "box"
    save_provider_edit(_edit(default_model="large"), paths=paths)
    settings = load_provider_settings(paths)
    assert settings.default_provider == before
    assert settings.get_provider("box").default_model == "large"


def test_a_key_saved_for_a_custom_provider_without_a_credential_name_is_found(
    paths: TauPaths,
) -> None:
    catalog = user_catalog_path(paths)
    catalog.write_text(CATALOG.replace('credential_name = "box"\n', ""), encoding="utf-8")
    assert not _box(paths).has_key

    save_provider_edit(_edit(api_key="sk-box"), paths=paths)

    assert _catalog(paths)["credential_name"] == "box"
    assert _box(paths).has_key


def test_an_unedited_base_url_is_not_rewritten(paths: TauPaths) -> None:
    catalog = user_catalog_path(paths)
    text = CATALOG.replace('base_url = "http://box:8080/v1"', 'base_url = "http://box:8080/v1/"')
    catalog.write_text(text, encoding="utf-8")

    save_provider_edit(_edit(base_url="http://box:8080/v1/", default_model="large"), paths=paths)

    assert catalog.read_text(encoding="utf-8") == text


def test_an_edit_s_key_is_not_in_its_repr() -> None:
    assert "sk-secret" not in repr(_edit(api_key="sk-secret"))
