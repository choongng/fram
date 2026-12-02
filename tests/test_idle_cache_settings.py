"""Tests for the per-model idle_cache setting in the catalog and provider config."""

from __future__ import annotations

from pathlib import Path

import pytest

from tau_coding.catalog_loader import (
    CatalogError,
    _merge_model_metadata,
    effective_catalog,
    save_user_catalog_entries,
    user_catalog_path,
)
from tau_coding.paths import TauPaths
from tau_coding.provider_catalog import IdleCacheSettings
from tau_coding.provider_config import (
    OpenAICompatibleProviderConfig,
    ProviderConfigError,
    load_provider_settings,
    provider_settings_from_json,
)

MODEL = "deepseek-ai/DeepSeek-V4-Pro"

PROVIDER = f"""
[[providers]]
name = "nebius"
display_name = "Nebius AI Studio"
kind = "openai-compatible"
base_url = "https://api.studio.nebius.ai/v1"
api_key_env = "NEBIUS_API_KEY"
models = ["{MODEL}"]
default_model = "{MODEL}"
docs_url = "https://studio.nebius.ai/docs"
"""


def _paths_with_idle_cache(tmp_path: Path, idle_cache: str | None) -> TauPaths:
    tau_home = tmp_path / ".tau"
    tau_home.mkdir(parents=True, exist_ok=True)
    paths = TauPaths(home=tau_home)
    body = PROVIDER + f'\n[providers.model_metadata."{MODEL}"]\ncontext_window = 163840\n'
    if idle_cache is not None:
        body += f"idle_cache = {idle_cache}\n"
    user_catalog_path(paths).write_text(f"schema_version = 1\n{body}", encoding="utf-8")
    return paths


def _catalog_idle_cache(paths: TauPaths) -> IdleCacheSettings | None:
    entry = next(e for e in effective_catalog(paths) if e.name == "nebius")
    return entry.model_metadata[MODEL].idle_cache


def _raw_settings(idle_cache: object) -> dict[str, object]:
    return {
        "default_provider": "local",
        "providers": [
            {
                "type": "openai-compatible",
                "name": "local",
                "base_url": "http://localhost:11434/v1",
                "api_key_env": "LOCAL_API_KEY",
                "models": ["qwen"],
                "default_model": "qwen",
                "model_metadata": {"qwen": {"idle_cache": idle_cache}},
            }
        ],
        "scoped_models": [],
    }


def test_catalog_idle_cache_leaves_unset_keys_unset(tmp_path: Path) -> None:
    paths = _paths_with_idle_cache(tmp_path, "{ keepalive = true, timed_compact = true }")
    assert _catalog_idle_cache(paths) == IdleCacheSettings(keepalive=True, timed_compact=True)


def test_catalog_idle_cache_absent_is_none(tmp_path: Path) -> None:
    paths = _paths_with_idle_cache(tmp_path, None)
    assert _catalog_idle_cache(paths) is None


def test_catalog_idle_cache_full_keys_round_trip_through_save(tmp_path: Path) -> None:
    paths = _paths_with_idle_cache(
        tmp_path,
        "{ keepalive = true, keepalive_count = 8, timed_compact = false, "
        "timed_compact_fraction = 0.75 }",
    )
    expected = IdleCacheSettings(
        keepalive=True,
        keepalive_count=8,
        timed_compact=False,
        timed_compact_fraction=0.75,
    )
    assert _catalog_idle_cache(paths) == expected

    entry = next(e for e in effective_catalog(paths) if e.name == "nebius")
    save_user_catalog_entries([entry], paths)
    assert _catalog_idle_cache(paths) == expected


def test_catalog_idle_cache_reaches_provider_settings(tmp_path: Path) -> None:
    paths = _paths_with_idle_cache(tmp_path, "{ keepalive = true, keepalive_count = 4 }")
    provider = load_provider_settings(paths).get_provider("nebius")
    assert provider is not None
    assert provider.model_metadata[MODEL].idle_cache == IdleCacheSettings(
        keepalive=True, keepalive_count=4
    )


def test_catalog_overlay_keeps_base_idle_cache() -> None:
    base = {MODEL: {"idle_cache": {"keepalive": True, "keepalive_count": 8}}}
    overlay = {MODEL: {"context_window": 200000}}
    assert _merge_model_metadata(base, overlay)[MODEL]["idle_cache"] == {
        "keepalive": True,
        "keepalive_count": 8,
    }
    partial = {MODEL: {"idle_cache": {"timed_compact": True}}}
    assert _merge_model_metadata(base, partial)[MODEL]["idle_cache"] == {
        "keepalive": True,
        "keepalive_count": 8,
        "timed_compact": True,
    }


@pytest.mark.parametrize(
    "idle_cache",
    [
        "{ keepalive_count = 0 }",
        "{ timed_compact_fraction = 0 }",
        "{ timed_compact_fraction = 1.5 }",
        '{ keepalive = "yes" }',
        "{ keepalive_minutes = 5 }",
    ],
)
def test_catalog_rejects_bad_idle_cache(tmp_path: Path, idle_cache: str) -> None:
    paths = _paths_with_idle_cache(tmp_path, idle_cache)
    with pytest.raises(CatalogError, match=r"idle_cache"):
        effective_catalog(paths)


@pytest.mark.parametrize(
    ("idle_cache", "match"),
    [
        ({"keepalive_count": 0}, r"idle_cache\.keepalive_count"),
        ({"timed_compact_fraction": 0}, r"idle_cache\.timed_compact_fraction"),
        ({"timed_compact_fraction": 1.5}, r"idle_cache\.timed_compact_fraction"),
        ({"keepalive": "yes"}, r"idle_cache\.keepalive"),
        ({"keepalive_minutes": 5}, r"idle_cache"),
        ("on", r"idle_cache"),
    ],
)
def test_provider_config_rejects_bad_idle_cache(idle_cache: object, match: str) -> None:
    with pytest.raises(ProviderConfigError, match=match):
        provider_settings_from_json(_raw_settings(idle_cache))


def test_provider_config_idle_cache_round_trips_through_json() -> None:
    settings = provider_settings_from_json(
        _raw_settings({"keepalive": True, "timed_compact": True, "timed_compact_fraction": 1})
    )
    provider = settings.get_provider("local")
    assert isinstance(provider, OpenAICompatibleProviderConfig)
    metadata = provider.model_metadata["qwen"]
    assert metadata.idle_cache == IdleCacheSettings(
        keepalive=True, timed_compact=True, timed_compact_fraction=1.0
    )

    reparsed = provider_settings_from_json(_raw_settings(metadata.to_json()["idle_cache"]))
    reparsed_provider = reparsed.get_provider("local")
    assert isinstance(reparsed_provider, OpenAICompatibleProviderConfig)
    assert reparsed_provider.model_metadata["qwen"].idle_cache == metadata.idle_cache


def test_provider_config_idle_cache_absent_is_none() -> None:
    raw = _raw_settings(None)
    settings = provider_settings_from_json(raw)
    provider = settings.get_provider("local")
    assert isinstance(provider, OpenAICompatibleProviderConfig)
    assert provider.model_metadata["qwen"].idle_cache is None
    assert provider.model_metadata["qwen"].to_json()["idle_cache"] is None


def test_settings_over_a_base_take_only_what_they_leave_unset() -> None:
    base = IdleCacheSettings(keepalive=True, keepalive_count=8, timed_compact=True)

    merged = IdleCacheSettings(keepalive=False, timed_compact_fraction=0.5).over(base)

    assert merged == IdleCacheSettings(
        keepalive=False, keepalive_count=8, timed_compact=True, timed_compact_fraction=0.5
    )


def test_provider_model_metadata_merges_idle_cache_key_by_key() -> None:
    from tau_coding.provider_config import ProviderModelMetadata, _merge_provider_model_metadata

    catalog = {
        "m": ProviderModelMetadata(idle_cache=IdleCacheSettings(keepalive=False, keepalive_count=8))
    }
    configured = {"m": ProviderModelMetadata(idle_cache=IdleCacheSettings(keepalive=True))}

    merged = _merge_provider_model_metadata(catalog, configured)

    assert merged["m"].idle_cache == IdleCacheSettings(keepalive=True, keepalive_count=8)
