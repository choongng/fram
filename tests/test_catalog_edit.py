from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from tau_coding.catalog_edit import CatalogEditError, save_served_window, set_context_windows
from tau_coding.catalog_loader import user_catalog_path
from tau_coding.paths import TauPaths

CATALOG = """\
schema_version = 1

[[providers]]
name = "gpu-host"
kind = "openai-compatible"
base_url = "http://gpu-host:8080/v1"
models = ["gemma4-26b", "qwen3.8-flash"]  # the two that fit
default_model = "gemma4-26b"

[providers.context_windows]
gemma4-26b = 131072  # set by hand
"qwen3.8-flash" = 131072

# A note about the GPU host's Gemma, which must survive any edit.
[providers.model_metadata.gemma4-26b]
name = "Gemma 4 26B"

[[providers]]
name = "cpu-host"
kind = "openai-compatible"
base_url = "http://cpu-host:8080/v1"
models = ["qwen3.5-4b"]
default_model = "qwen3.5-4b"

# The CPU host's own note, before the next provider.

[[providers]]
name = "other"
kind = "openai-compatible"
base_url = "http://other/v1"
models = ["m"]
default_model = "m"
"""


def _provider(text: str, name: str) -> dict[str, object]:
    return next(p for p in tomllib.loads(text)["providers"] if p["name"] == name)


def test_a_reported_window_replaces_only_its_value() -> None:
    edited = set_context_windows(CATALOG, "gpu-host", {"gemma4-26b": 262144})

    assert "gemma4-26b = 262144  # set by hand\n" in edited
    assert _provider(edited, "gpu-host")["context_windows"] == {
        "gemma4-26b": 262144,
        "qwen3.8-flash": 131072,
    }
    assert edited.replace("262144", "131072", 1) == CATALOG


def test_a_new_window_joins_the_existing_table() -> None:
    edited = set_context_windows(CATALOG, "gpu-host", {"inkling-2": 262144})

    gpu_host = _provider(edited, "gpu-host")
    assert gpu_host["context_windows"]["inkling-2"] == 262144  # type: ignore[index]
    assert '"qwen3.8-flash" = 131072\ninkling-2 = 262144\n' in edited
    assert "# A note about the GPU host's Gemma, which must survive any edit.\n" in edited


def test_a_provider_without_windows_gets_a_table_before_the_next_ones_note() -> None:
    edited = set_context_windows(CATALOG, "cpu-host", {"qwen3.5-4b": 49152})

    assert _provider(edited, "cpu-host")["context_windows"] == {"qwen3.5-4b": 49152}
    assert (
        'default_model = "qwen3.5-4b"\n\n[providers.context_windows]\n"qwen3.5-4b" = 49152\n'
        "\n# The CPU host's own note, before the next provider.\n"
    ) in edited
    assert _provider(edited, "other") == _provider(CATALOG, "other")


def test_an_unknown_provider_is_refused() -> None:
    with pytest.raises(CatalogEditError, match="no provider named 'nobody'"):
        set_context_windows(CATALOG, "nobody", {"m": 1})


def test_inline_context_windows_are_refused() -> None:
    text = CATALOG.replace(
        'default_model = "qwen3.5-4b"', 'default_model = "qwen3.5-4b"\ncontext_windows = { m = 1 }'
    )

    with pytest.raises(CatalogEditError, match="inline table"):
        set_context_windows(text, "cpu-host", {"qwen3.5-4b": 49152})


def test_a_served_window_is_saved_in_place(tmp_path: Path) -> None:
    paths = TauPaths(home=tmp_path)
    catalog = user_catalog_path(paths)
    catalog.write_text(
        'schema_version = 1\n\n[[providers]]\nname = "lab"  # the small box\n'
        'display_name = "Lab"\nkind = "openai-compatible"\n'
        'base_url = "http://lab.invalid/v1"\napi_key_env = "LAB_API_KEY"\n'
        'docs_url = "http://lab.invalid"\nmodels = ["mimo"]\ndefault_model = "mimo"\n',
        encoding="utf-8",
    )

    save_served_window("lab", "mimo", 98304, paths=paths)

    text = catalog.read_text(encoding="utf-8")
    assert 'name = "lab"  # the small box\n' in text
    assert "[providers.context_windows]\nmimo = 98304\n" in text


def test_a_window_for_a_provider_the_user_catalog_lacks_is_not_saved(tmp_path: Path) -> None:
    paths = TauPaths(home=tmp_path)

    with pytest.raises(CatalogEditError, match="no provider named 'openai'"):
        save_served_window("openai", "gpt-5.4", 98304, paths=paths)

    assert not user_catalog_path(paths).exists()


def test_an_array_subtable_before_the_windows_stays_in_the_provider() -> None:
    text = CATALOG.replace(
        "[providers.context_windows]",
        '[[providers.notes]]\ntext = "a note"\n\n[providers.context_windows]',
    )

    edited = set_context_windows(text, "gpu-host", {"gemma4-26b": 262144})

    assert edited.count("[providers.context_windows]") == 1
    assert _provider(edited, "gpu-host")["context_windows"]["gemma4-26b"] == 262144  # type: ignore[index]


def test_a_window_follows_a_last_line_without_a_newline() -> None:
    text = CATALOG + "\n[providers.context_windows]\nm = 1"

    edited = set_context_windows(text, "other", {"n": 2})

    assert _provider(edited, "other")["context_windows"] == {"m": 1, "n": 2}
    assert edited.endswith("m = 1\nn = 2\n")
