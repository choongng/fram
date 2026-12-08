"""Extensions that installed distributions declare through entry points."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig
from tau_coding.extension_settings import (
    ExtensionSwitches,
    read_extension_switches,
    write_extension_switches,
)
from tau_coding.extensions import ExtensionRuntime, discover_extensions, load_extensions
from tau_coding.extensions import loader as loader_module
from tau_coding.extensions import runtime as runtime_module
from tau_coding.extensions.loader import (
    DISABLE_PACKAGE_EXTENSIONS_ENV,
    OPTIONAL_PACKAGE_EXTENSION_GROUP,
    PACKAGE_EXTENSION_GROUP,
)
from tau_coding.resources import TauResourcePaths


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


PACKAGE_SETUP = """
SETUP_CALLS = []


def setup_loop(tau):
    SETUP_CALLS.append(tau)
"""


def _paths(tmp_path: Path) -> TauResourcePaths:
    return TauResourcePaths(
        root=tmp_path / "home-tau",
        cwd=tmp_path / "project",
        agents_root=tmp_path / "home-agents",
    )


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[EntryPoint]]:
    """Stand in for the installed distributions' entry points.

    A test appends `EntryPoint`s to the yielded list; `pkgext` is an importable
    module they can name, and `pkgempty` one that defines no entry point.
    """
    site = tmp_path / "site"
    site.mkdir()
    (site / "pkgext.py").write_text(PACKAGE_SETUP, encoding="utf-8")
    (site / "pkgempty.py").write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delenv(DISABLE_PACKAGE_EXTENSIONS_ENV, raising=False)
    declared: list[EntryPoint] = []

    def fake_entry_points(*, group: str) -> list[EntryPoint]:
        return [entry for entry in declared if entry.group == group]

    monkeypatch.setattr(loader_module, "entry_points", fake_entry_points)
    yield declared
    sys.modules.pop("pkgext", None)
    sys.modules.pop("pkgempty", None)


def _entry(name: str, value: str = "pkgext") -> EntryPoint:
    return EntryPoint(name=name, value=value, group=PACKAGE_EXTENSION_GROUP)


def _optional(name: str, value: str = "pkgext") -> EntryPoint:
    return EntryPoint(name=name, value=value, group=OPTIONAL_PACKAGE_EXTENSION_GROUP)


def _write_user_extension(paths: TauResourcePaths, name: str) -> None:
    directory = paths.root / "extensions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.py").write_text("def setup_loop(tau):\n    pass\n", encoding="utf-8")


def test_package_extensions_load_after_directories_and_explicit_paths(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    paths = _paths(tmp_path)
    installed.append(_entry("from_package"))
    _write_user_extension(paths, "from_user")
    explicit = tmp_path / "from_explicit.py"
    explicit.write_text("def setup_loop(tau):\n    pass\n", encoding="utf-8")

    result = load_extensions(paths, extra_paths=(explicit,))

    assert [extension.name for extension in result.extensions] == [
        "from_user",
        "from_explicit",
        "from_package",
    ]
    package = result.extensions[-1]
    assert package.source == "package"
    assert package.path is None
    assert package.source_id == "package:pkgext"
    assert result.diagnostics == ()


def test_a_same_named_directory_extension_shadows_the_package(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    paths = _paths(tmp_path)
    installed.append(_entry("shared"))
    _write_user_extension(paths, "shared")

    discovered, diagnostics = discover_extensions(paths)

    assert [(entry.name, entry.source) for entry in discovered] == [("shared", "user")]
    assert [diagnostic.message for diagnostic in diagnostics] == [
        "duplicate extension name ignored (first-loaded wins)"
    ]


@pytest.mark.parametrize(
    "flags",
    [{"include_resource_dirs": False}, {"include_user_dir": False}, {"include_packages": False}],
)
def test_package_extensions_follow_the_user_resource_switches(
    tmp_path: Path, installed: list[EntryPoint], flags: dict[str, Any]
) -> None:
    installed.append(_entry("from_package"))

    discovered, _ = discover_extensions(_paths(tmp_path), **flags)

    assert discovered == ()


def test_the_environment_disables_package_extensions_by_name(
    tmp_path: Path, installed: list[EntryPoint], monkeypatch: pytest.MonkeyPatch
) -> None:
    installed.extend([_entry("kept"), _entry("dropped"), _entry("also_dropped")])
    monkeypatch.setenv(DISABLE_PACKAGE_EXTENSIONS_ENV, "dropped, also_dropped")

    discovered, _ = discover_extensions(_paths(tmp_path))

    assert [entry.name for entry in discovered] == ["kept"]


def test_a_broken_package_extension_is_reported_and_the_rest_load(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    installed.extend(
        [
            _entry("missing", "no_such_module"),
            _entry("empty", "pkgempty"),
            _entry("works"),
        ]
    )

    result = load_extensions(_paths(tmp_path))

    assert [extension.name for extension in result.extensions] == ["works"]
    messages = {diagnostic.name: diagnostic.message for diagnostic in result.diagnostics}
    assert messages["missing"].startswith("failed to import no_such_module")
    assert messages["empty"].startswith("extension defines no entry point")
    assert {diagnostic.severity for diagnostic in result.diagnostics} == {"error"}


def test_the_runtime_runs_and_lists_a_package_extension(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    installed.append(_entry("from_package"))
    runtime = ExtensionRuntime(built_in_extensions=())

    runtime.load(_paths(tmp_path))

    import pkgext  # type: ignore[import-not-found]

    assert len(pkgext.SETUP_CALLS) == 1
    assert runtime.extension_names == ("from_package",)
    (metadata,) = runtime.extension_metadata
    assert (metadata.source, metadata.path, metadata.hidden) == ("package", None, False)


def test_an_optional_package_extension_loads_only_once_switched_on(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    installed.extend([_optional("opt"), _entry("always")])
    paths = _paths(tmp_path)

    assert [ext.name for ext in load_extensions(paths).extensions] == ["always"]

    write_extension_switches(paths.root, ExtensionSwitches(enabled=frozenset({"opt"})))
    assert [ext.name for ext in load_extensions(paths).extensions] == ["always", "opt"]

    # Switched off as well as on: off wins.
    write_extension_switches(
        paths.root,
        ExtensionSwitches(disabled=frozenset({"opt"}), enabled=frozenset({"opt"})),
    )
    assert [ext.name for ext in load_extensions(paths).extensions] == ["always"]


def test_listing_keeps_an_optional_package_extension(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    installed.append(_optional("opt"))

    discovered, _ = discover_extensions(_paths(tmp_path))

    assert [(entry.name, entry.on_by_default) for entry in discovered] == [("opt", False)]


@pytest.mark.anyio
async def test_the_session_switches_an_optional_package_extension(
    tmp_path: Path, installed: list[EntryPoint]
) -> None:
    # Its own module: two entry points naming one module share a source.
    (tmp_path / "site" / "pkgopt.py").write_text(PACKAGE_SETUP, encoding="utf-8")
    installed.extend([_optional("opt", "pkgopt"), _entry("always")])
    paths = _paths(tmp_path)
    assert paths.cwd is not None
    paths.cwd.mkdir(parents=True)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            storage=JsonlSessionStorage(tmp_path / "session.jsonl"),
            cwd=paths.cwd,
            resource_paths=paths,
        )
    )
    try:
        choices = {choice.name: choice for choice in session.extension_choices}
        assert (choices["opt"].enabled, choices["opt"].on_by_default) == (False, False)
        assert choices["always"].enabled
        assert "opt" not in session.extension_names

        # Only a choice that differs from the default is written.
        assert session.set_extensions_enabled({"opt": True, "always": True}) == ("opt",)
        assert read_extension_switches(paths.root) == ExtensionSwitches(enabled=frozenset({"opt"}))
        await session.reload()
        assert "opt" in session.extension_names

        assert session.set_extensions_enabled({"opt": False}) == ("opt",)
        assert read_extension_switches(paths.root) == ExtensionSwitches()
        await session.reload()
        assert "opt" not in session.extension_names
    finally:
        await session.aclose()
        sys.modules.pop("pkgopt", None)


class _Registered:
    """Stands in for `ExecutorAPI`, keeping the tools registered with it."""

    def __init__(self) -> None:
        self.tools: list[str] = []

    def register_tool(self, spec: object, execute: object) -> None:
        self.tools.append(getattr(spec, "name", ""))


def test_fram_ships_the_ipython_tool_as_a_package_extension_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DISABLE_PACKAGE_EXTENSIONS_ENV, raising=False)
    paths = _paths(tmp_path)
    assert "ipython" not in [extension.name for extension in load_extensions(paths).extensions]

    write_extension_switches(paths.root, ExtensionSwitches(enabled=frozenset({"ipython"})))
    result = load_extensions(paths)
    found = {extension.name: extension for extension in result.extensions}
    registered = _Registered()
    setup = found["ipython"].setup_executor
    assert setup is not None
    setup(registered)

    assert found["ipython"].source == "package"
    assert registered.tools == ["ipython"]
    # An executor process names it by module, and a sandbox's has `tau_exec`
    # but not `tau_coding`.
    request = runtime_module._executor_request(found["ipython"], [])
    assert not isinstance(request, str)
    assert (request.module, request.attribute) == ("tau_exec.ipython_tool", "setup_executor")


def test_the_environment_leaves_out_the_ipython_extension_even_switched_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DISABLE_PACKAGE_EXTENSIONS_ENV, "ipython")
    paths = _paths(tmp_path)
    write_extension_switches(paths.root, ExtensionSwitches(enabled=frozenset({"ipython"})))

    result = load_extensions(paths)

    assert "ipython" not in [extension.name for extension in result.extensions]
