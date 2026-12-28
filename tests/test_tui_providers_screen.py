"""The providers screen: list, edit, probe and add models through the client."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from textual.app import App
from textual.screen import ModalScreen, Screen
from textual.widgets import Input, ListView, Select, SelectionList, Static

from tau_coding.commands import CommandResult
from tau_coding.provider_admin import ProviderEdit, ProviderInfo, ProviderProbe, ServedModel
from tau_coding.tui.app import TauTuiApp, _textual_theme_for_tau_theme
from tau_coding.tui.config import TAU_DARK_THEME
from tau_coding.tui.dialogs import ButtonRow
from tau_coding.tui.providers_screen import (
    ProviderEditScreen,
    ProviderProbeScreen,
    ProvidersScreen,
)
from test_tui_app import FakeSession

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


BOX = ProviderInfo(
    name="box",
    display_name="Box",
    kind="openai-compatible",
    base_url="http://box:8080/v1",
    api_key_env="BOX_KEY",
    models=("small", "large"),
    default_model="small",
    custom=True,
    has_key=True,
    takes_key=True,
    probeable=True,
)
ANTHROPIC = ProviderInfo(
    name="anthropic",
    display_name="Anthropic",
    kind="anthropic",
    base_url="",
    api_key_env="ANTHROPIC_API_KEY",
    models=("claude-a", "claude-b"),
    default_model="claude-a",
    custom=False,
    has_key=False,
    takes_key=True,
    probeable=False,
)


class FakeProviders:
    """A client's provider calls, kept in memory and recorded."""

    def __init__(self) -> None:
        self.providers = [BOX, ANTHROPIC]
        self.saved: list[ProviderEdit] = []
        self.added: list[tuple[str, tuple[ServedModel, ...]]] = []
        self.probe = ProviderProbe(
            provider="box",
            served=(ServedModel("small", 65536), ServedModel("embed"), ServedModel("new", 8192)),
            new=("embed", "new"),
            unserved=("large",),
        )

    async def list_providers(self) -> Sequence[ProviderInfo]:
        return tuple(self.providers)

    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        self.saved.append(edit)
        self.providers[0] = replace(self.providers[0], base_url=edit.base_url)

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        return self.probe

    async def add_provider_models(self, provider_name: str, served: Sequence[ServedModel]) -> None:
        self.added.append((provider_name, tuple(served)))


def _app(screen: Screen[Any]) -> App[None]:
    class TestApp(App[None]):
        CSS = TauTuiApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.register_theme(_textual_theme_for_tau_theme(TAU_DARK_THEME.name))
            self.theme = TAU_DARK_THEME.name

        def on_mount(self) -> None:
            self.push_screen(screen)

    return TestApp()


def _detail(screen: ProvidersScreen) -> str:
    return str(screen.query_one("#providers-detail", Static).render())


async def test_the_list_shows_each_provider_and_the_highlighted_one_s_settings() -> None:
    screen = ProvidersScreen(FakeProviders(), theme=TAU_DARK_THEME)
    async with _app(screen).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert len(screen.query_one("#providers-list", ListView)) == 2
        assert "http://box:8080/v1" in _detail(screen)
        assert not screen.query_one(ButtonRow).is_dimmed("probe")

        await pilot.press("down")
        await pilot.pause()
        assert screen.highlighted == ANTHROPIC
        assert "set ANTHROPIC_API_KEY" in _detail(screen)
        assert "come from the catalog" in _detail(screen)
        assert screen.query_one(ButtonRow).is_dimmed("probe")


async def test_an_edit_is_saved_through_the_client_and_the_list_read_again() -> None:
    client = FakeProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        edit = app.screen
        assert isinstance(edit, ProviderEditScreen)
        assert edit.query_one("#provider-edit-display-name", Input).has_focus

        # A problem is named and the dialog stays open.
        edit.query_one("#provider-edit-base-url", Input).value = "box:9090"
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is edit
        problem = str(edit.query_one("#provider-edit-problem", Static).render())
        assert "starts with http" in problem

        edit.query_one("#provider-edit-base-url", Input).value = "http://box:9090/v1"
        edit.query_one("#provider-edit-default-model", Select).value = "large"
        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.pause()
        assert app.screen is screen
        assert client.saved == [
            ProviderEdit(
                name="box",
                display_name="Box",
                base_url="http://box:9090/v1",
                api_key_env="BOX_KEY",
                default_model="large",
            )
        ]
        assert "http://box:9090/v1" in _detail(screen)


async def test_a_built_in_provider_edits_only_its_default_and_key() -> None:
    screen = ProviderEditScreen(ANTHROPIC, theme=TAU_DARK_THEME)
    async with _app(screen).run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert not screen.query("#provider-edit-base-url")
        assert screen.query_one("#provider-edit-default-model", Select).has_focus
        key = screen.query_one("#provider-edit-api-key", Input)
        assert key.password and key.placeholder == "Paste API key"


async def test_a_probe_adds_the_models_left_ticked() -> None:
    client = FakeProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        await pilot.pause()
        probe = app.screen
        assert isinstance(probe, ProviderProbeScreen)
        summary = str(probe.query_one("#provider-probe-summary", Static).render())
        assert "Listed but not served: large" in summary
        ticks = probe.query_one("#provider-probe-list", SelectionList)
        assert set(ticks.selected) == {"embed", "new"}

        ticks.deselect("embed")
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert client.added == [("box", (ServedModel("small", 65536), ServedModel("new", 8192)))]


async def test_a_built_in_provider_is_not_probed() -> None:
    client = FakeProviders()
    client.providers = [ANTHROPIC]
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        assert app.screen is screen
        assert client.added == []


@pytest.mark.parametrize("opened_by", ["command", "settings"])
async def test_the_app_opens_the_screen_on_the_session_s_providers(
    opened_by: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_HOME", str(tmp_path / ".fram"))

    class Session(FakeSession):
        def handle_command(self, text: str) -> CommandResult:
            if text == "/providers":
                return CommandResult(handled=True, providers_requested=True)
            return super().handle_command(text)

    app = TauTuiApp(Session())
    async with app.run_test(size=(120, 40)) as pilot:
        if opened_by == "command":
            app.query_one("#prompt").value = "/providers"
            await pilot.press("enter")
        else:
            app._open_setting_screen("providers")
        await pilot.pause()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, ProvidersScreen)
        names = {info.name for info in screen.providers}
        assert {"anthropic", "openai"} <= names

        # Centred, and its list takes the arrows ahead of the prompt's history.
        box = screen.query_one("#providers-screen").region
        assert box.x > 0 and box.y > 0
        await pilot.press("down")
        await pilot.pause()
        assert screen.query_one("#providers-list", ListView).index == 1
        assert screen.highlighted == screen.providers[1]


class GatedProviders(FakeProviders):
    """Provider calls whose probe waits until the test lets it answer."""

    def __init__(self) -> None:
        super().__init__()
        self.answer = asyncio.Event()
        self.asked = asyncio.Event()

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        self.asked.set()
        await self.answer.wait()
        return self.probe


class FailingProviders(FakeProviders):
    async def save_provider_edit(self, edit: ProviderEdit) -> None:
        raise ValueError("the catalog is read-only")

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        raise ValueError("could not reach http://box:8080/v1/models")


def _status(screen: ProvidersScreen) -> str:
    return str(screen.query_one("#providers-status", Static).render())


async def test_closing_the_screen_during_a_probe_is_not_an_error() -> None:
    client = GatedProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await client.asked.wait()
        await pilot.press("escape")
        await pilot.pause()
        client.answer.set()
        await pilot.pause()
        await pilot.pause()
        assert not isinstance(app.screen, ProvidersScreen | ProviderProbeScreen)


async def test_a_provider_is_not_edited_during_its_probe() -> None:
    client = GatedProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await client.asked.wait()
        await pilot.pause()
        assert screen.query_one(ButtonRow).is_dimmed("edit")
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is screen

        client.answer.set()
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, ProviderProbeScreen)


async def test_a_probe_that_ends_under_another_dialog_opens_nothing() -> None:
    client = GatedProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    other: ModalScreen[None] = ModalScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await client.asked.wait()
        await app.push_screen(other)
        client.answer.set()
        await pilot.pause()
        await pilot.pause()
        assert app.screen is other


async def test_a_failed_save_or_probe_is_said_on_the_screen() -> None:
    client = FailingProviders()
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    app = _app(screen)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ProviderEditScreen)
        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.pause()
        assert app.screen is screen
        assert "Could not save box: the catalog is read-only" in _status(screen)

        await pilot.press("p")
        await pilot.pause()
        await pilot.pause()
        assert app.screen is screen
        assert "Could not probe box: could not reach" in _status(screen)
        assert not screen.query_one(ButtonRow).is_dimmed("edit")


async def test_the_app_does_not_open_the_screen_during_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAU_HOME", str(tmp_path / ".fram"))
    session = FakeSession()
    app = TauTuiApp(session)
    notifications: list[str] = []

    def fake_notify(message: str, **kwargs: object) -> None:
        notifications.append(message)

    app._notify = fake_notify  # type: ignore[method-assign]
    async with app.run_test(size=(120, 40)) as pilot:
        session.is_running = True
        app._open_providers_screen()
        await pilot.pause()
        assert not isinstance(app.screen, ProvidersScreen)
        assert notifications == ["Providers can be changed only between runs."]


@pytest.mark.parametrize("size", [(120, 40), (80, 24), (60, 18)])
async def test_the_layout_stays_put_while_the_highlight_moves(size: tuple[int, int]) -> None:
    client = FakeProviders()
    many = tuple(f"a-rather-long-model-name-{index}" for index in range(20))
    client.providers = [
        replace(BOX, name="bare", display_name="Bare", api_key_env="", models=("only",)),
        BOX,
        replace(ANTHROPIC, name="many", display_name="Many", models=many),
        ANTHROPIC,
    ]
    screen = ProvidersScreen(client, theme=TAU_DARK_THEME)
    parts = ("#providers-screen", "#providers-list", "#providers-detail", "#providers-buttons")

    async with _app(screen).run_test(size=size) as pilot:
        await pilot.pause()
        await pilot.pause()

        def layout() -> list[Any]:
            return [screen.query_one(part).region for part in parts]

        first = layout()
        for provider in client.providers:
            assert screen.highlighted == provider
            assert layout() == first
            await pilot.press("down")
            await pilot.pause()
        if size == (120, 40):
            # A tall terminal gives the pane the height set for the longest
            # provider, though a shorter one is shown when it is laid out.
            detail = screen.query_one("#providers-detail")
            assert detail.styles.height is not None
            assert detail.region.height == detail.styles.height.value
        # The buttons are inside the box, not pushed out of it.
        assert first[3].bottom < first[0].bottom

        # A probe's line has its row too.
        screen.query_one("#providers-list", ListView).index = 1
        screen.probing = "box"
        screen._show_highlighted()
        await pilot.pause()
        assert "Asking box" in _detail(screen)
        assert layout() == first
