"""Textual lifecycle tests for the provider-neutral local-backend host."""

import asyncio
from io import StringIO

import pytest
from rich.console import Console
from textual.app import App
from textual.events import Key
from textual.widgets import Input, Label, ListView, ProgressBar, Select, Static

from tau_coding.extensions import (
    DynamicProvider,
    DynamicProviderRegistry,
    LocalArtifactOption,
    LocalBackend,
    LocalBackendRegistry,
    LocalBackendStatus,
    LocalConfigField,
    LocalConfigureResult,
    LocalConfigureSpec,
    LocalConfirmationChoice,
    LocalConfirmationRequest,
    LocalDiagnostic,
    LocalModel,
    LocalOperationResult,
    LocalProgress,
    LocalSearchResult,
    NoAuth,
    OpenAICompatibleTransport,
    ProviderModel,
)
from tau_coding.local_backends import LocalConfigValues
from tau_coding.tui.config import TAU_DARK_THEME
from tau_coding.tui.dialogs import ButtonRow, ChoiceDialog, RowButton
from tau_coding.tui.local_backends import (
    LocalBackendPickerScreen,
    LocalBackendScreen,
    LocalChoiceConfirmScreen,
    LocalConfigureScreen,
    LocalModelActionScreen,
    LocalSearchResultsScreen,
    confirmation_screen,
)
from tau_coding.tui.themes import textual_theme_for_tui_theme

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Host(App[None]):
    def on_mount(self) -> None:
        # Shared dialogs draw with Tau's theme variables.
        theme = textual_theme_for_tui_theme(TAU_DARK_THEME.name)
        self.register_theme(theme)
        self.theme = theme.name

    def compose(self):
        yield Static("host")


def _registry(
    *,
    refresh=None,
    reset=None,
    load_model=None,
    unload_model=None,
    download_model=None,
    recommended: bool = False,
) -> LocalBackendRegistry:
    providers = DynamicProviderRegistry(generation_id="generation")
    providers.register(
        "source",
        DynamicProvider(
            id="provider",
            display_name="Provider",
            models=(ProviderModel("model"),),
            default_model="model",
            transport=OpenAICompatibleTransport(
                base_url="http://example.test/v1",
                auth=NoAuth(),
            ),
        ),
    )
    registry = LocalBackendRegistry(providers, generation_id="generation")

    async def status(context):
        del context
        return LocalBackendStatus(
            state="ready",
            models=(LocalModel("model"),),
            selected_model="model",
            actions=("refresh", "use", "reset"),
        )

    registry.register(
        "source",
        LocalBackend(
            id="backend",
            provider_id="provider",
            display_name="Backend",
            configure_spec=LocalConfigureSpec(),
            configure=lambda values, context: LocalConfigureResult(committed=True),
            status=status,
            refresh=refresh or status,
            reset=reset,
            load_model=load_model,
            unload_model=unload_model,
            download_model=download_model,
            recommended=recommended,
        ),
    )
    return registry


async def test_single_backend_is_preselected_but_requires_explicit_confirmation() -> None:
    registry = _registry(recommended=True)
    selected: list[str | None] = []
    app = _Host()

    async with app.run_test() as pilot:
        app.push_screen(
            LocalBackendPickerScreen(registry, theme=TAU_DARK_THEME),
            callback=selected.append,
        )
        await pilot.pause()

        picker = app.screen
        assert picker.selected == "backend"
        label = picker.query_one("#local-backend-list").children[0].query_one(Label)
        assert "Recommended" in label.render().plain
        row = picker.query_one(ButtonRow)
        assert [b.label for b in row.buttons] == ["Cancel", "Open"]
        assert not row.is_dimmed("select_cursor")
        await pilot.press("enter")
        await pilot.pause()

    assert selected == ["backend"]
    await registry.aclose()


async def test_backend_open_auto_refreshes_and_renders_clickable_models() -> None:
    refreshed = asyncio.Event()

    async def refresh(context):
        del context
        refreshed.set()
        return LocalBackendStatus(
            state="ready",
            endpoint_display="http://127.0.0.1:8080/v1",
            models=(LocalModel("downloaded", "Downloaded model", "unloaded"),),
            actions=("refresh", "load_model"),
        )

    loaded: list[str] = []

    async def load_model(model_id, context):
        del context
        loaded.append(model_id)
        return LocalOperationResult(
            backend_status=LocalBackendStatus(
                state="ready",
                models=(LocalModel(model_id, "Downloaded model", "loaded"),),
                selected_model=model_id,
                actions=("refresh", "load_model", "use"),
            ),
            committed=True,
        )

    registry = _registry(refresh=refresh, load_model=load_model)
    app = _Host()

    async with app.run_test() as pilot:
        app.push_screen(LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME))
        await refreshed.wait()
        await pilot.pause()

        screen = app.screen
        status = screen.query_one("#local-backend-status", Static).render().plain
        assert "http://127.0.0.1:8080/v1" in status
        assert screen.query_one("#local-backend-progress", Static).styles.display == "none"
        model_list = screen.query_one("#local-model-list", ListView)
        action_menu = screen.query_one("#local-action-menu", ListView)
        assert model_list is not action_menu
        assert "Refresh" in action_menu.children[0].query_one(Label).render().plain
        label = model_list.children[0].query_one(Label).render().plain
        assert "Downloaded model" in label
        assert "available to load" in label
        assert model_list.has_focus
        assert model_list.border_title == "Models — focused"
        assert action_menu.border_title == "Actions"
        buttons = screen.query_one(ButtonRow)
        assert [b.label for b in buttons.buttons] == ["Close"]
        assert screen.query_one("#local-backend-footer", Static).render().plain == (
            "Enter loads the model · Tab moves to the next section"
        )

        await pilot.press("tab")
        assert action_menu.has_focus
        assert action_menu.border_title == "Actions — focused"
        assert [b.label for b in buttons.buttons] == ["Close"]
        assert screen.query_one("#local-backend-footer", Static).render().plain == (
            "Enter refreshes · Tab moves to the next section"
        )
        await pilot.press("shift+tab")
        assert model_list.has_focus

        await pilot.click(model_list.children[0])
        await pilot.pause()
        assert loaded == ["downloaded"]
        assert "loaded" in model_list.children[0].query_one(Label).render().plain

    await registry.aclose()


async def test_download_progress_renders_fraction_and_remaining_detail() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def refresh(context):
        del context
        return LocalBackendStatus(
            state="ready",
            actions=("refresh", "download_model"),
        )

    async def download_model(model_id, context):
        assert model_id == "owner/repo:Q4_K_M"
        context.report_progress(
            LocalProgress(
                "Downloading owner/repo:Q4_K_M… 4.0 GiB remaining",
                fraction=0.25,
            )
        )
        # A catalog poll can only report the state, not byte progress. It must
        # not replace the newer determinate SSE update.
        context.report_progress(LocalProgress("Downloading owner/repo:Q4_K_M…"))
        started.set()
        await release.wait()
        return LocalOperationResult(message="Download complete.", committed=True)

    registry = _registry(refresh=refresh, download_model=download_model)
    app = _Host()

    async with app.run_test() as pilot:
        screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
        app.push_screen(screen)
        await pilot.pause()
        screen._start_operation(
            "download_model",
            model_id="owner/repo:Q4_K_M",
            confirmation="download",
        )
        await started.wait()
        await pilot.pause()

        progress = screen.query_one("#local-backend-progress", Static).render().plain
        progress_bar = screen.query_one("#local-backend-progress-bar", ProgressBar)
        assert "4.0 GiB remaining" in progress
        assert screen.query_one("#local-backend-progress", Static).styles.display == "block"
        assert progress_bar.styles.display == "block"
        assert progress_bar.progress == 0.25
        assert (
            progress_bar.size.width == screen.query_one("#local-backend-screen").content_size.width
        )
        bar = progress_bar.query_one("#bar")
        assert bar.size.width == progress_bar.content_size.width
        console = Console(width=bar.size.width, record=True, file=StringIO())
        console.print(bar.render())
        rendered_bar = console.export_text().strip()
        assert "█" in rendered_bar
        assert "─" in rendered_bar

        release.set()
        await screen._worker
        assert progress_bar.styles.display == "none"

    await registry.aclose()


async def test_clicking_loaded_model_uses_exact_model_id() -> None:
    async def refresh(context):
        del context
        return LocalBackendStatus(
            state="ready",
            models=(
                LocalModel("first", state="loaded"),
                LocalModel("second", state="sleeping"),
            ),
            actions=("refresh",),
        )

    used: list[tuple[str, str]] = []
    registry = _registry(refresh=refresh)
    app = _Host()

    async def use(provider_id: str, model_id: str) -> None:
        used.append((provider_id, model_id))

    async with app.run_test() as pilot:
        app.push_screen(
            LocalBackendScreen(
                registry,
                "backend",
                theme=TAU_DARK_THEME,
                on_use=use,
            )
        )
        await pilot.pause()
        model_list = app.screen.query_one("#local-model-list", ListView)
        model_list.index = 1
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)
        assert app.screen.highlighted.value == "use"  # the recommended answer
        await pilot.press("enter")
        await pilot.pause()

    assert used == [("provider", "second")]
    await registry.aclose()


async def test_confirmation_preselects_cancel_without_recommending_it() -> None:
    request = LocalConfirmationRequest(
        "Download a large model?",
        (
            LocalConfirmationChoice("download", "Start download"),
            LocalConfirmationChoice("cancel", "Cancel"),
            LocalConfirmationChoice("small", "Download a smaller variant"),
            LocalConfirmationChoice("later", "Remind me later"),
        ),
    )
    app = _Host()

    async with app.run_test() as pilot:
        app.push_screen(LocalChoiceConfirmScreen(request, theme=TAU_DARK_THEME))
        await pilot.pause()

        choices = app.screen.query_one("#local-choice-list", ListView)
        assert choices.index == 1
        assert all(
            "recommended" not in item.query_one(Label).render().plain for item in choices.children
        )


async def test_clicking_choose_dismisses_with_the_highlighted_answer() -> None:
    request = LocalConfirmationRequest(
        "Download a large model?",
        (
            LocalConfirmationChoice("download", "Start download"),
            LocalConfirmationChoice("cancel", "Cancel"),
            LocalConfirmationChoice("small", "Download a smaller variant"),
            LocalConfirmationChoice("later", "Remind me later"),
        ),
    )
    app = _Host()
    chosen: list[str | None] = []

    async with app.run_test() as pilot:
        screen = LocalChoiceConfirmScreen(request, theme=TAU_DARK_THEME)
        app.push_screen(screen, chosen.append)
        await pilot.pause()
        row = screen.query_one(ButtonRow)
        assert all(hasattr(screen, f"action_{b.value}") for b in row.buttons)
        assert [b.label for b in row.buttons] == ["Cancel", "Choose"]

        await pilot.press("down")
        await pilot.click(row.query(RowButton).last())
        await pilot.pause()

    assert chosen == ["small"]


async def test_backend_picker_with_no_backends_dims_open() -> None:
    registry = LocalBackendRegistry(
        DynamicProviderRegistry(generation_id="generation"), generation_id="generation"
    )
    app = _Host()
    selected: list[str | None] = []

    async with app.run_test() as pilot:
        screen = LocalBackendPickerScreen(registry, theme=TAU_DARK_THEME)
        app.push_screen(screen, selected.append)
        await pilot.pause()
        row = screen.query_one(ButtonRow)
        assert all(hasattr(screen, f"action_{b.value}") for b in row.buttons)
        assert row.is_dimmed("select_cursor")
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is screen

        await pilot.press("escape")
        await pilot.pause()

    assert selected == [None]
    await registry.aclose()


async def test_a_short_confirmation_is_an_alert_starting_on_cancel() -> None:
    request = LocalConfirmationRequest(
        "Download a large model?",
        (
            LocalConfirmationChoice("download", "Start download"),
            LocalConfirmationChoice("cancel", "Cancel"),
        ),
    )
    screen = confirmation_screen(request, theme=TAU_DARK_THEME)
    assert isinstance(screen, ChoiceDialog)
    assert [button.label for button in screen.buttons] == ["Cancel", "Start download"]
    assert screen.highlighted.value == "cancel"


async def test_a_recommended_answer_is_the_rightmost_default() -> None:
    request = LocalConfirmationRequest(
        "Choose an action.",
        (
            LocalConfirmationChoice("use", "Use model", True),
            LocalConfirmationChoice("unload", "Unload model"),
            LocalConfirmationChoice("cancel", "Cancel"),
        ),
    )
    screen = confirmation_screen(request, theme=TAU_DARK_THEME)
    assert isinstance(screen, ChoiceDialog)
    assert [button.value for button in screen.buttons] == ["unload", "cancel", "use"]
    assert screen.highlighted.value == "use"


async def test_more_than_three_answers_are_a_list() -> None:
    request = LocalConfirmationRequest(
        "Pick one.",
        tuple(LocalConfirmationChoice(str(n), f"Choice {n}") for n in range(4)),
    )
    assert isinstance(confirmation_screen(request, theme=TAU_DARK_THEME), LocalChoiceConfirmScreen)


async def test_answers_too_long_for_one_row_are_a_list() -> None:
    request = LocalConfirmationRequest(
        "Another model is loaded.",
        (
            LocalConfirmationChoice("cancel", "Cancel"),
            LocalConfirmationChoice("keep", "Load model and keep existing models"),
            LocalConfirmationChoice("unload", "Unload existing models and load"),
        ),
    )
    assert isinstance(confirmation_screen(request, theme=TAU_DARK_THEME), LocalChoiceConfirmScreen)


async def test_a_single_answer_is_a_list() -> None:
    request = LocalConfirmationRequest(
        "Continue?", (LocalConfirmationChoice("continue", "Continue"),)
    )
    assert isinstance(confirmation_screen(request, theme=TAU_DARK_THEME), LocalChoiceConfirmScreen)


async def test_search_results_preselect_recommended_download_variant() -> None:
    selected: list[str | None] = []
    app = _Host()
    results = (
        LocalSearchResult(
            "owner/repo",
            "owner/repo",
            options=(
                LocalArtifactOption("owner/repo:Q8_0", "Q8_0", 8_000_000_000),
                LocalArtifactOption(
                    "owner/repo:Q4_K_M",
                    "Q4_K_M",
                    4_000_000_000,
                    recommended=True,
                ),
            ),
        ),
    )

    async with app.run_test() as pilot:
        app.push_screen(
            LocalSearchResultsScreen(results, theme=TAU_DARK_THEME),
            callback=selected.append,
        )
        await pilot.pause()

        model_list = app.screen.query_one("#local-search-results-list", ListView)
        assert model_list.index == 1
        assert "recommended" in model_list.children[1].query_one(Label).render().plain
        model_list.action_select_cursor()
        await pilot.pause()

    assert selected == ["owner/repo:Q4_K_M"]


async def test_configuration_screen_renders_text_secret_and_choice_fields() -> None:
    spec = LocalConfigureSpec(
        (
            LocalConfigField("endpoint", "Endpoint", "text"),
            LocalConfigField("token", "Token", "secret"),
            LocalConfigField("profile", "Profile", "choice", choices=("fast", "safe")),
        )
    )
    app = _Host()

    async with app.run_test() as pilot:
        app.push_screen(LocalConfigureScreen(spec, theme=TAU_DARK_THEME))
        await pilot.pause()

        assert len(tuple(app.screen.query(Input))) == 2
        assert app.screen.query_one("#local-config-input-1", Input).password is True
        assert app.screen.query_one("#local-config-input-2", Select)


async def test_configuration_saves_from_any_field_but_marks_an_empty_required_one() -> None:
    spec = LocalConfigureSpec(
        (
            LocalConfigField("endpoint", "Endpoint", "text", required=True),
            LocalConfigField("token", "Token", "secret"),
        )
    )
    app = _Host()
    saved: list[LocalConfigValues | None] = []

    async with app.run_test() as pilot:
        screen = LocalConfigureScreen(spec, theme=TAU_DARK_THEME)
        app.push_screen(screen, saved.append)
        await pilot.pause()
        screen.query_one("#local-config-input-1", Input).focus()
        await pilot.press("enter")
        await pilot.pause()

        endpoint = screen.query_one("#local-config-input-0", Input)
        assert saved == []
        assert endpoint.has_class("-invalid")
        assert endpoint.has_focus

        endpoint.value = "http://localhost:8080"
        await pilot.pause()
        assert not endpoint.has_class("-invalid")
        await pilot.press("enter")
        await pilot.pause()

    assert len(saved) == 1
    assert saved[0] is not None
    assert dict(saved[0]) == {"endpoint": "http://localhost:8080", "token": ""}


async def test_model_action_continue_waits_for_a_model_and_can_be_clicked() -> None:
    app = _Host()
    chosen: list[str | None] = []

    async with app.run_test() as pilot:
        screen = LocalModelActionScreen("Download model", theme=TAU_DARK_THEME)
        app.push_screen(screen, chosen.append)
        await pilot.pause()
        row = screen.query_one(ButtonRow)
        # Every button runs an action the screen has.
        assert all(hasattr(screen, f"action_{b.value}") for b in row.buttons)
        assert row.is_dimmed("submit")

        await pilot.press("enter")
        await pilot.pause()
        assert chosen == []

        screen.query_one("#local-model-action-input", Input).value = "owner/repo"
        await pilot.pause()
        assert not row.is_dimmed("submit")
        await pilot.click(row.query(RowButton).last())
        await pilot.pause()

    assert chosen == ["owner/repo"]


async def test_closing_download_modal_detaches_and_reopen_offers_explicit_cancel() -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def refresh(context):
        del context
        return LocalBackendStatus(state="ready", actions=("refresh", "download_model"))

    async def download_model(model_id, context):
        del model_id
        context.report_progress(
            LocalProgress("Downloading owner/repo:Q4_K_M… 3.0 GiB remaining", fraction=0.25)
        )
        # A later state-only poll must not replace byte progress when reattaching.
        context.report_progress(LocalProgress("Downloading owner/repo:Q4_K_M…"))
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    registry = _registry(refresh=refresh, download_model=download_model)
    app = _Host()

    async with app.run_test() as pilot:
        screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
        app.push_screen(screen)
        await pilot.pause()
        screen._start_operation(
            "download_model",
            model_id="owner/repo:Q4_K_M",
            confirmation="download",
        )
        await entered.wait()
        worker = screen._worker
        assert worker is not None

        screen.action_cancel()
        await pilot.pause()

        assert cancelled.is_set() is False
        assert worker.done() is False
        assert registry.operation_running("backend", "download_model") is True

        reopened = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
        app.push_screen(reopened)
        await pilot.pause()
        labels = [
            item.query_one(Label).render().plain
            for item in reopened.query_one("#local-action-menu", ListView).children
        ]
        assert "Cancel active download…" in labels
        server_status = reopened.query_one("#local-backend-status", Static).render().plain
        assert "State: ready" in server_status
        assert "Looking for a local server" not in server_status
        progress = reopened.query_one("#local-backend-progress", Static).render().plain
        progress_bar = reopened.query_one("#local-backend-progress-bar", ProgressBar)
        assert "3.0 GiB remaining" in progress
        assert progress_bar.styles.display == "block"
        assert progress_bar.progress == 0.25
        assert progress_bar.query_one("#bar").size.width == progress_bar.content_size.width

        reopened._confirm_cancel_download()
        await pilot.pause()
        alert = app.screen
        assert isinstance(alert, ChoiceDialog)
        assert [button.label for button in alert.buttons] == [
            "Keep downloading",
            "Cancel download",
        ]
        assert alert.highlighted.label == "Keep downloading"
        assert alert.buttons[1].role == "destructive"
        await pilot.press("right", "enter")
        await worker
        assert cancelled.is_set()
        assert registry.operation_running("backend", "download_model") is False

    await registry.aclose()


async def test_detached_download_completion_immediately_shows_model_available() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = False

    def status() -> LocalBackendStatus:
        return LocalBackendStatus(
            state="ready",
            models=(
                LocalModel(
                    "owner/repo:Q4_K_M",
                    state="unloaded" if completed else "downloading",
                ),
            ),
            actions=("refresh", "download_model", "load_model"),
        )

    async def refresh(context):
        del context
        return status()

    async def download_model(model_id, context):
        nonlocal completed
        del model_id
        context.report_progress(LocalProgress("Downloading owner/repo:Q4_K_M…", fraction=0.75))
        entered.set()
        await release.wait()
        completed = True
        return LocalOperationResult(
            backend_status=status(),
            message="Server-side download completed.",
            committed=True,
        )

    registry = _registry(refresh=refresh, download_model=download_model)
    app = _Host()

    async with app.run_test() as pilot:
        screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
        app.push_screen(screen)
        await pilot.pause()
        screen._start_operation(
            "download_model",
            model_id="owner/repo:Q4_K_M",
            confirmation="download",
        )
        await entered.wait()
        worker = screen._worker
        assert worker is not None
        screen.action_cancel()
        await pilot.pause()

        reopened = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
        app.push_screen(reopened)
        await pilot.pause()
        assert (
            "downloading"
            in reopened.query_one("#local-model-list", ListView)
            .children[0]
            .query_one(Label)
            .render()
            .plain
        )

        release.set()
        await worker
        for _ in range(20):
            await asyncio.sleep(0.05)
            await pilot.pause()
            current_label = (
                reopened.query_one("#local-model-list", ListView)
                .children[0]
                .query_one(Label)
                .render()
                .plain
            )
            if "available to load" in current_label:
                break

        reopened._render_observed_download_progress(
            LocalProgress("Downloading owner/repo:Q4_K_M…", fraction=0.75)
        )
        label = (
            reopened.query_one("#local-model-list", ListView)
            .children[0]
            .query_one(Label)
            .render()
            .plain
        )
        assert "available to load" in label
        assert "downloading" not in label
        assert reopened.query_one("#local-backend-progress", Static).render().plain == ""
        assert (
            reopened.query_one("#local-backend-progress-bar", ProgressBar).styles.display == "none"
        )

    await registry.aclose()


async def test_unmount_cancels_backend_work_without_late_updates() -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def refresh(context):
        del context
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    registry = _registry(refresh=refresh)
    screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
    screen._worker = asyncio.create_task(screen._run_operation("refresh", None, None))

    await entered.wait()
    screen.on_unmount()
    await screen._worker

    assert cancelled.is_set()
    assert screen._closing is True
    await registry.aclose()


async def test_reset_and_use_are_rechecked_after_the_host_becomes_idle() -> None:
    registry = _registry(reset=lambda context: LocalBackendStatus(state="ready"))
    idle = False
    used: list[tuple[str, str]] = []
    app = _Host()

    async def use(provider_id: str, model_id: str) -> None:
        used.append((provider_id, model_id))

    async with app.run_test() as pilot:
        screen = LocalBackendScreen(
            registry,
            "backend",
            theme=TAU_DARK_THEME,
            on_use=use,
            is_idle=lambda: idle,
        )
        app.push_screen(screen)
        await pilot.pause()

        screen._confirm_reset()
        assert not isinstance(app.screen, ChoiceDialog)

        screen.status = LocalBackendStatus(
            state="ready",
            models=(LocalModel("model"),),
            selected_model="model",
            actions=("use",),
        )
        screen._use_selected()
        await pilot.pause()
        assert used == []

        idle = True
        screen._confirm_reset()
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)
        assert app.screen.highlighted.value == "cancel"  # Reset is destructive
        await pilot.press("enter")
        await pilot.pause()

        screen._use_selected()
        await pilot.pause()
        assert used == [("provider", "model")]

    await registry.aclose()


def _model_registry(*models: LocalModel, actions=("refresh", "load_model", "reset")):
    calls: list[str] = []

    async def refresh(context):
        del context
        calls.append("refresh")
        return LocalBackendStatus(state="ready", models=models, actions=actions)

    async def load_model(model_id, context):
        del context
        calls.append(f"load {model_id}")
        return LocalOperationResult(message=f"Loaded {model_id}.", committed=True)

    registry = _registry(
        refresh=refresh,
        load_model=load_model,
        reset=lambda context: LocalBackendStatus(state="ready"),
    )
    return registry, calls


async def _open_panel(app, pilot, registry, **kwargs) -> LocalBackendScreen:
    screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME, **kwargs)
    app.push_screen(screen)
    for _ in range(3):
        await pilot.pause()
    return screen


async def test_the_help_names_what_enter_does_on_the_highlighted_row() -> None:
    registry, _ = _model_registry(
        LocalModel("ready", state="loaded"),
        LocalModel("cold", state="unloaded"),
        LocalModel("busy", state="loading"),
    )
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(app, pilot, registry)
        row = screen.query_one(ButtonRow)
        footer = screen.query_one("#local-backend-footer", Static)
        models = screen.query_one("#local-model-list", ListView)
        expected = ["Enter opens the model · ", "Enter loads the model · ", ""]
        for index, enter in enumerate(expected):
            models.index = index
            await pilot.pause()
            assert [b.label for b in row.buttons] == ["Close"]
            assert footer.render().plain == f"{enter}Tab moves to the next section"

        await pilot.press("tab")
        actions = screen.query_one("#local-action-menu", ListView)
        helps = []
        for index in range(len(actions.children)):
            actions.index = index
            await pilot.pause()
            helps.append(footer.render().plain)
        assert helps == [
            "Enter refreshes · Tab moves to the next section",
            "Enter resets the server · Tab moves to the next section",
        ]

    await registry.aclose()


async def test_enter_on_a_busy_model_does_nothing() -> None:
    registry, calls = _model_registry(LocalModel("busy", state="loading"))
    notices: list[str] = []
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(
            app, pilot, registry, notify_callback=lambda message, level: notices.append(message)
        )
        notices.clear()
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is screen
        assert calls == ["refresh"]
        assert notices == []

    await registry.aclose()


async def test_enter_twice_loads_a_model_once_and_says_why() -> None:
    registry, calls = _model_registry(LocalModel("cold", state="unloaded"))
    notices: list[str] = []
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(
            app, pilot, registry, notify_callback=lambda message, level: notices.append(message)
        )
        app.post_message(Key("enter", None))
        app.post_message(Key("enter", None))
        await pilot.pause()
        await screen._worker
        await pilot.pause()
        assert calls == ["refresh", "load cold"]
        assert "An operation is already in progress." in notices
        assert "Loaded cold." in notices

    await registry.aclose()


async def test_open_pressed_twice_opens_one_choice() -> None:
    registry, _ = _model_registry(LocalModel("ready", state="loaded"))
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(app, pilot, registry)
        screen.action_activate()
        screen.action_activate()
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)
        assert sum(isinstance(item, ChoiceDialog) for item in app.screen_stack) == 1

    await registry.aclose()


async def test_clicking_close_closes() -> None:
    registry, calls = _model_registry(LocalModel("cold", state="unloaded"))
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(app, pilot, registry)
        row = screen.query_one(ButtonRow)

        await pilot.click(row.query(RowButton).first())
        await pilot.pause()
        assert app.screen is not screen

    await registry.aclose()


async def test_actions_wait_while_a_dialog_covers_the_panel() -> None:
    registry, calls = _model_registry(LocalModel("cold", state="unloaded"))
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(app, pilot, registry)
        await pilot.press("tab", "down")
        await pilot.press("enter")  # Reset…
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)

        screen.action_activate()
        screen.action_toggle_section()
        screen.action_cursor_up()
        screen.action_cancel()
        screen.on_list_view_selected(
            ListView.Selected(screen.query_one("#local-model-list", ListView), None, 0)
        )
        await pilot.pause()
        assert calls == ["refresh"]
        assert isinstance(app.screen, ChoiceDialog)
        assert sum(isinstance(item, ChoiceDialog) for item in app.screen_stack) == 1
        assert screen in app.screen_stack
        assert screen.query_one("#local-action-menu", ListView).has_focus

    await registry.aclose()


async def test_an_outcome_under_a_dialog_is_still_shown() -> None:
    release = asyncio.Event()

    async def refresh(context):
        del context
        await release.wait()
        return LocalOperationResult(
            backend_status=LocalBackendStatus(state="ready", actions=("refresh", "reset")),
            message="Server found.",
        )

    registry = _registry(refresh=refresh, reset=lambda context: LocalBackendStatus(state="ready"))
    notices: list[str] = []
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = LocalBackendScreen(
            registry,
            "backend",
            theme=TAU_DARK_THEME,
            notify_callback=lambda message, level: notices.append(message),
        )
        app.push_screen(screen)
        await pilot.pause()
        screen._confirm_reset()
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)
        release.set()
        await screen._worker
        await pilot.pause()
        assert "State: ready" in screen.query_one("#local-backend-status", Static).render().plain
        assert "Server found." in notices

    await registry.aclose()


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            LocalOperationResult(message="Download complete.", committed=True),
            ("Download complete.", "info"),
        ),
        (
            LocalOperationResult(),
            ("Download finished.", "info"),
        ),
        (
            LocalOperationResult(
                confirmation=LocalConfirmationRequest(
                    "Download 40 GiB?", (LocalConfirmationChoice("download", "Download"),)
                )
            ),
            (
                "The download was not started: it needs a confirmation. "
                "Run it again from the local backend screen.",
                "warning",
            ),
        ),
        (
            LocalOperationResult(
                diagnostics=(
                    LocalDiagnostic("disk full", severity="error", stage="write"),
                    LocalDiagnostic("retrying", severity="info"),
                )
            ),
            ("Download failed. write: disk full", "error"),
        ),
    ],
)
async def test_a_download_ending_after_close_says_how(result, expected) -> None:
    release = asyncio.Event()

    async def refresh(context):
        del context
        return LocalBackendStatus(state="ready", actions=("refresh", "download_model"))

    async def download_model(model_id, context):
        del model_id, context
        await release.wait()
        return result

    registry = _registry(refresh=refresh, download_model=download_model)
    notices: list[tuple[str, str]] = []
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(
            app,
            pilot,
            registry,
            notify_callback=lambda message, level: notices.append((message, level)),
        )
        screen._start_operation("download_model", model_id="owner/repo", confirmation="download")
        await pilot.pause()
        worker = screen._worker
        screen.action_cancel()
        await pilot.pause()
        notices.clear()
        release.set()
        await worker
        assert notices == [expected]

    await registry.aclose()


async def test_a_typed_ahead_enter_on_a_loaded_model_uses_it() -> None:
    registry, calls = _model_registry(LocalModel("ready", state="loaded"))
    used: list[tuple[str, str]] = []
    app = _Host()

    async def use(provider_id: str, model_id: str) -> None:
        used.append((provider_id, model_id))

    async with app.run_test(size=(100, 50)) as pilot:
        await _open_panel(app, pilot, registry, on_use=use)
        app.post_message(Key("enter", None))
        app.post_message(Key("enter", None))
        for _ in range(3):
            await pilot.pause()
        # The second Enter reaches the Use/Unload choice, whose default is
        # Use: what the person was after, and nothing is unloaded.
        assert used == [("provider", "ready")]
        assert calls == ["refresh"]

    await registry.aclose()


def _server_registry() -> LocalBackendRegistry:
    """A registry whose backend can add servers, which can then be removed."""
    registry = _registry()
    spec = LocalConfigureSpec(fields=(LocalConfigField("name", "Name", "text", required=True),))

    async def ready(context):
        del context
        return LocalBackendStatus(state="ready", actions=("refresh",))

    async def remove(context):
        del context
        return LocalOperationResult(message="Removed it.", committed=True)

    def server(backend_id: str, provider_id: str, **kwargs) -> LocalBackend:
        return LocalBackend(
            id=backend_id,
            provider_id=provider_id,
            display_name=f"Server {backend_id}",
            configure_spec=LocalConfigureSpec(),
            configure=lambda values, context: LocalConfigureResult(committed=True),
            status=ready,
            refresh=ready,
            add_server_spec=spec,
            add_server=add,
            **kwargs,
        )

    async def add(values, context):
        del context
        name = values["name"]
        registry._providers.register(
            "source",
            DynamicProvider(
                id=name,
                display_name=name,
                models=(),
                transport=OpenAICompatibleTransport(base_url="http://b.test/v1", auth=NoAuth()),
            ),
        )
        registry.register("source", server(name, name, remove_server=remove))
        return LocalConfigureResult(committed=True, message="Added it.", added_backend_id=name)

    registry.register("source", server("backend", "provider"))
    return registry


def _action_labels(screen: LocalBackendScreen) -> list[str]:
    menu = screen.query_one("#local-action-menu", ListView)
    return [item.query_one(Label).render().plain for item in menu.children]


async def _choose_action(screen: LocalBackendScreen, pilot, label: str) -> None:
    menu = screen.query_one("#local-action-menu", ListView)
    menu.focus()
    menu.index = _action_labels(screen).index(label)
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()


async def test_a_server_is_added_shown_and_removed() -> None:
    registry = _server_registry()
    app = _Host()

    async with app.run_test(size=(100, 50)) as pilot:
        screen = await _open_panel(app, pilot, registry)
        title = screen.query_one("#local-backend-title", Static)
        assert title.render().plain == "Local backend: Server backend"
        assert "Remove this server…" not in _action_labels(screen)

        await _choose_action(screen, pilot, "Add another server…")
        form = app.screen
        assert isinstance(form, LocalConfigureScreen)
        assert form.query_one("#local-configure-title", Static).render().plain == (
            "Add another server"
        )
        await pilot.press(*"gpu", "enter")
        for _ in range(4):
            await pilot.pause()

        # The same screen now shows the new server.
        assert app.screen is screen
        assert screen.backend_id == "gpu"
        assert title.render().plain == "Local backend: Server gpu"

        await _choose_action(screen, pilot, "Remove this server…")
        assert isinstance(app.screen, ChoiceDialog)
        await pilot.press("escape")
        await pilot.pause()
        assert registry.effective("gpu") is not None

        await _choose_action(screen, pilot, "Remove this server…")
        app.screen.dismiss("confirm")
        for _ in range(4):
            await pilot.pause()

        assert registry.effective("gpu") is None
        assert registry.effective("backend") is not None
        assert screen not in app.screen_stack
    await registry.aclose()
