"""Every dialog's button row stays inside its box on a small terminal.

A long list, output or form must give way to the row, not push it past the
box's edge, so the buttons are always there to click.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import Label, ListItem, ListView

from tau_agent.tools import AgentTool
from tau_coding.extensions import (
    DynamicProviderRegistry,
    LocalArtifactOption,
    LocalBackendRegistry,
    LocalConfigField,
    LocalConfigureSpec,
    LocalConfirmationChoice,
    LocalConfirmationRequest,
    LocalSearchResult,
)
from tau_coding.local_session_client import local_session_client
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.provider_admin import ProviderInfo, ProviderProbe, ServedModel
from tau_coding.provider_catalog import builtin_provider_entry
from tau_coding.session_client import ModelInfo
from tau_coding.session_manager import CodingSessionRecord
from tau_coding.session_types import ExtensionChoice, ModelChoice, SessionTreeChoice
from tau_coding.skills import Skill
from tau_coding.tui.app import (
    BranchSummaryInstructionsScreen,
    CommandOutputScreen,
    CustomProviderLoginScreen,
    ExtensionEditorScreen,
    ExtensionInputScreen,
    ExtensionSelectScreen,
    ExtensionsScreen,
    LoginProviderPickerScreen,
    LoginScreen,
    ModelsScreen,
    OAuthLoginScreen,
    PromptTemplateEditorScreen,
    PromptTemplatePickerScreen,
    SessionPickerScreen,
    SkillPickerScreen,
    TauTuiApp,
    ThemePickerScreen,
    ToolsReferenceScreen,
    TreePickerScreen,
    _login_choices,
    _textual_theme_for_tau_theme,
)
from tau_coding.tui.config import TAU_DARK_THEME
from tau_coding.tui.dialogs import (
    ButtonRow,
    ChoiceDialog,
    DialogButton,
    FitsTerminal,
    RowButton,
    RowKeys,
    confirm_buttons,
)
from tau_coding.tui.local_backends import (
    LocalBackendPickerScreen,
    LocalBackendScreen,
    LocalChoiceConfirmScreen,
    LocalConfigureScreen,
    LocalModelActionScreen,
    LocalSearchResultsScreen,
)
from tau_coding.tui.providers_screen import ProviderEditScreen, ProviderProbeScreen, ProvidersScreen
from tau_coding.tui.settings_screen import SettingsScreen

pytestmark = pytest.mark.anyio

_MANY = 100
_LONG_TEXT = "\n".join(f"line {n}" for n in range(60))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _themed_app(screen: Screen[Any]) -> App[None]:
    class TestApp(App[None]):
        CSS = TauTuiApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.register_theme(_textual_theme_for_tau_theme(TAU_DARK_THEME.name))
            self.theme = TAU_DARK_THEME.name

        def on_mount(self) -> None:
            self.push_screen(screen)

    return TestApp()


def _nothing() -> None:
    pass


async def _never(_callbacks: object) -> Any:
    await asyncio.Event().wait()


def _tools() -> list[AgentTool]:
    async def execute(*_args: object, **_kwargs: object) -> Any:
        return None

    return [
        AgentTool(f"tool{n}", f"Tool {n}", f"Tool number {n}.", {}, execute) for n in range(_MANY)
    ]


def _backend_picker() -> LocalBackendPickerScreen:
    registry = LocalBackendRegistry(
        DynamicProviderRegistry(generation_id="generation"), generation_id="generation"
    )
    screen = LocalBackendPickerScreen(registry, theme=TAU_DARK_THEME)
    view = SimpleNamespace(
        backend=SimpleNamespace(id="backend", display_name="Backend"),
        recommended=False,
        use_available=True,
    )
    screen.views = (view,) * _MANY  # type: ignore[assignment]
    screen.selected = "backend"
    return screen


def _session_picker() -> SessionPickerScreen:
    records = [
        CodingSessionRecord(
            id=f"session-{n}",
            path=Path(f"/tmp/session-{n}.jsonl"),
            cwd=Path(f"/workspace/project-{n % 40}"),
            model="fake-model",
            title=f"Session {n}",
            created_at=1.0,
            updated_at=float(n),
        )
        for n in range(_MANY)
    ]
    return SessionPickerScreen(
        records, local_cwd=Path("/workspace/project-0"), theme=TAU_DARK_THEME
    )


def _settings() -> SettingsScreen:
    from test_tui_app import FakeSession

    client: Any = local_session_client(FakeSession())
    return SettingsScreen(
        state=client.open_state(),
        client=client,
        theme_name=lambda: TAU_DARK_THEME.name,
        open_screen=lambda key: None,
        note=_LONG_TEXT,
    )


def _models() -> ModelsScreen:
    choices = [ModelChoice("provider", f"model-{n}") for n in range(_MANY)]
    infos = [
        ModelInfo(
            provider_name=choice.provider_name,
            model=choice.model,
            name=f"Model {n}",
            api="openai-completions",
            base_url="",
            reasoning=True,
            input=("text", "image"),
            context_window=1_000_000,
            max_tokens=128_000,
            cost={"input": 5.0, "output": 25.0},
            thinking_levels=("low", "medium", "high"),
            can_star=True,
            can_set_thinking_default=True,
        )
        for n, choice in enumerate(choices)
    ]
    return ModelsScreen(
        choices,
        starred=choices[:12],
        current=choices[0],
        theme=TAU_DARK_THEME,
        save_star=_save_nothing,
        save_thinking_default=_save_nothing,
        infos=infos,
    )


async def _save_nothing(*args: object) -> None:
    del args


def _provider(name: str) -> Any:
    entry = builtin_provider_entry(name)
    assert entry is not None
    return entry


def _provider_info(n: int) -> ProviderInfo:
    return ProviderInfo(
        name=f"p{n}",
        display_name=f"Provider {n}",
        kind="openai-compatible",
        base_url=f"http://p{n}/v1",
        api_key_env="P_KEY",
        models=tuple(f"m{m}" for m in range(20)),
        default_model="m0",
        custom=True,
        has_key=False,
        takes_key=True,
        probeable=True,
    )


class _Providers:
    async def list_providers(self) -> tuple[ProviderInfo, ...]:
        return tuple(_provider_info(n) for n in range(_MANY))

    async def save_provider_edit(self, edit: object) -> None: ...

    async def probe_provider_models(self, provider_name: str) -> ProviderProbe:
        raise NotImplementedError

    async def add_provider_models(self, provider_name: str, served: object) -> None: ...


def _probe() -> ProviderProbe:
    models = tuple(f"m{n}" for n in range(_MANY))
    return ProviderProbe("p0", tuple(ServedModel(m) for m in models), models, ())


_DIALOGS: dict[str, Callable[[], Screen[Any]]] = {
    "extension-select": lambda: ExtensionSelectScreen(
        "Pick", [f"Option {n}" for n in range(_MANY)], theme=TAU_DARK_THEME
    ),
    "extension-input": lambda: ExtensionInputScreen("Name", theme=TAU_DARK_THEME),
    "extension-editor": lambda: ExtensionEditorScreen("Edit", _LONG_TEXT, theme=TAU_DARK_THEME),
    "tools-reference": lambda: ToolsReferenceScreen(
        _tools(), extension_sources={}, theme=TAU_DARK_THEME
    ),
    "prompt-template-picker": lambda: PromptTemplatePickerScreen(
        [PromptTemplate(f"t{n}", Path(f"t{n}.md"), "x", "Template") for n in range(_MANY)]
    ),
    "prompt-template-editor": lambda: PromptTemplateEditorScreen(
        PromptTemplate("t", Path("t.md"), _LONG_TEXT), _LONG_TEXT
    ),
    "session-picker": _session_picker,
    "tree-picker": lambda: TreePickerScreen(
        [SessionTreeChoice(f"e{n}", f"user: Entry {n}") for n in range(_MANY)],
        theme=TAU_DARK_THEME,
    ),
    "skill-picker": lambda: SkillPickerScreen(
        [Skill(f"s{n}", Path(f"s{n}.md"), "x", "Skill") for n in range(_MANY)],
        theme=TAU_DARK_THEME,
    ),
    "branch-summary-instructions": lambda: BranchSummaryInstructionsScreen(theme=TAU_DARK_THEME),
    "command-output": lambda: CommandOutputScreen("Output", _LONG_TEXT, theme=TAU_DARK_THEME),
    "command-output-copy": lambda: CommandOutputScreen(
        "Output", _LONG_TEXT, theme=TAU_DARK_THEME, auto_copy_selection=True
    ),
    "login-provider": lambda: LoginProviderPickerScreen(
        _login_choices([_provider("openai")] * _MANY), theme=TAU_DARK_THEME
    ),
    "theme-picker": lambda: ThemePickerScreen(
        current_theme="tau-dark", theme=TAU_DARK_THEME, theme_names=("tau-dark",) * _MANY
    ),
    "custom-provider-login": lambda: CustomProviderLoginScreen(theme=TAU_DARK_THEME),
    "login": lambda: LoginScreen(_provider("openai"), theme=TAU_DARK_THEME),
    "oauth-login": lambda: OAuthLoginScreen(
        _provider("github-copilot"), theme=TAU_DARK_THEME, login=_never
    ),
    "local-backend-picker": _backend_picker,
    "local-configure": lambda: LocalConfigureScreen(
        LocalConfigureSpec(
            tuple(LocalConfigField(f"field{n}", f"Field {n}", "text") for n in range(3))
        ),
        theme=TAU_DARK_THEME,
    ),
    "local-choice-confirm": lambda: LocalChoiceConfirmScreen(
        LocalConfirmationRequest(
            "Choose one.",
            tuple(LocalConfirmationChoice(f"c{n}", f"Choice {n}") for n in range(_MANY)),
        ),
        theme=TAU_DARK_THEME,
    ),
    "local-search-results": lambda: LocalSearchResultsScreen(
        tuple(
            LocalSearchResult(
                f"r{n}",
                f"Result {n}",
                options=(LocalArtifactOption("q4", "Q4"), LocalArtifactOption("q8", "Q8")),
            )
            for n in range(_MANY)
        ),
        theme=TAU_DARK_THEME,
    ),
    "local-model-action": lambda: LocalModelActionScreen("Download model", theme=TAU_DARK_THEME),
    "choice-dialog": lambda: ChoiceDialog("Sure?", _LONG_TEXT, confirm_buttons("Do it")),
    "settings": _settings,
    "providers": lambda: ProvidersScreen(_Providers(), theme=TAU_DARK_THEME, add_provider=_nothing),
    "provider-edit": lambda: ProviderEditScreen(_provider_info(0), theme=TAU_DARK_THEME),
    "provider-probe": lambda: ProviderProbeScreen(_probe(), theme=TAU_DARK_THEME),
    "models": _models,
    "extensions": lambda: ExtensionsScreen(
        [
            ExtensionChoice(f"ext{n}", "package", f"ext{n}.extension", n % 2 == 0)
            for n in range(_MANY)
        ],
        theme=TAU_DARK_THEME,
        on_apply=_never,
    ),
}


@pytest.mark.parametrize("size", [(80, 24), (80, 20), (120, 20), (120, 50)])
@pytest.mark.parametrize("name", sorted(_DIALOGS))
async def test_everything_in_the_dialog_box_fits_on_screen(
    name: str, size: tuple[int, int]
) -> None:
    screen = _DIALOGS[name]()
    app = _themed_app(screen)
    app.copy_to_clipboard = lambda text: None  # type: ignore[method-assign]
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await pilot.pause()
        row = screen.query_one(ButtonRow)
        box = next(node for node in row.ancestors if isinstance(node, Vertical))
        assert screen.region.contains_region(box.region), (box.region, screen.region)
        inside = box.content_region
        for child in box.children:
            if child.display:
                assert inside.contains_region(child.region), (child, child.region, inside)


@pytest.mark.parametrize("size", [(80, 24), (120, 50)])
async def test_a_settings_note_takes_five_rows_at_most(size: tuple[int, int]) -> None:
    screen = _settings()
    app = _themed_app(screen)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        assert screen.query_one("#settings-note").region.height <= 5


def _busy_local_registry() -> Any:
    from tau_coding.extensions import (
        DynamicProvider,
        DynamicProviderRegistry,
        LocalBackend,
        LocalBackendRegistry,
        LocalBackendStatus,
        LocalConfigureResult,
        LocalConfigureSpec,
        LocalDiagnostic,
        LocalModel,
        NoAuth,
        OpenAICompatibleTransport,
        ProviderModel,
    )

    providers = DynamicProviderRegistry(generation_id="generation")
    providers.register(
        "source",
        DynamicProvider(
            id="provider",
            display_name="Provider",
            models=(ProviderModel("model"),),
            default_model="model",
            transport=OpenAICompatibleTransport(base_url="http://example.test/v1", auth=NoAuth()),
        ),
    )
    registry = LocalBackendRegistry(providers, generation_id="generation")

    async def status(context: Any) -> LocalBackendStatus:
        del context
        return LocalBackendStatus(
            state="ready",
            endpoint_display="http://127.0.0.1:8080/v1",
            models=tuple(LocalModel(f"owner/model-{n}", state="unloaded") for n in range(_MANY)),
            selected_model="owner/model-0",
            actions=(
                "search_models",
                "download_model",
                "configure",
                "refresh",
                "doctor",
                "reset",
                "load_model",
            ),
            diagnostics=tuple(LocalDiagnostic(f"check {n}") for n in range(20)),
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
            refresh=status,
            reset=lambda context: status(context),
        ),
    )
    return registry


@pytest.mark.parametrize("state", ["quiet", "message", "download"])
@pytest.mark.parametrize("size", [(80, 24), (80, 20), (120, 50)])
async def test_the_local_backend_panel_fits_once_its_lists_fill(
    size: tuple[int, int], state: str
) -> None:
    registry = _busy_local_registry()
    screen = LocalBackendScreen(registry, "backend", theme=TAU_DARK_THEME)
    app = _themed_app(screen)
    async with app.run_test(size=size) as pilot:
        for _ in range(5):
            await pilot.pause()
        assert screen.query_one("#local-model-list", ListView).children
        if state == "message":
            screen._show_message("The server answered with a long message. " * 4, "info")
        elif state == "download":
            screen._set_progress(
                "Downloading owner/repo… 3.0 GiB left", fraction=0.5, show_bar=True
            )
        for _ in range(3):
            await pilot.pause()
        box = screen.query_one("#local-backend-screen")
        assert screen.region.contains_region(box.region), (box.region, screen.region)
        assert screen.query_one(ButtonRow).region.height == 1
        for child in box.children:
            if child.display:
                assert box.content_region.contains_region(child.region), (
                    child,
                    child.region,
                    box.content_region,
                )
    await registry.aclose()


class _TwoLists(FitsTerminal, ModalScreen[None]):
    FIT_HEIGHTS: ClassVar[Mapping[str, int]] = {"#short": 16, "#long": 16}
    DEFAULT_CSS = """
    _TwoLists Vertical { height: auto; max-height: 20; }
    _TwoLists ListView { height: auto; border: solid red; }
    """

    def compose(self) -> ComposeResult:
        with Vertical():
            yield ListView(*[ListItem(Label(f"s{n}")) for n in range(2)], id="short")
            yield ListView(*[ListItem(Label(f"l{n}")) for n in range(_MANY)], id="long")
            yield ButtonRow((DialogButton("Close", "cancel", "cancel"),))


async def test_fits_terminal_gives_a_short_part_all_it_needs() -> None:
    screen = _TwoLists()
    app = _themed_app(screen)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        await pilot.pause()
        # 20 rows: 2 for the buttons, 4 for the short list with its border,
        # and the other 14 for the long one, not an even 9 each.
        assert screen.query_one("#short").region.height == 4
        assert screen.query_one("#long").region.height == 14


def _keyed_app(screen: Screen[Any]) -> App[None]:
    class KeyedApp(RowKeys, App[None]):
        CSS = TauTuiApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.register_theme(_textual_theme_for_tau_theme(TAU_DARK_THEME.name))
            self.theme = TAU_DARK_THEME.name

        def on_mount(self) -> None:
            self.push_screen(screen)

    return KeyedApp()


@pytest.mark.parametrize("name", sorted(_DIALOGS))
async def test_the_keyboard_reaches_every_part_and_every_button(name: str) -> None:
    """Tab visits each part of a dialog and its buttons; ←/→ mark each button."""
    screen = _DIALOGS[name]()
    app = _keyed_app(screen)
    app.copy_to_clipboard = lambda text: None  # type: ignore[method-assign]
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        row = screen.query_one(ButtonRow)
        chain = list(screen.focus_chain)
        assert row in chain
        reached = {app.focused}
        for _ in range(len(chain) + 1):
            if isinstance(screen, ChoiceDialog):
                break  # an alert's only stop is its row, where Tab moves the mark
            await pilot.press("tab")
            reached.add(app.focused)
        assert set(chain) <= reached, (chain, reached)

        row.focus()
        await pilot.pause()
        pressable = {i for i, b in enumerate(row.buttons) if not row.is_dimmed(b.value)}
        marked = set()
        for _ in row.buttons:
            marked.add(row.index)
            await pilot.press("right")
        assert marked >= pressable
        assert all(
            button.has_class("-focus") == (button.index == row.index)
            for button in row.query(RowButton)
        )
