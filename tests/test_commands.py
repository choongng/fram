from collections.abc import Mapping
from pathlib import Path

import pytest

from coding_tool_helpers import local_coding_tools
from tau_coding.commands import (
    CommandRegistry,
    SlashCommand,
    create_default_command_registry,
    format_extension_choices,
)
from tau_coding.paths import TauPaths
from tau_coding.reload import CodingReloadSummary, ReloadCategorySummary
from tau_coding.session import ModelChoice
from tau_coding.session_manager import SessionManager
from tau_coding.session_types import ExtensionChoice
from tau_coding.skills import Skill
from tau_coding.system_prompt import ProjectContextFile


class FakeSession:
    def __init__(self, tmp_path: Path, manager: SessionManager | None = None) -> None:
        self.cwd = tmp_path
        self.provider_name = "openai"
        self.inference_provider: str | None = None
        self.inference_provider_mode = "automatic"
        self.model = "fake-model"
        self.available_models = ("fake-model", "other-model")
        self.available_model_choices = (
            ModelChoice(provider_name="openai", model="fake-model"),
            ModelChoice(provider_name="openai", model="other-model"),
            ModelChoice(provider_name="local", model="local-model"),
        )
        self.available_providers = ("openai", "local")
        self.tools = tuple(local_coding_tools(tmp_path))
        self.skills = (
            Skill(
                name="review",
                path=tmp_path / "review.md",
                content="Review code",
                description="Review code",
            ),
        )
        self.prompt_templates = ()
        self.context_files = (
            ProjectContextFile(path=str(tmp_path / "AGENTS.md"), content="Follow instructions."),
        )
        self.context_token_estimate = 123
        self.auto_compact_token_threshold = 200
        self.context_window_tokens = 584
        self.thinking_level = "medium"
        self.available_thinking_levels = ("off", "minimal", "low", "medium", "high", "xhigh")
        self.thinking_unavailable_reason: str | None = None
        self.thinking_config_warning: str | None = None
        self.tui_theme = "tau-dark"
        self.resource_diagnostics = ()
        self.system_prompt = "You are Tau.\nFollow project instructions."
        self.session_id = "session-1"
        self.session_title: str | None = None
        self.session_manager: SessionManager | None = manager
        self.ensure_session_indexed_called = False
        self.reload_called = False
        self.provider_reload_called = False

    def ensure_session_indexed(self) -> None:
        self.ensure_session_indexed_called = True
        if self.session_manager is not None:
            self.session_manager.create_session(
                cwd=self.cwd,
                model=self.model,
                provider_name=self.provider_name,
                session_id=self.session_id,
            )

    def set_model(self, model: str) -> None:
        self.model = model

    def set_inference_provider(self, route: str | None) -> str:
        self.inference_provider = route
        self.inference_provider_mode = "fixed" if route is not None else "automatic"
        return route or "automatic"

    def set_provider(self, provider_name: str) -> None:
        self.provider_name = provider_name
        self.model = "local-model"
        self.available_models = ("local-model",)

    def reload(self) -> CodingReloadSummary:
        self.reload_called = True
        return CodingReloadSummary(
            skills=ReloadCategorySummary(before=0, after=len(self.skills), changed=True),
            prompt_templates=ReloadCategorySummary(
                before=0,
                after=len(self.prompt_templates),
                changed=False,
            ),
            context_files=ReloadCategorySummary(
                before=0,
                after=len(self.context_files),
                changed=True,
            ),
            extensions=ReloadCategorySummary(before=0, after=0, changed=False),
            diagnostics=ReloadCategorySummary(
                before=0,
                after=len(self.resource_diagnostics),
                changed=False,
            ),
            system_prompt_rebuilt=True,
        )

    def reload_provider_settings(self) -> None:
        self.provider_reload_called = True

    extension_choices: tuple[ExtensionChoice, ...] = ()
    extension_switches: list[dict[str, bool]] | None = None
    extensions_running = False

    def set_extensions_enabled(self, changes: Mapping[str, bool]) -> tuple[str, ...]:
        if self.extensions_running:
            raise RuntimeError("running")
        offered = {choice.name: choice.enabled for choice in self.extension_choices}
        if set(changes) - set(offered):
            raise ValueError("No extension to switch named missing.")
        if self.extension_switches is None:
            self.extension_switches = []
        self.extension_switches.append(dict(changes))
        return tuple(sorted(name for name, on in changes.items() if offered[name] != on))


def test_registry_ignores_ordinary_prompts_and_skill_expansion(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    assert registry.execute(session, "hello").handled is False
    assert registry.execute(session, "/skill:review fix this").handled is False


def test_registry_ignores_unregistered_slash_prompts(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    for prompt in ("/missing", "/README.md", "/tmp", "/Users/me/screenshot.png"):
        result = registry.execute(session, prompt)
        assert result.handled is False
        assert result.message is None


def test_registered_commands_are_pi_aligned(tmp_path: Path) -> None:
    commands = create_default_command_registry().list_commands()

    assert [command.name for command in commands] == [
        "autocompact",
        "compact",
        "export",
        "extensions",
        "hotkeys",
        "keepalive",
        "local",
        "login",
        "logout",
        "model",
        "model-probe",
        "name",
        "new",
        "prompts",
        "providers",
        "queue",
        "quit",
        "reasoning-guard",
        "reload",
        "resume",
        "session",
        "settings",
        "sidebar",
        "skill",
        "skills",
        "system",
        "theme",
        "tools",
        "tree",
    ]


def test_local_command_requests_host_action(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    assert registry.execute(session, "/local").local_requested is True
    assert registry.execute(session, "/providers").providers_requested is True
    assert (
        registry.execute(session, "/local extra").message
        == "Unexpected argument 'extra'.\nUsage: /local"
    )


def test_sidebar_command_requests_host_action(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    result = registry.execute(session, "/sidebar")

    assert result.handled is True
    assert result.sidebar_toggle_requested is True
    assert (
        registry.execute(session, "/sidebar extra").message
        == "Unexpected argument 'extra'.\nUsage: /sidebar"
    )


def test_prompts_command_requests_picker(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    assert registry.execute(session, "/prompts").prompts_picker_requested is True
    assert (
        registry.execute(session, "/prompts extra").message
        == "Unexpected argument 'extra'.\nUsage: /prompts"
    )


def test_system_command_returns_active_prompt(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    result = registry.execute(session, "/system")

    assert result.handled is True
    assert result.message == (
        "#### 01 · Effective system prompt\n\n"
        "**Source:** `active Tau session`\n\n"
        "You are Tau.\nFollow project instructions."
    )
    assert (
        registry.execute(session, "/system extra").message
        == "Unexpected argument 'extra'.\nUsage: /system"
    )


def test_quit_and_new_return_control_flags(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    assert registry.execute(session, "/quit").exit_requested is True
    assert registry.execute(session, "/exit").exit_requested is True
    assert registry.execute(session, "/q").handled is False
    assert registry.execute(session, "/new").new_session_requested is True
    assert registry.execute(session, "/clear").handled is False


def test_compact_command_accepts_optional_instructions(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    default = registry.execute(session, "/compact")
    requested = registry.execute(session, "/compact Summary of prior work.")

    assert default.compact_summary == ""
    assert requested.compact_summary == "Summary of prior work."


def test_queue_command_asks_to_send_its_prompt_as_a_follow_up(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    queued = registry.execute(session, "/queue  then run the tests ")
    lines = registry.execute(session, "/queue\nfirst this\n\nthen that")
    bare = registry.execute(session, "/queue")

    assert queued.follow_up_prompt == "then run the tests"
    # A new line ends the command's name, as a space does.
    assert lines.follow_up_prompt == "first this\n\nthen that"
    assert bare.follow_up_prompt is None
    assert bare.message is not None and "/queue <prompt>" in bare.message


def test_skills_command_requests_picker(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    result = registry.execute(session, "/skills")

    assert result.handled is True
    assert result.skills_picker_requested is True
    assert (
        registry.execute(session, "/skills extra").message
        == "Unexpected argument 'extra'.\nUsage: /skills"
    )


def test_tree_command_requests_picker(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    result = registry.execute(session, "/tree")
    with_args = registry.execute(session, "/tree root")

    assert result.handled is True
    assert result.tree_picker_requested is True
    assert with_args.message == "Unexpected argument 'root'.\nUsage: /tree"


def test_export_command_requests_default_export(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/export")

    assert result.handled is True
    assert result.export_requested is True
    assert result.export_destination is None
    assert result.export_format is None


def test_export_command_parses_format_and_destination(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(
        FakeSession(tmp_path),
        "/export --format jsonl exports/session.jsonl",
    )

    assert result.export_requested is True
    assert result.export_format == "jsonl"
    assert result.export_destination == Path("exports/session.jsonl")


def test_session_command_includes_session_details(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/session")

    assert result.message is not None
    assert "Model: fake-model" in result.message
    assert f"CWD: {tmp_path}" in result.message
    assert "Tools: 4" in result.message
    assert "Skills: 1" in result.message
    assert "Context files: 1" in result.message
    assert "Estimated context tokens: 123" in result.message
    assert "Context window: 584" in result.message
    assert "Thinking mode: medium" in result.message
    assert "Auto compact threshold: 200" in result.message
    assert "Resource diagnostics: 0" in result.message
    assert "Session: session-1" in result.message
    assert "Session name:" not in result.message
    assert (
        create_default_command_registry().execute(FakeSession(tmp_path), "/status").handled is False
    )


def test_session_command_distinguishes_automatic_and_fixed_huggingface_routes(
    tmp_path: Path,
) -> None:
    session = FakeSession(tmp_path)
    session.provider_name = "huggingface"
    session.inference_provider = "baseten"

    automatic = create_default_command_registry().execute(session, "/session")
    session.inference_provider_mode = "fixed"
    fixed = create_default_command_registry().execute(session, "/session")

    assert automatic.message is not None
    assert "Hugging Face inference provider: automatic (last observed baseten)" in automatic.message
    assert fixed.message is not None
    assert "Hugging Face inference provider: baseten (fixed)" in fixed.message


def test_route_command_is_not_built_in(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/route deepinfra")

    assert result.handled is False


def test_session_command_includes_named_session_title(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)
    session.session_title = "Customer bugfix"

    result = create_default_command_registry().execute(session, "/session")

    assert result.message is not None
    assert "Session: session-1" in result.message
    assert "Session name: Customer bugfix" in result.message


def test_session_command_explains_unavailable_thinking_controls(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)
    session.available_thinking_levels = ()
    session.thinking_unavailable_reason = "Provider local does not declare thinking_levels"

    result = create_default_command_registry().execute(session, "/session")

    assert result.message is not None
    assert "Thinking mode: unavailable" in result.message
    assert "Thinking unavailable: Provider local does not declare thinking_levels" in result.message
    assert "Thinking mode: medium" not in result.message


def test_session_command_reports_a_level_the_provider_never_sends(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)
    session.thinking_config_warning = "local:qwen offers thinking levels, but ..."

    result = create_default_command_registry().execute(session, "/session")

    assert result.message is not None
    assert "Thinking mode: medium" in result.message
    assert "Thinking warning: local:qwen offers thinking levels, but ..." in result.message


def test_hotkeys_command_lists_common_tui_shortcuts(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/hotkeys")

    assert result.message is not None
    assert "Common keyboard shortcuts:" in result.message
    assert "Ctrl+K: open slash-command completions" in result.message
    assert "Ctrl+R: open session picker" in result.message
    assert "Ctrl+P / Shift+Ctrl+P: cycle starred models forward / backward" in result.message
    assert "Shift+Tab: cycle thinking mode" in result.message
    assert "Ctrl+B: show or hide the sidebar" in result.message


def test_model_command_requests_picker_and_switches_models(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)
    registry = create_default_command_registry()

    list_result = registry.execute(session, "/model")
    switch_result = registry.execute(session, "/model other-model")

    assert list_result.model_picker_requested is True
    assert switch_result.message == "Current model: other-model"
    assert session.model == "other-model"
    assert session.provider_reload_called is False


def test_pi_scoped_models_commands_are_gone_for_the_models_dialog(tmp_path: Path) -> None:
    # Stars are edited in the Models dialog (/model); Pi's commands are dropped.
    session = FakeSession(tmp_path)
    registry = create_default_command_registry()

    assert registry.get("scoped-models") is None
    assert registry.execute(session, "/scoped-models").handled is False
    assert registry.execute(session, "/scoped models").handled is False


def test_model_command_rejects_unknown_model(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)

    result = create_default_command_registry().execute(session, "/model missing")

    assert result.message is not None
    assert "Unknown model for provider openai: missing" in result.message
    assert session.model == "fake-model"


def test_model_probe_asks_about_the_current_or_named_model(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    assert registry.execute(session, "/model-probe").model_probe == "fake-model"
    assert registry.execute(session, "/model-probe other-model").model_probe == "other-model"
    missing = registry.execute(session, "/model-probe missing")
    assert missing.model_probe is None
    assert missing.message is not None
    assert "Unknown model for provider openai: missing" in missing.message


def test_model_dialog_opens_even_if_provider_settings_cannot_reload(tmp_path: Path) -> None:
    class FailingRefreshSession(FakeSession):
        def reload_provider_settings(self) -> None:
            raise ValueError("active model is missing from the refreshed catalog")

    session = FailingRefreshSession(tmp_path)
    registry = create_default_command_registry()
    assert registry.execute(session, "/model").model_picker_requested is True
    assert session.provider_reload_called is False


def test_theme_command_requests_picker_and_sets_theme(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)
    registry = create_default_command_registry()

    list_result = registry.execute(session, "/theme")
    switch_result = registry.execute(session, "/theme tau-light")
    unknown_result = registry.execute(session, "/theme solarized")

    assert list_result.theme_picker_requested is True
    assert switch_result.theme == "tau-light"
    assert unknown_result.message is not None
    assert "Unknown theme: solarized" in unknown_result.message


def test_theme_command_accepts_registered_custom_theme(tmp_path: Path) -> None:
    from tau_coding.tui.themes import (
        THEME_COLOR_FIELDS,
        TRANSCRIPT_ROLES,
        parse_tui_theme_json,
        set_custom_tui_themes,
    )

    theme_data = {
        "name": "midnight",
        "colors": dict.fromkeys(THEME_COLOR_FIELDS, "#101010"),
        "roles": {role: {"border": "#101010", "body": "#e0e0e0"} for role in TRANSCRIPT_ROLES},
    }
    set_custom_tui_themes({"midnight": parse_tui_theme_json(theme_data)})
    try:
        result = create_default_command_registry().execute(FakeSession(tmp_path), "/theme midnight")
        unknown = create_default_command_registry().execute(FakeSession(tmp_path), "/theme nope")
    finally:
        set_custom_tui_themes({})

    assert result.theme == "midnight"
    assert unknown.message is not None
    assert "midnight" in unknown.message


def test_non_pi_commands_are_not_registered(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    for command in ("/provider", "/resources", "/context", "/help"):
        result = registry.execute(session, command)
        assert result.handled is False
        assert result.message is None


def test_tools_command_requests_read_only_picker(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/tools")

    assert result.handled is True
    assert result.tools_picker_requested is True
    assert result.message is None


def test_login_command_requests_provider_picker(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/login")

    assert result.handled is True
    assert result.login_picker_requested is True


def test_login_command_requests_provider_login(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/login openai")

    assert result.handled is True
    assert result.login_provider == "openai"


def test_login_command_resolves_anthropic_auth_aliases(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = FakeSession(tmp_path)

    api_result = registry.execute(session, "/login anthropic-api")
    subscription_result = registry.execute(session, "/login anthropic-subscription")

    assert api_result.login_provider == "anthropic"
    assert api_result.login_method == "api-key"
    assert subscription_result.login_provider == "anthropic"
    assert subscription_result.login_method == "subscription"


def test_login_command_lists_auth_aliases_for_unknown_provider(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/login missing")

    assert result.message is not None
    assert "anthropic-api" in result.message
    assert "anthropic-subscription" in result.message


def test_login_command_requests_custom_provider_login(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/login custom")

    assert result.handled is True
    assert result.custom_provider_login_requested is True


def test_logout_command_requests_provider_picker(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/logout")

    assert result.handled is True
    assert result.logout_picker_requested is True


def test_logout_command_requests_provider_logout(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/logout openai")

    assert result.handled is True
    assert result.logout_provider == "openai"


def test_logout_command_leaves_a_name_no_built_in_has_to_the_session(tmp_path: Path) -> None:
    # It may be a custom provider's, which only the session's home defines.
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/logout nebius")

    assert result.handled is True
    assert result.logout_provider == "nebius"


def test_reload_command_requests_async_session_reload(tmp_path: Path) -> None:
    session = FakeSession(tmp_path)

    result = create_default_command_registry().execute(session, "/reload")

    assert result.handled is True
    assert result.reload_requested is True
    assert result.message is None
    assert session.reload_called is False
    assert session.provider_reload_called is False


def test_resume_without_argument_requests_picker(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    session = FakeSession(tmp_path, manager=manager)

    result = create_default_command_registry().execute(session, "/resume")

    assert result.resume_picker_requested is True
    assert result.message is None
    assert create_default_command_registry().execute(session, "/sessions").handled is False


def test_resume_command_requests_indexed_session(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake-model", title="Test session")
    session = FakeSession(tmp_path, manager=manager)

    result = create_default_command_registry().execute(session, f"/resume {record.id}")

    assert result.resume_session_id == record.id
    assert result.message is None


def test_resume_command_rejects_missing_or_unknown_session(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    session = FakeSession(tmp_path, manager=manager)

    unknown = create_default_command_registry().execute(session, "/resume missing")

    assert unknown.message == "Unknown session: missing"


def test_name_command_shows_current_name_and_usage(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake-model", title="Test session")
    session = FakeSession(tmp_path, manager=manager)
    session.session_id = record.id

    result = create_default_command_registry().execute(session, "/name")

    assert result.message == "Current session name: Test session\nUsage: /name <new name>"


def test_name_command_requests_session_rename(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake-model", title="Old name")
    session = FakeSession(tmp_path, manager=manager)
    session.session_id = record.id

    result = create_default_command_registry().execute(session, "/name Customer bugfix")

    assert result.message == "Session renamed: Customer bugfix"
    assert result.session_name == "Customer bugfix"
    unchanged = manager.get_session(record.id)
    assert unchanged is not None
    assert unchanged.title == "Old name"


def test_name_command_defers_indexing_pending_session(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    session = FakeSession(tmp_path, manager=manager)
    session.session_id = "pending-session"

    result = create_default_command_registry().execute(session, "/name Customer bugfix")

    assert result.message == "Session renamed: Customer bugfix"
    assert result.session_name == "Customer bugfix"
    assert session.ensure_session_indexed_called is False
    assert manager.get_session("pending-session") is None


def test_name_command_reports_missing_session_manager(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(FakeSession(tmp_path), "/name Work")

    assert result.message == "Session manager is not available."


def test_name_command_rejects_multiline_name(tmp_path: Path) -> None:
    manager = SessionManager(TauPaths(home=tmp_path / ".tau", agents_home=tmp_path / ".agents"))
    record = manager.create_session(cwd=tmp_path, model="fake-model")
    session = FakeSession(tmp_path, manager=manager)
    session.session_id = record.id

    result = create_default_command_registry().execute(session, "/name Bad\nName")

    assert result.message == "Session name must be a single line."
    assert manager.get_session(record.id) == record


def test_registry_rejects_duplicate_commands_and_aliases() -> None:
    registry = CommandRegistry()
    command = SlashCommand(
        name="test",
        usage="/test",
        description="Test",
        handler=lambda context: create_default_command_registry().execute(
            context.session, "/session"
        ),
    )
    registry.register(command)

    try:
        registry.register(command)
    except ValueError as exc:
        assert "Duplicate slash command" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("expected duplicate command to fail")


def _extension_session(tmp_path: Path) -> FakeSession:
    session = FakeSession(tmp_path)
    session.extension_choices = (
        ExtensionChoice("linter", "user", "/home/me/.tau/extensions/linter.py", True),
        ExtensionChoice("helper", "package", "helper.extension", False),
    )
    return session


def test_bare_extensions_opens_the_screen(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(_extension_session(tmp_path), "/extensions")
    assert result.extensions_picker_requested
    assert not result.reload_requested


def test_extensions_switches_some_off_and_others_on_in_one_reload(tmp_path: Path) -> None:
    session = _extension_session(tmp_path)
    result = create_default_command_registry().execute(session, "/extensions off linter on helper")
    assert session.extension_switches == [{"linter": False, "helper": True}]
    assert result.reload_requested
    assert result.message == "Switched off: linter. Switched on: helper."


@pytest.mark.parametrize("text", ["/extensions linter", "/extensions off", "/extensions on off"])
def test_extensions_needs_a_state_before_each_name(tmp_path: Path, text: str) -> None:
    session = _extension_session(tmp_path)
    result = create_default_command_registry().execute(session, text)
    assert result.message is not None
    assert result.message.endswith(
        "Usage: /extensions\n       /extensions on <name...>\n       /extensions off <name...>"
    )
    assert session.extension_switches is None


def test_extensions_reports_what_it_cannot_switch(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = _extension_session(tmp_path)
    unknown = registry.execute(session, "/extensions off missing")
    assert unknown.message == "No extension to switch named missing. /extensions lists them."
    assert not unknown.reload_requested
    unchanged = registry.execute(session, "/extensions on linter")
    assert unchanged.message == "Those extensions are already switched so."
    assert not unchanged.reload_requested
    session.extensions_running = True
    running = registry.execute(session, "/extensions off linter")
    assert running.message == "Extensions can be switched only between runs."


def test_extension_choices_format_for_print_mode() -> None:
    assert format_extension_choices(
        (ExtensionChoice("linter", "user", "/x/linter.py", False),)
    ) == ("Extensions (/extensions on|off <name> to switch):\n  off  linter  (user: /x/linter.py)")
    assert format_extension_choices(()).startswith("No extensions to switch")


class _IdleSession(FakeSession):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.cache_keepalive_enabled = False
        self.timed_compaction_enabled = False
        self.auto_compaction_enabled = True

    def set_cache_keepalive(self, enabled: bool) -> None:
        self.cache_keepalive_enabled = enabled

    def set_timed_compaction(self, enabled: bool) -> None:
        self.timed_compaction_enabled = enabled

    def describe_idle_cache(self) -> str | None:
        return "Prompt cache: warm until 14:05; then lapses."


def test_keepalive_shows_and_sets_the_switch(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = _IdleSession(tmp_path)

    shown = registry.execute(session, "/keepalive")
    turned_on = registry.execute(session, "/keepalive on")
    refused = registry.execute(session, "/keepalive maybe")

    assert shown.message == (
        "Prompt-cache keepalive: off\nPrompt cache: warm until 14:05; then lapses."
    )
    assert turned_on.message is not None and turned_on.message.startswith(
        "Prompt-cache keepalive: on"
    )
    assert refused.message == (
        '"state" must be one of "on", "off", got "maybe".\nUsage: /keepalive [on|off]'
    )
    assert session.cache_keepalive_enabled is True


def test_autocompact_timed_sets_timed_compaction(tmp_path: Path) -> None:
    registry = create_default_command_registry()
    session = _IdleSession(tmp_path)

    on = registry.execute(session, "/autocompact timed on")
    assert session.timed_compaction_enabled is True
    assert on.message is not None and on.message.startswith("Timed compaction: on")
    session.auto_compaction_enabled = False
    assert "does nothing" in (registry.execute(session, "/autocompact timed").message or "")
    off = registry.execute(session, "/autocompact timed off")
    assert off.message == "Timed compaction: off"
    # The threshold is untouched.
    assert session.auto_compact_token_threshold == 200


def test_session_states_the_idle_plan(tmp_path: Path) -> None:
    result = create_default_command_registry().execute(_IdleSession(tmp_path), "/session")

    assert result.message is not None
    assert "Prompt cache: warm until 14:05; then lapses." in result.message
