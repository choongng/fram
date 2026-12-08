"""Slash command registry for Tau coding sessions."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from tau_agent.tools import AgentTool
from tau_agent.types import JSONValue
from tau_coding.branding import BRANDING
from tau_coding.command_args import (
    ON_OFF,
    CommandArgs,
    CommandArgsError,
    CommandParam,
    format_usage,
    parse_args,
    usage_lines,
)
from tau_coding.context_window import parse_auto_compaction_threshold
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.provider_catalog import BUILTIN_PROVIDER_CATALOG, builtin_provider_entry
from tau_coding.reasoning_guard import ReasoningGuardSetting, parse_reasoning_guard
from tau_coding.reload import CodingReloadSummary, ReloadCategorySummary
from tau_coding.resources import ResourceDiagnostic
from tau_coding.session_manager import (
    CodingSessionRecord,
    SessionManager,
    normalize_session_name,
)
from tau_coding.session_types import ExtensionChoice
from tau_coding.skills import Skill
from tau_coding.system_prompt import (
    ProjectContextFile,
    SystemPromptInspection,
    SystemPromptSource,
    format_system_prompt_inspection,
)
from tau_coding.thinking import normalize_thinking_level

LOGIN_PROVIDER_ALIASES = {
    "anthropic-api": ("anthropic", "api-key"),
    "anthropic-subscription": ("anthropic", "subscription"),
}


class CommandSession(Protocol):
    """Session attributes available to slash-command handlers."""

    @property
    def cwd(self) -> Path: ...

    @property
    def model(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def available_models(self) -> Sequence[str]: ...

    @property
    def available_providers(self) -> Sequence[str]: ...

    @property
    def tools(self) -> Sequence[AgentTool]: ...

    @property
    def skills(self) -> Sequence[Skill]: ...

    @property
    def prompt_templates(self) -> Sequence[PromptTemplate]: ...

    @property
    def context_files(self) -> Sequence[ProjectContextFile]: ...

    @property
    def context_token_estimate(self) -> int: ...

    @property
    def auto_compact_token_threshold(self) -> int | None: ...

    @property
    def auto_compaction_enabled(self) -> bool: ...

    def set_auto_compact_token_threshold(self, threshold: int) -> None: ...

    @property
    def reasoning_guard(self) -> ReasoningGuardSetting: ...

    @property
    def reasoning_budget_chars(self) -> int | None: ...

    def set_reasoning_guard(self, setting: ReasoningGuardSetting) -> None: ...

    def set_auto_compaction_enabled(self, enabled: bool) -> None: ...

    @property
    def cache_keepalive_enabled(self) -> bool: ...

    def set_cache_keepalive(self, enabled: bool) -> None: ...

    @property
    def timed_compaction_enabled(self) -> bool: ...

    def set_timed_compaction(self, enabled: bool) -> None: ...

    def describe_idle_cache(self) -> str | None: ...

    @property
    def context_window_tokens(self) -> int: ...

    @property
    def declared_context_window_tokens(self) -> int | None: ...

    @property
    def extension_choices(self) -> Sequence[ExtensionChoice]: ...

    def set_extensions_enabled(self, changes: Mapping[str, bool]) -> tuple[str, ...]: ...

    @property
    def thinking_level(self) -> str: ...

    @property
    def available_thinking_levels(self) -> Sequence[str]: ...

    @property
    def resource_diagnostics(self) -> Sequence[ResourceDiagnostic]: ...

    @property
    def system_prompt(self) -> str: ...

    @property
    def system_prompt_inspection(self) -> SystemPromptInspection: ...

    @property
    def session_id(self) -> str | None: ...

    @property
    def session_title(self) -> str | None: ...

    @property
    def session_manager(self) -> SessionManager | None: ...

    def ensure_session_indexed(self) -> None: ...

    def set_model(self, model: str) -> None: ...


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Result of handling a coding-session slash command."""

    handled: bool
    exit_requested: bool = False
    clear_requested: bool = False
    reload_requested: bool = False
    new_session_requested: bool = False
    compact_summary: str | None = None
    #: A prompt to send once the agent would otherwise stop, as `/queue` asks.
    follow_up_prompt: str | None = None
    export_requested: bool = False
    export_destination: Path | None = None
    export_format: str | None = None
    resume_session_id: str | None = None
    resume_picker_requested: bool = False
    prompts_picker_requested: bool = False
    tree_picker_requested: bool = False
    login_picker_requested: bool = False
    custom_provider_login_requested: bool = False
    local_requested: bool = False
    providers_requested: bool = False
    sidebar_toggle_requested: bool = False
    login_provider: str | None = None
    login_method: str | None = None
    logout_picker_requested: bool = False
    logout_provider: str | None = None
    model_picker_requested: bool = False
    model_selection_provider: str | None = None
    model_selection_model: str | None = None
    #: The model `/model-probe` asks the provider's server about.
    model_probe: str | None = None
    tools_picker_requested: bool = False
    extensions_picker_requested: bool = False
    skills_picker_requested: bool = False
    theme_picker_requested: bool = False
    settings_requested: bool = False
    thinking_level: str | None = None
    theme: str | None = None
    message: str | None = None
    #: A message the command is still working out: what an extension's handler
    #: returned when it is a coroutine. `resolve_command_message` awaits it.
    pending_message: Awaitable[str | None] | None = None
    system_prompt_inspection: SystemPromptInspection | None = None
    session_name: str | None = None


@dataclass(frozen=True, slots=True)
class CommandContext:
    """Runtime context passed to slash-command handlers."""

    session: CommandSession
    registry: CommandRegistry
    text: str
    name: str
    args: str
    #: The arguments, parsed by the command's declaration and keyed by
    #: parameter name. Empty for a command that declares none.
    values: Mapping[str, JSONValue] = field(default_factory=dict)
    #: The subcommand the first word selected, if any.
    subcommand: str | None = None

    def text_value(self, name: str) -> str | None:
        """The parsed value of parameter `name` as text, or None when not given."""
        value = self.values.get(name)
        return None if value is None else str(value)


CommandHandler = Callable[[CommandContext], CommandResult]


async def resolve_command_message(result: CommandResult) -> CommandResult:
    """Return `result` with a message it was still working out in place.

    The command path is synchronous, so a handler that must wait for its
    answer hands back an awaitable. Whoever shows the result awaits it here.
    """
    if result.pending_message is None:
        return result
    return replace(result, message=await result.pending_message, pending_message=None)


@dataclass(frozen=True, slots=True, kw_only=True)
class SlashCommand:
    """A registered slash command and its user-facing metadata.

    A command that declares `args` has them parsed and checked before its
    handler runs, and its `usage` derived from them, one line per subcommand.
    One without keeps the `usage` it was given and parses its own text.
    """

    name: str
    description: str
    handler: CommandHandler
    usage: str = ""
    args: CommandArgs | None = None
    aliases: tuple[str, ...] = ()
    search_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.usage:
            object.__setattr__(self, "usage", "\n".join(self.usage_lines()))

    def usage_lines(self) -> tuple[str, ...]:
        """How the command is written: one line, or one per subcommand."""
        if self.args is not None:
            return usage_lines(self.name, self.args)
        return tuple(self.usage.splitlines()) or (f"/{self.name}",)


class CommandRegistry:
    """Parse, register, list, and execute slash commands."""

    def __init__(self) -> None:
        self._commands: dict[str, SlashCommand] = {}
        self._aliases: dict[str, str] = {}

    def register(self, command: SlashCommand) -> None:
        """Register a slash command and its aliases."""
        name = _normalize_name(command.name)
        if name in self._commands:
            raise ValueError(f"Duplicate slash command: /{name}")
        self._commands[name] = command
        for alias in command.aliases:
            normalized_alias = _normalize_name(alias)
            if normalized_alias in self._commands or normalized_alias in self._aliases:
                raise ValueError(f"Duplicate slash command alias: /{normalized_alias}")
            self._aliases[normalized_alias] = name

    def get(self, name: str) -> SlashCommand | None:
        """Return a command by name or alias."""
        normalized = _normalize_name(name)
        command_name = self._aliases.get(normalized, normalized)
        return self._commands.get(command_name)

    def list_commands(self) -> tuple[SlashCommand, ...]:
        """Return registered commands sorted by name."""
        return tuple(self._commands[name] for name in sorted(self._commands))

    def execute(self, session: CommandSession, text: str) -> CommandResult:
        """Execute a slash command, or return unhandled for ordinary prompts."""
        stripped = text.strip()
        if not stripped.startswith("/"):
            return CommandResult(handled=False)

        if stripped.startswith("/skill:"):
            return CommandResult(handled=False)

        name, args = _parse_command(stripped)
        if not name:
            return CommandResult(handled=False)

        command = self.get(name)
        if command is None:
            return CommandResult(handled=False)

        values: Mapping[str, JSONValue] = {}
        subcommand: str | None = None
        if command.args is not None:
            try:
                parsed = parse_args(command.args, args)
            except CommandArgsError as exc:
                return CommandResult(
                    handled=True, message=f"{exc}\n{format_usage(command.usage_lines())}"
                )
            values, subcommand = parsed.values, parsed.subcommand
        return command.handler(
            CommandContext(
                session=session,
                registry=self,
                text=stripped,
                name=name,
                args=args,
                values=values,
                subcommand=subcommand,
            )
        )


AUTOCOMPACT_ARGS = CommandArgs(
    params=(
        CommandParam(
            "threshold",
            {
                "anyOf": [
                    {"type": "integer", "minimum": 1, "title": "tokens"},
                    {"type": "string", "pattern": "^[0-9]+%$", "title": "percent%"},
                    {"enum": ["off"]},
                ]
            },
            description="Compact when the context reaches this size.",
        ),
    ),
    subcommands={
        "timed": CommandArgs(
            params=(
                CommandParam(
                    "state",
                    ON_OFF,
                    description="Compact before an idle session's prompt cache lapses.",
                ),
            )
        )
    },
)
REASONING_GUARD_ARGS = CommandArgs(
    params=(
        CommandParam(
            "setting",
            {
                "anyOf": [
                    {"enum": ["on", "off"]},
                    {"type": "integer", "minimum": 1, "title": "chars"},
                ]
            },
            description="Switch the guard, or set its budget in characters.",
        ),
    )
)
EXPORT_ARGS = CommandArgs(
    params=(CommandParam("destination"),),
    options=(CommandParam("format", {"enum": ["html", "jsonl"]}),),
)
_EXTENSION_NAMES = CommandArgs(
    params=(CommandParam("name", required=True, many=True, choices="extensions"),)
)
EXTENSIONS_ARGS = CommandArgs(subcommands={"on": _EXTENSION_NAMES, "off": _EXTENSION_NAMES})


def create_default_command_registry() -> CommandRegistry:
    """Create Tau's built-in slash command registry."""
    registry = CommandRegistry()
    registry.register(
        SlashCommand(
            name="quit",
            args=CommandArgs(),
            description="Exit the current session.",
            handler=_exit_command,
            aliases=("exit",),
        )
    )
    registry.register(
        SlashCommand(
            name="new",
            args=CommandArgs(),
            description="Start a new session.",
            handler=_new_command,
            search_terms=("clear", "reset"),
        )
    )
    registry.register(
        SlashCommand(
            name="queue",
            args=CommandArgs(params=(CommandParam("prompt", required=True, rest=True),)),
            description="Send a prompt once the agent finishes, instead of steering it now.",
            handler=_queue_command,
            search_terms=("follow-up", "follow up", "later"),
        )
    )
    registry.register(
        SlashCommand(
            name="compact",
            args=CommandArgs(params=(CommandParam("instructions", rest=True),)),
            description="Summarize and compact active context.",
            handler=_compact_command,
        )
    )
    registry.register(
        SlashCommand(
            name="autocompact",
            args=AUTOCOMPACT_ARGS,
            description="Show or set the automatic compaction threshold, or timed compaction.",
            handler=_autocompact_command,
            search_terms=("compact", "threshold", "context"),
        )
    )
    registry.register(
        SlashCommand(
            name="keepalive",
            args=CommandArgs(params=(CommandParam("state", ON_OFF),)),
            description="Show or set whether an idle session keeps its prompt cache warm.",
            handler=_keepalive_command,
            search_terms=("cache", "prompt cache", "idle"),
        )
    )
    registry.register(
        SlashCommand(
            name="reasoning-guard",
            args=REASONING_GUARD_ARGS,
            description="Show or set the reasoning loop cut and budget.",
            handler=_reasoning_guard_command,
            search_terms=("budget", "loop"),
        )
    )
    registry.register(
        SlashCommand(
            name="export",
            args=EXPORT_ARGS,
            description="Export the current session.",
            handler=_export_command,
        )
    )
    registry.register(
        SlashCommand(
            name="session",
            args=CommandArgs(),
            description="Show session info and stats.",
            handler=_status_command,
            search_terms=("info",),
        )
    )
    registry.register(
        SlashCommand(
            name="system",
            args=CommandArgs(),
            description="Show the active system prompt without saving it.",
            handler=_system_command,
            search_terms=("prompt", "instructions"),
        )
    )
    registry.register(
        SlashCommand(
            name="skill",
            usage="/skill:<name> [request]",
            description="Expand a loaded skill into your prompt.",
            handler=_skill_command,
            search_terms=("skills",),
        )
    )
    registry.register(
        SlashCommand(
            name="skills",
            args=CommandArgs(),
            description="Browse and insert a loaded skill.",
            handler=_skills_command,
            search_terms=("skill", "picker", "search"),
        )
    )
    registry.register(
        SlashCommand(
            name="hotkeys",
            args=CommandArgs(),
            description="Show common keyboard shortcuts.",
            handler=_hotkeys_command,
            search_terms=("keys", "shortcuts", "bindings"),
        )
    )
    registry.register(
        SlashCommand(
            name="prompts",
            args=CommandArgs(),
            description="Choose a loaded prompt template.",
            handler=_prompts_command,
            search_terms=("templates", "picker"),
        )
    )
    registry.register(
        SlashCommand(
            name="reload",
            args=CommandArgs(),
            description="Reload local resources and project context.",
            handler=_reload_command,
        )
    )
    registry.register(
        SlashCommand(
            name="resume",
            args=CommandArgs(params=(CommandParam("session-id", choices="sessions"),)),
            description="Resume a previous session.",
            handler=_resume_command,
            search_terms=("history", "previous"),
        )
    )
    registry.register(
        SlashCommand(
            name="tree",
            args=CommandArgs(),
            description="Branch from a previous session entry.",
            handler=_tree_command,
            search_terms=("branch", "history", "fork"),
        )
    )
    registry.register(
        SlashCommand(
            name="name",
            args=CommandArgs(params=(CommandParam("new name", rest=True),)),
            description="Rename the current session.",
            handler=_name_command,
            search_terms=("rename", "title"),
        )
    )
    registry.register(
        SlashCommand(
            name="model",
            args=CommandArgs(params=(CommandParam("model", rest=True, choices="models"),)),
            description="Choose the active model, star models and set their default thinking.",
            handler=_model_command,
            search_terms=("star", "starred", "ctrl+p"),
        )
    )
    registry.register(
        SlashCommand(
            name="model-probe",
            args=CommandArgs(params=(CommandParam("model", rest=True, choices="models"),)),
            description=(
                "Ask the provider's server for a model's context window, loading the model "
                "if it must, and save it to the catalog."
            ),
            handler=_model_probe_command,
            search_terms=("context", "window", "ctx-size", "probe"),
        )
    )
    registry.register(
        SlashCommand(
            name="extensions",
            args=EXTENSIONS_ARGS,
            description="Switch your extensions off or on.",
            handler=_extensions_command,
            search_terms=("plugins", "disable", "enable"),
        )
    )
    registry.register(
        SlashCommand(
            name="tools",
            args=CommandArgs(),
            description="Browse tools available to the active session.",
            handler=_tools_command,
            search_terms=("capabilities", "reference"),
        )
    )
    registry.register(
        SlashCommand(
            name="theme",
            args=CommandArgs(params=(CommandParam("name", choices="themes"),)),
            description="Show or set the TUI theme.",
            handler=_theme_command,
            search_terms=("light", "dark", "contrast"),
        )
    )
    registry.register(
        SlashCommand(
            name="settings",
            args=CommandArgs(),
            description="Show and change every setting in one list.",
            handler=_settings_command,
            search_terms=("preferences", "options", "config"),
        )
    )
    registry.register(
        SlashCommand(
            name="local",
            args=CommandArgs(),
            description="Configure and manage local backends.",
            handler=_local_command,
            search_terms=("backends", "inference"),
        )
    )
    registry.register(
        SlashCommand(
            name="sidebar",
            args=CommandArgs(),
            description="Show or hide the TUI sidebar for this session.",
            handler=_sidebar_command,
            search_terms=("toggle", "visibility", "panel"),
        )
    )
    registry.register(
        SlashCommand(
            name="providers",
            args=CommandArgs(),
            description="List, edit and probe your providers.",
            handler=_providers_command,
            search_terms=("endpoints", "api keys", "models"),
        )
    )
    registry.register(
        SlashCommand(
            name="login",
            args=CommandArgs(params=(CommandParam("provider", choices="providers"),)),
            description="Connect a provider with OAuth or an API key.",
            handler=_login_command,
        )
    )
    registry.register(
        SlashCommand(
            name="logout",
            args=CommandArgs(params=(CommandParam("provider", choices="providers"),)),
            description="Remove saved credentials for a built-in provider.",
            handler=_logout_command,
        )
    )
    return registry


def _help_command(context: CommandContext) -> CommandResult:
    lines = ["Available commands:"]
    for command in context.registry.list_commands():
        lines.append(f"{command.usage}\t{command.description}")
    return CommandResult(handled=True, message="\n".join(lines))


def _exit_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, exit_requested=True, message="Exiting session.")


def _new_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, new_session_requested=True)


def _queue_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, follow_up_prompt=context.text_value("prompt") or "")


def _compact_command(context: CommandContext) -> CommandResult:
    return CommandResult(
        handled=True,
        compact_summary=context.text_value("instructions") or "",
    )


def _autocompact_command(context: CommandContext) -> CommandResult:
    session = context.session
    if context.subcommand == "timed":
        state = context.text_value("state")
        if state is not None:
            session.set_timed_compaction(state == "on")
        return CommandResult(handled=True, message=_timed_compaction_status(session))
    value = context.text_value("threshold")
    if value is None:
        return CommandResult(handled=True, message=_autocompact_status(session))
    try:
        # The declaration checked the form; this checks it against the window.
        threshold = parse_auto_compaction_threshold(value, session.declared_context_window_tokens)
    except ValueError as exc:
        return CommandResult(
            handled=True,
            message=f"{exc}\nSetting unchanged. {_autocompact_status(session)}",
        )
    if threshold is None:
        session.set_auto_compaction_enabled(False)
    else:
        session.set_auto_compact_token_threshold(threshold)
    return CommandResult(handled=True, message=_autocompact_status(session))


def _autocompact_status(session: CommandSession) -> str:
    threshold = session.auto_compact_token_threshold
    if not session.auto_compaction_enabled or threshold is None:
        return "Auto-compact: off"
    window = session.declared_context_window_tokens
    share = f" ({threshold * 100 // window}% of {window} context window)" if window else ""
    return f"Auto-compact threshold: {threshold} tokens{share}"


def _timed_compaction_status(session: CommandSession) -> str:
    if not session.timed_compaction_enabled:
        return "Timed compaction: off"
    if not session.auto_compaction_enabled:
        return "Timed compaction: on, but auto-compact is off, so it does nothing"
    return "Timed compaction: on" + _idle_plan_suffix(session)


def _keepalive_command(context: CommandContext) -> CommandResult:
    session = context.session
    state = context.text_value("state")
    if state is not None:
        session.set_cache_keepalive(state == "on")
    return CommandResult(handled=True, message=_keepalive_status(session))


def _keepalive_status(session: CommandSession) -> str:
    state = "on" if session.cache_keepalive_enabled else "off"
    return f"Prompt-cache keepalive: {state}" + _idle_plan_suffix(session)


def _idle_plan_suffix(session: CommandSession) -> str:
    plan = session.describe_idle_cache()
    return f"\n{plan}" if plan else ""


def _reasoning_guard_command(context: CommandContext) -> CommandResult:
    session = context.session
    setting = context.text_value("setting")
    if setting is not None:
        session.set_reasoning_guard(parse_reasoning_guard(setting))
    return CommandResult(handled=True, message=_reasoning_guard_status(session))


def _reasoning_guard_status(session: CommandSession) -> str:
    if not session.reasoning_guard.enabled:
        return "Reasoning guard: off"
    budget = session.reasoning_budget_chars
    in_force = f"{budget} characters of thinking per turn" if budget else "no thinking budget"
    return f"Reasoning guard: on, {in_force}"


def _export_command(context: CommandContext) -> CommandResult:
    destination = context.text_value("destination")
    return CommandResult(
        handled=True,
        export_requested=True,
        export_destination=None if destination is None else Path(destination).expanduser(),
        export_format=context.text_value("format"),
    )


def _status_command(context: CommandContext) -> CommandResult:
    session = context.session
    context_usage = getattr(session, "context_usage", None)
    lines = [
        f"Model: {session.model}",
        f"Provider: {session.provider_name}",
        f"CWD: {session.cwd}",
        f"Tools: {len(session.tools)}",
        f"Skills: {len(session.skills)}",
        f"Prompt templates: {len(session.prompt_templates)}",
        f"Context files: {len(session.context_files)}",
        f"Estimated context tokens: {session.context_token_estimate}",
        f"Context window: {session.context_window_tokens}",
    ]
    if session.provider_name == "huggingface":
        route = getattr(session, "inference_provider", None)
        mode = getattr(session, "inference_provider_mode", "fixed" if route else "automatic")
        if mode == "automatic":
            route_status = f"automatic (last observed {route})" if route else "automatic"
        else:
            route_status = f"{route} (fixed)" if route else "fixed"
        lines.append(f"Hugging Face inference provider: {route_status}")
    context_window_source = getattr(session, "context_window_source", None)
    if context_window_source:
        lines.append(f"Context window source: {context_window_source}")
    discovery_error = getattr(session, "model_limits_discovery_error", None)
    if discovery_error:
        lines.append(f"Model limit discovery: unavailable ({discovery_error})")
    if context_usage is not None:
        if context_usage.uses_provider_usage:
            lines.append(
                "Context token basis: "
                f"provider={context_usage.provider_tokens}, "
                f"estimated trailing={context_usage.trailing_tokens}",
            )
        else:
            lines.append(
                "Context token breakdown: "
                f"system={context_usage.system_tokens}, "
                f"messages={context_usage.message_tokens}, "
                f"tools={context_usage.tool_tokens}",
            )
    lines.extend(_thinking_status_lines(session))
    lines.append(f"Resource diagnostics: {len(session.resource_diagnostics)}")
    if session.auto_compact_token_threshold is not None:
        lines.append(f"Auto compact threshold: {session.auto_compact_token_threshold}")
    describe_idle_cache = getattr(session, "describe_idle_cache", None)
    idle_plan = describe_idle_cache() if callable(describe_idle_cache) else None
    if idle_plan:
        lines.append(idle_plan)
    if session.session_id is not None:
        lines.append(f"Session: {session.session_id}")
    if session.session_title:
        lines.append(f"Session name: {session.session_title}")
    return CommandResult(handled=True, message="\n".join(lines))


def _system_command(context: CommandContext) -> CommandResult:
    inspection = getattr(context.session, "system_prompt_inspection", None)
    if inspection is None:
        inspection = SystemPromptInspection(
            text=context.session.system_prompt,
            sources=(
                SystemPromptSource(
                    kind="runtime",
                    label="Effective system prompt",
                    source=f"active {BRANDING.product_name} session",
                    content=context.session.system_prompt,
                ),
            ),
        )
    return CommandResult(
        handled=True,
        message=format_system_prompt_inspection(inspection),
        system_prompt_inspection=inspection,
    )


def _hotkeys_command(context: CommandContext) -> CommandResult:
    lines = [
        "Common keyboard shortcuts:",
        "- Enter: submit prompt",
        "- Ctrl+J: insert newline",
        "- Alt+Enter: queue follow-up while running",
        "- Esc: cancel active run",
        "- Ctrl+K: open slash-command completions",
        "- Ctrl+R: open session picker",
        "- Ctrl+P / Shift+Ctrl+P: cycle starred models forward / backward",
        "- Shift+Tab: cycle thinking mode",
        "- Ctrl+T: toggle thinking tokens",
        "- Ctrl+O: collapse or expand tool output",
        "- PgUp/PgDn: page the transcript",
        "- Ctrl+B: show or hide the sidebar",
        "- Ctrl+C: clear prompt input",
        "- Ctrl+Z: suspend to the shell (fg resumes it)",
        "- Ctrl+_ or Ctrl+/: undo in the prompt and editors (Ctrl+Y redoes)",
        "- Ctrl+D: quit",
    ]
    return CommandResult(handled=True, message="\n".join(lines))


def _skills_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, skills_picker_requested=True)


def _resources_command(context: CommandContext) -> CommandResult:
    session = context.session
    lines = [
        f"Skills: {len(session.skills)}",
        f"Prompt templates: {len(session.prompt_templates)}",
        f"Context files: {len(session.context_files)}",
    ]
    if session.resource_diagnostics:
        lines.append("")
        lines.extend(_format_diagnostics(session.resource_diagnostics))
    else:
        lines.append("Resource diagnostics: none")
    return CommandResult(handled=True, message="\n".join(lines))


def _reload_command(context: CommandContext) -> CommandResult:
    # Reload owns async extension lifecycle hooks, so frontends execute it from
    # their async command path rather than inside this synchronous registry.
    return CommandResult(handled=True, reload_requested=True)


def _context_command(context: CommandContext) -> CommandResult:
    session = context.session
    if not session.context_files:
        lines = ["No project context files loaded."]
        if session.resource_diagnostics:
            lines.append("")
            lines.extend(_format_diagnostics(session.resource_diagnostics, kind="context"))
        return CommandResult(handled=True, message="\n".join(lines))

    lines = ["Active project context files:"]
    lines.extend(f"- {context_file.path}" for context_file in session.context_files)
    if session.resource_diagnostics:
        lines.append("")
        lines.extend(_format_diagnostics(session.resource_diagnostics, kind="context"))
    return CommandResult(handled=True, message="\n".join(lines))


def _skill_command(context: CommandContext) -> CommandResult:
    return CommandResult(
        handled=True,
        message="Use /skill:<name> [request] to expand a loaded skill into your prompt.",
    )


def _prompts_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, prompts_picker_requested=True)


def _resume_command(context: CommandContext) -> CommandResult:
    session_id = context.text_value("session-id")
    if session_id is None:
        return CommandResult(handled=True, resume_picker_requested=True)
    manager = context.session.session_manager
    if manager is None:
        return CommandResult(handled=True, message="Session manager is not available.")
    if manager.get_session(session_id) is None:
        return CommandResult(handled=True, message=f"Unknown session: {session_id}")
    return CommandResult(
        handled=True,
        resume_session_id=session_id,
    )


def _tree_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, tree_picker_requested=True)


def _name_command(context: CommandContext) -> CommandResult:
    manager = context.session.session_manager
    session_id = context.session.session_id
    if manager is None or session_id is None:
        return CommandResult(handled=True, message="Session manager is not available.")

    new_name = context.text_value("new name")
    if new_name is None:
        record = manager.get_session(session_id)
        title = (
            record.title if record is not None else context.session.session_title
        ) or "Untitled session"
        return CommandResult(
            handled=True,
            message=f"Current session name: {title}\nUsage: /name <new name>",
        )

    try:
        name = _validated_session_name(new_name)
    except ValueError as exc:
        return CommandResult(handled=True, message=str(exc))

    return CommandResult(
        handled=True,
        session_name=name,
        message=f"Session renamed: {name}",
    )


def _format_sessions(context: CommandContext) -> str:
    manager = context.session.session_manager
    if manager is None:
        return "Session manager is not available."

    records = manager.list_sessions(context.session.cwd)
    if not records:
        return "No sessions found."

    lines = ["Indexed sessions:"]
    for record in records:
        lines.append(_format_session_record(record))
    return "\n".join(lines)


def _extensions_command(context: CommandContext) -> CommandResult:
    if context.subcommand is None:
        return CommandResult(handled=True, extensions_picker_requested=True)
    names = context.values.get("name")
    words = [context.subcommand, *(names if isinstance(names, list) else [])]
    # `on` and `off` set the state of the names after them, so one command,
    # and one reload, can switch some extensions off and others on.
    changes: dict[str, bool] = {}
    enabled = True
    for word in map(str, words):
        if word.lower() in ("on", "off"):
            enabled = word.lower() == "on"
        else:
            changes[word] = enabled
    if not changes:
        usage = format_usage(usage_lines("extensions", EXTENSIONS_ARGS))
        return CommandResult(handled=True, message=f"Name the extensions to switch.\n{usage}")
    try:
        changed = context.session.set_extensions_enabled(changes)
    except RuntimeError:
        return CommandResult(handled=True, message="Extensions can be switched only between runs.")
    except ValueError as exc:
        return CommandResult(handled=True, message=f"{exc} /extensions lists them.")
    if not changed:
        return CommandResult(handled=True, message="Those extensions are already switched so.")
    lines = []
    switched_on = [name for name in changed if changes[name]]
    switched_off = [name for name in changed if not changes[name]]
    if switched_off:
        lines.append(f"Switched off: {', '.join(switched_off)}.")
    if switched_on:
        lines.append(f"Switched on: {', '.join(switched_on)}.")
    return CommandResult(handled=True, reload_requested=True, message=" ".join(lines))


def format_extension_choices(choices: Sequence[ExtensionChoice]) -> str:
    """List the extensions `/extensions` can switch, for a frontend with no screen."""
    if not choices:
        return "No extensions to switch: none were found, or this launch loads none."
    lines = ["Extensions (/extensions on|off <name> to switch):"]
    for choice in choices:
        state = "on " if choice.enabled else "off"
        lines.append(f"  {state}  {choice.name}  ({choice.source}: {choice.location})")
    return "\n".join(lines)


def _tools_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, tools_picker_requested=True)


def _model_command(context: CommandContext) -> CommandResult:
    # The picker uses the current snapshot and refreshes catalogs after opening.
    # Rebuilding the active provider here can prevent the picker from opening.
    model = context.text_value("model")
    if model is not None:
        available_models = set(context.session.available_models)
        if available_models and model not in available_models:
            models = ", ".join(sorted(available_models))
            return CommandResult(
                handled=True,
                message=f"Unknown model for provider {context.session.provider_name}: {model}\n"
                f"Available models: {models}",
            )
        if callable(getattr(context.session, "select_provider_model", None)):
            return CommandResult(
                handled=True,
                model_selection_provider=context.session.provider_name,
                model_selection_model=model,
            )
        context.session.set_model(model)
        return CommandResult(handled=True, message=f"Current model: {model}")

    return CommandResult(handled=True, model_picker_requested=True)


def _model_probe_command(context: CommandContext) -> CommandResult:
    session = context.session
    model = context.text_value("model") or session.model
    available_models = set(session.available_models)
    if available_models and model not in available_models:
        return CommandResult(
            handled=True,
            message=f"Unknown model for provider {session.provider_name}: {model}\n"
            f"Available models: {', '.join(sorted(available_models))}",
        )
    return CommandResult(handled=True, model_probe=model)


def _thinking_command(context: CommandContext) -> CommandResult:
    session = context.session
    available = tuple(session.available_thinking_levels)
    if not context.args:
        lines = _thinking_status_lines(session)
        if available:
            lines.append(f"Available modes: {', '.join(available)}")
        else:
            lines.insert(1, f"Current model: {session.provider_name}:{session.model}")
        return CommandResult(handled=True, message="\n".join(lines))

    if not available:
        message = f"Thinking controls are unavailable for {session.provider_name}:{session.model}"
        reason = _thinking_unavailable_reason(session)
        if reason:
            message = f"{message}: {reason}"
        return CommandResult(
            handled=True,
            message=message,
        )
    try:
        level = normalize_thinking_level(context.args)
    except ValueError as exc:
        return CommandResult(handled=True, message=str(exc))
    if level not in available:
        modes = ", ".join(available)
        return CommandResult(
            handled=True,
            message=(
                f"Thinking mode {level} is not available for "
                f"{session.provider_name}:{session.model}\n"
                f"Available modes: {modes}"
            ),
        )
    return CommandResult(handled=True, thinking_level=level)


def _thinking_status_lines(session: CommandSession) -> list[str]:
    if tuple(session.available_thinking_levels):
        lines = [f"Thinking mode: {session.thinking_level}"]
        warning = getattr(session, "thinking_config_warning", None)
        if isinstance(warning, str) and warning:
            lines.append(f"Thinking warning: {warning}")
        return lines
    lines = ["Thinking mode: unavailable"]
    reason = _thinking_unavailable_reason(session)
    if reason:
        lines.append(f"Thinking unavailable: {reason}")
    return lines


def _thinking_unavailable_reason(session: CommandSession) -> str | None:
    reason = getattr(session, "thinking_unavailable_reason", None)
    return reason if isinstance(reason, str) and reason else None


def _settings_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, settings_requested=True)


def _theme_command(context: CommandContext) -> CommandResult:
    theme_name = context.text_value("name")
    if theme_name is None:
        return CommandResult(handled=True, theme_picker_requested=True)

    # Imported lazily so importing this module never pulls in `tau_coding.tui`
    # (whose package __init__ imports Textual) until /theme actually executes.
    from tau_coding.tui.themes import available_tui_theme_names

    available = available_tui_theme_names()
    if theme_name not in available:
        themes = ", ".join(available)
        return CommandResult(
            handled=True,
            message=f"Unknown theme: {theme_name}\nAvailable themes: {themes}",
        )
    return CommandResult(handled=True, theme=theme_name)


def _local_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, local_requested=True)


def _providers_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, providers_requested=True)


def _sidebar_command(context: CommandContext) -> CommandResult:
    return CommandResult(handled=True, sidebar_toggle_requested=True)


def _login_command(context: CommandContext) -> CommandResult:
    provider_name = context.text_value("provider") or ""
    if provider_name in {"custom", "new", "add"}:
        return CommandResult(handled=True, custom_provider_login_requested=True)
    if provider_name:
        aliased_provider = LOGIN_PROVIDER_ALIASES.get(provider_name)
        if aliased_provider is not None:
            provider_name, login_method = aliased_provider
        else:
            login_method = None
        entry = builtin_provider_entry(provider_name)
        if entry is None:
            providers = ", ".join(
                [
                    *(entry.name for entry in BUILTIN_PROVIDER_CATALOG),
                    *LOGIN_PROVIDER_ALIASES,
                ]
            )
            return CommandResult(
                handled=True,
                message=(
                    f"Unknown login provider: {provider_name}\nAvailable providers: {providers}"
                ),
            )
        return CommandResult(
            handled=True,
            login_provider=entry.name,
            login_method=login_method,
        )

    return CommandResult(handled=True, login_picker_requested=True)


def _logout_command(context: CommandContext) -> CommandResult:
    provider_name = context.text_value("provider") or ""
    if provider_name:
        # A name no built-in provider has may be a custom provider's, which
        # the session's home defines; the session says if it is not.
        return CommandResult(handled=True, logout_provider=provider_name)

    return CommandResult(handled=True, logout_picker_requested=True)


def _format_session_record(record: CodingSessionRecord) -> str:
    title = record.title or "Untitled"
    return f"- {record.id}: {title} ({record.model}) {record.cwd}"


def _format_diagnostics(
    diagnostics: Sequence[ResourceDiagnostic], *, kind: str | None = None
) -> list[str]:
    filtered = [diagnostic for diagnostic in diagnostics if kind is None or diagnostic.kind == kind]
    if not filtered:
        return ["Resource diagnostics: none"]
    lines = ["Resource diagnostics:"]
    lines.extend(f"- {diagnostic.format()}" for diagnostic in filtered)
    return lines


def with_reload_summary(message: str | None, summary: str) -> str:
    """Put a reload's ``summary`` after what the command that asked for it said."""
    return summary if not message else f"{message}\n\n{summary}"


def format_reload_summary(summary: CodingReloadSummary) -> str:
    lines = [
        "Reloaded local coding resources and project context.",
        "Resources:",
        f"- Skills: {_format_reload_category(summary.skills)}",
        f"- Prompt templates: {_format_reload_category(summary.prompt_templates)}",
        f"- Extensions: {_format_reload_category(summary.extensions)}",
        "Context:",
        f"- Project context files: {_format_reload_category(summary.context_files)}",
        "- Next-turn system prompt: "
        + ("rebuilt" if summary.system_prompt_rebuilt else "unchanged"),
        "Diagnostics:",
        f"- Resource diagnostics: {_format_reload_category(summary.diagnostics)}",
        "Provider config:",
        "- Not refreshed by /reload; use /login or /model for provider/model settings.",
    ]
    return "\n".join(lines)


def _format_reload_category(summary: ReloadCategorySummary) -> str:
    status = "changed" if summary.changed else "unchanged"
    delta = _format_count_delta(summary.delta)
    suffix = f", {delta}" if delta is not None else ""
    return f"{summary.after} total ({status}{suffix})"


def _format_count_delta(delta: int) -> str | None:
    if delta == 0:
        return None
    return f"{delta:+d}"


def _parse_command(text: str) -> tuple[str, str]:
    # The name ends at any whitespace, so `/queue` and a new line starts a
    # multi-line prompt rather than naming a command `queue\n…`.
    command = text[1:]
    end = next((i for i, char in enumerate(command) if char.isspace()), len(command))
    return _normalize_name(command[:end]), command[end:].strip()


def _validated_session_name(value: str) -> str:
    if not value.strip():
        raise ValueError("Usage: /name <new name>")
    return normalize_session_name(value)


def _normalize_name(name: str) -> str:
    return name.strip().removeprefix("/").lower()
