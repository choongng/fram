"""Start the terminal UI on a session made in this process.

The TUI package holds a session only as a `SessionClient`, and does not import
`tau_coding.session`. Something has to make the session, wrap it and hand it
over, and that is here: outside the package, so the package stays free of the
session's module, and a frontend started against a session somewhere else
needs none of this.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from tau_coding.credentials import FileCredentialStore
from tau_coding.local_session_client import local_session_client
from tau_coding.project_trust import TrustOverride
from tau_coding.provider_config import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER_NAME,
    OpenAICompatibleProviderConfig,
    ProviderConfig,
    ProviderConfigError,
    ProviderSelection,
    explaining_saved_default,
    load_provider_settings,
    provider_has_usable_credentials,
    resolve_provider_selection,
    resolve_startup_thinking_level,
    startup_model_choice,
)
from tau_coding.provider_runtime import (
    ClosableModelProvider,
    create_model_provider,
    outbound_huggingface_inference_provider,
)
from tau_coding.resources import ResourceDiagnostic
from tau_coding.session import (
    CodingSession,
    CodingSessionConfig,
    ModelChoice,
    jsonl_session_storage,
)
from tau_coding.session_manager import CodingSessionRecord, SessionManager
from tau_coding.session_preparation import prepare_coding_session
from tau_coding.shell_config import load_shell_settings
from tau_coding.thinking import ThinkingLevel
from tau_coding.tui.app import LoginRequiredProvider, TauTuiApp, _configure_herdr_textual_mouse
from tau_coding.tui.config import (
    load_tui_settings,
)
from tau_coding.tui.project_trust import prompt_project_trust
from tau_coding.tui.themes import (
    parse_custom_tui_themes,
    set_custom_tui_themes,
)
from tau_coding.workspace_placement import WorkspacePlacement


def _explicit_resume_record(
    manager: SessionManager,
    *,
    session_id: str | None,
) -> CodingSessionRecord | None:
    if session_id is None:
        return None
    record = manager.get_session(session_id)
    if record is None:
        raise RuntimeError(f"Unknown session: {session_id}")
    return record


def _create_startup_session_record(
    manager: SessionManager,
    *,
    cwd: Path,
    selection: ProviderSelection,
    inference_provider: str | None = None,
) -> CodingSessionRecord:
    if inference_provider is None:
        return manager.prepare_session(
            cwd=cwd,
            model=selection.model,
            provider_name=selection.provider.name,
        )
    try:
        return manager.prepare_session(
            cwd=cwd,
            model=selection.model,
            provider_name=selection.provider.name,
            inference_provider=inference_provider,
            inference_provider_mode="fixed",
        )
    except TypeError:
        try:
            return manager.prepare_session(
                cwd=cwd,
                model=selection.model,
                provider_name=selection.provider.name,
                inference_provider=inference_provider,
            )
        except TypeError:
            return manager.prepare_session(
                cwd=cwd,
                model=selection.model,
                provider_name=selection.provider.name,
            )


def _resolve_tui_startup_selection(
    settings: Any,
    *,
    record: Any | None,
    provider_name: str | None,
    model: str | None,
    explicit_resume: bool,
) -> ProviderSelection:
    if provider_name is not None or model is not None:
        return resolve_provider_selection(settings, provider_name=provider_name, model=model)

    if explicit_resume:
        record_selection = _selection_from_session_record(settings, record)
        if record_selection is not None:
            return record_selection

    default_selection = resolve_provider_selection(settings)
    if provider_has_usable_credentials(
        default_selection.provider,
        credential_reader=FileCredentialStore(),
    ):
        return default_selection

    fallback_selection = _first_usable_startup_selection(settings)
    return fallback_selection or default_selection


def _first_usable_startup_selection(settings: Any) -> ProviderSelection | None:
    credential_store = FileCredentialStore()
    for provider in settings.providers:
        if provider_has_usable_credentials(provider, credential_reader=credential_store):
            return ProviderSelection(provider=provider, model=provider.default_model)
    return None


def _selection_from_session_record(settings: Any, record: Any | None) -> ProviderSelection | None:
    if record is None:
        return None
    record_model = getattr(record, "model", None)
    if not isinstance(record_model, str) or not record_model:
        return None

    record_provider = getattr(record, "provider_name", None)
    if isinstance(record_provider, str) and record_provider:
        try:
            return resolve_provider_selection(
                settings,
                provider_name=record_provider,
                model=record_model,
            )
        except Exception:
            return None

    for choice in _usable_scoped_startup_choices(settings):
        if choice.model == record_model:
            return resolve_provider_selection(
                settings,
                provider_name=choice.provider_name,
                model=choice.model,
            )

    credential_store = FileCredentialStore()
    for provider in settings.providers:
        if record_model not in provider.models:
            continue
        if not provider_has_usable_credentials(provider, credential_reader=credential_store):
            continue
        return ProviderSelection(provider=provider, model=record_model)
    return None


def _usable_scoped_startup_choices(settings: Any) -> tuple[ModelChoice, ...]:
    credential_store = FileCredentialStore()
    choices: list[ModelChoice] = []
    for item in settings.scoped_models:
        try:
            provider = settings.get_provider(item.provider)
        except Exception:
            continue
        if item.model not in provider.models:
            continue
        if not provider_has_usable_credentials(provider, credential_reader=credential_store):
            continue
        choices.append(ModelChoice(provider_name=item.provider, model=item.model))
    return tuple(choices)


def _resource_conflict_alert(
    diagnostics: Sequence[ResourceDiagnostic],
) -> str | None:
    """Format skill and prompt precedence conflicts as one startup alert."""
    prefix = "overrides lower-precedence resource at "
    conflicts = [
        diagnostic
        for diagnostic in diagnostics
        if diagnostic.kind in {"skill", "prompt"}
        and diagnostic.name is not None
        and diagnostic.path is not None
        and diagnostic.message.startswith(prefix)
    ]
    if not conflicts:
        return None

    lines = ["Conflicting skills/prompts detected:"]
    for diagnostic in conflicts:
        resource_kind = "skill" if diagnostic.kind == "skill" else "prompt template"
        shadowed_path = diagnostic.message.removeprefix(prefix)
        lines.append(
            f"- {resource_kind} '{diagnostic.name}': {diagnostic.path} overrides {shadowed_path}"
        )
    lines.append("Rename or remove duplicate resources to clear this alert.")
    return "\n".join(lines)


def _startup_inference_provider(
    selection: ProviderSelection,
    record: CodingSessionRecord | None,
) -> str | None:
    provider = selection.provider
    if not isinstance(provider, OpenAICompatibleProviderConfig) or provider.name != "huggingface":
        return None
    if record is not None and record.model == selection.model:
        return record.inference_provider
    return provider.inference_providers.get(selection.model)


def _startup_inference_provider_mode(
    selection: ProviderSelection,
    record: CodingSessionRecord | None,
) -> Literal["automatic", "fixed"]:
    if record is not None and record.model == selection.model:
        return record.inference_provider_mode
    return "fixed" if _startup_inference_provider(selection, None) is not None else "automatic"


async def run_tui_app(
    *,
    model: str | None,
    cwd: Path,
    session_id: str | None = None,
    new_session: bool = False,
    provider_name: str | None = None,
    auto_compact_token_threshold: int | None = None,
    initial_prompt: str | None = None,
    session_manager: SessionManager | None = None,
    startup_notice: str | None = None,
    startup_update_notice: str | None = None,
    deferred_startup_update_notice: Callable[[], str | None] | None = None,
    startup_notices: Sequence[str] = (),
    extension_paths: tuple[Path, ...] = (),
    extensions_enabled: bool = True,
    project_extensions_enabled: bool = False,
    append_system_prompt_paths: tuple[Path, ...] = (),
    custom_system_prompt: str | None = None,
    append_system_prompt: str | None = None,
    trust_override: TrustOverride | None = None,
    thinking_level_override: ThinkingLevel | None = None,
    workspace_placement: WorkspacePlacement | None = None,
) -> str | None:
    """Run the Textual app and return the active id when its session is persisted.

    `workspace_placement` is where the workspace runs; the
    ``workspacePlacement`` setting says when it is None.
    """
    _configure_herdr_textual_mouse()
    if new_session and session_id is not None:
        raise RuntimeError("--session and --new-session cannot be used together")

    provider_settings = load_provider_settings()
    shell_settings = load_shell_settings()
    manager = session_manager or SessionManager()
    record = _explicit_resume_record(
        manager,
        session_id=session_id,
    )
    if session_id is None:
        provider_name, model = startup_model_choice(
            provider_settings, provider_name=provider_name, model=model
        )
    selection: ProviderSelection | None = None
    try:
        selection = _resolve_tui_startup_selection(
            provider_settings,
            record=record,
            provider_name=provider_name,
            model=model,
            explicit_resume=session_id is not None,
        )
    except ProviderConfigError:
        # A resumed record may point at a process-local provider that is not in
        # durable settings. Let the staged loader resolve it after trusted
        # built-in/project extensions are loaded.
        dynamic_resume = (
            session_id is not None
            and record is not None
            and record.provider_name is not None
            and provider_name is None
            and model is None
        )
        explicit_dynamic = provider_name is not None and model is not None
        if not dynamic_resume and not explicit_dynamic:
            raise
    startup_message: str | None = None
    startup_error_notice: str | None = None
    explicit_selection = provider_name is not None or model is not None
    selected_provider_name: str = (
        provider_name
        if provider_name is not None
        else (record.provider_name if record is not None else None)
        or (selection.provider.name if selection is not None else DEFAULT_PROVIDER_NAME)
    )
    selected_model = (
        model
        if explicit_selection and model is not None
        else (record.model if record is not None else None)
        or (selection.model if selection is not None else DEFAULT_MODEL)
    )
    # Keep static-provider construction compatible with embedded TUI callers,
    # while dynamic providers are deliberately left for CodingSession.load()
    # after trusted extension setup. The provider passed below is owned by the
    # prepared session when the real loader is used.
    initial_provider: ClosableModelProvider | None = None
    runtime_provider_config: ProviderConfig | None = selection.provider if selection else None
    inference_provider = _startup_inference_provider(selection, record) if selection else None
    inference_provider_mode: Literal["automatic", "fixed"] = (
        _startup_inference_provider_mode(selection, record) if selection else "automatic"
    )
    if selection is not None:
        try:
            initial_provider = create_model_provider(
                selection.provider,
                # A live Codex default is validated by the staged session loader.
                model=selection.model if selection.model in selection.provider.models else None,
                inference_provider=outbound_huggingface_inference_provider(
                    inference_provider,
                    inference_provider_mode,
                ),
                thinking_level=(
                    resolve_startup_thinking_level(
                        selection.provider,
                        selection.model,
                        cli_override=thinking_level_override,
                    )
                    if selection.model in selection.provider.models
                    else None
                ),
            )
        except RuntimeError as exc:
            login_required_message = (
                "Login required. Run /login to choose a provider, "
                f"or /login {selected_provider_name} to continue with the current provider."
            )
            startup_message = f"{login_required_message}\n\nStartup error: {exc}"
            startup_error_notice = (
                f"Startup provider creation failed for "
                f"{selection.provider.name}:{selection.model}: {exc}"
            )
            initial_provider = LoginRequiredProvider(startup_message)
            runtime_provider_config = None
    elif not explicit_selection:
        startup_message = (
            "Login required. Run /login to choose a provider, "
            f"or /login {selected_provider_name} to continue with the current provider."
        )
        initial_provider = LoginRequiredProvider(startup_message)
    session: CodingSession | None = None
    try:
        index_on_first_persist = False
        if record is None:
            if selection is not None:
                record = _create_startup_session_record(
                    manager,
                    cwd=cwd,
                    selection=selection,
                    inference_provider=inference_provider,
                )
            else:
                if provider_name is None or model is None:
                    raise ProviderConfigError(
                        "An explicit provider and model are required for this startup."
                    )
                record = manager.prepare_session(
                    cwd=cwd,
                    model=model,
                    provider_name=provider_name,
                )
            index_on_first_persist = manager.get_session(record.id) is None

        with explaining_saved_default(provider_settings, provider_name=provider_name):
            prepared = await prepare_coding_session(
                CodingSessionConfig(
                    provider=initial_provider,
                    model=record.model or selected_model,
                    cwd=record.cwd,
                    storage=jsonl_session_storage(record.path),
                    session_id=record.id,
                    session_manager=manager,
                    provider_name=selected_provider_name,
                    inference_provider=inference_provider,
                    inference_provider_mode=inference_provider_mode,
                    requested_provider=provider_name if explicit_selection else None,
                    requested_model=model if explicit_selection else None,
                    session_provider_name=record.provider_name,
                    provider_settings=provider_settings,
                    runtime_provider_config=runtime_provider_config,
                    auto_compact_token_threshold=auto_compact_token_threshold,
                    index_on_first_persist=index_on_first_persist,
                    long_lived=True,
                    shell_command_prefix=shell_settings.shell_command_prefix,
                    workspace_placement=(workspace_placement or shell_settings.workspace_placement),
                    tool_result_inline_tokens=shell_settings.tool_result_inline_tokens,
                    extension_paths=extension_paths,
                    extensions_enabled=extensions_enabled,
                    project_extensions_enabled=project_extensions_enabled,
                    custom_system_prompt=custom_system_prompt,
                    cli_append_system_prompt_paths=append_system_prompt_paths,
                    append_system_prompt=append_system_prompt,
                    thinking_level_override=thinking_level_override,
                    trust_override=trust_override,
                    trust_default=shell_settings.default_project_trust,
                    trust_interactive=True,
                    trust_prompt=prompt_project_trust,
                    defer_authoritative_writes=True,
                    owns_initial_provider=initial_provider is not None,
                ),
                session_loader=CodingSession,
            )
        try:
            session = await prepared.adopt()
        except ValueError:
            candidate = prepared.session
            trust_resolution = getattr(candidate, "project_trust_resolution", None)
            if trust_resolution is None or not trust_resolution.cancelled:
                raise
            # The preparation object already closed the unpublished candidate.
            # Do not close that candidate again from the outer finally block.
            del candidate
            return None
        trust_resolution = getattr(session, "project_trust_resolution", None)
        if trust_resolution is not None and trust_resolution.cancelled:
            return None

        custom_themes, theme_diagnostics = parse_custom_tui_themes(
            await local_session_client(session).read_theme_files()
        )
        set_custom_tui_themes(custom_themes)
        legacy_notices = (startup_notice,) if startup_notice else ()
        error_notices = (startup_error_notice,) if startup_error_notice else ()
        theme_notices = tuple(diagnostic.format() for diagnostic in theme_diagnostics)
        workspace_notices = tuple(
            diagnostic.format()
            for diagnostic in getattr(session, "resource_diagnostics", ())
            if diagnostic.kind == "workspace"
        )
        all_startup_notices = tuple(
            (
                *error_notices,
                *startup_notices,
                *legacy_notices,
                *theme_notices,
                *workspace_notices,
            )
        )
        resource_conflict_alert = _resource_conflict_alert(
            getattr(session, "resource_diagnostics", ())
        )
        thinking_warning = getattr(session, "thinking_config_warning", None)
        startup_alerts = tuple(
            alert
            for alert in (resource_conflict_alert, thinking_warning)
            if isinstance(alert, str) and alert
        )
        app = TauTuiApp(
            session,
            tui_settings=load_tui_settings(),
            startup_message=startup_message,
            startup_update_notice=startup_update_notice,
            deferred_update_notice=deferred_startup_update_notice,
            startup_alerts=startup_alerts,
            startup_notices=all_startup_notices,
            initial_prompt=initial_prompt,
        )
        set_trust_prompt = getattr(session, "set_project_trust_prompt", None)
        if set_trust_prompt is not None:
            prompt_trust = getattr(app, "prompt_project_trust", None)
            if prompt_trust is not None:
                set_trust_prompt(prompt_trust)
        await app.run_async()
    finally:
        if session is not None:
            close_session = getattr(session, "aclose", None)
            if close_session is not None:
                await close_session()
        # Compatibility for lightweight test/embedded session loaders that do
        # not expose ownership. A real CodingSession owns the exact candidate,
        # so this branch does not double-close it.
        if (
            initial_provider is not None
            and getattr(session, "provider", None) is not initial_provider
        ):
            with suppress(Exception):
                await initial_provider.aclose()

    active_session_id: str | None = getattr(session, "session_id", None)
    if active_session_id is None or manager.get_session(active_session_id) is None:
        return None
    return active_session_id


__all__ = ["run_tui_app"]
