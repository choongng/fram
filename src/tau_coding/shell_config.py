"""Durable shell execution settings for Tau terminal commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from json import JSONDecodeError, loads
from pathlib import Path
from typing import Any

from tau_coding.paths import TauPaths
from tau_coding.project_trust import TrustDefault
from tau_coding.sandbox import SandboxSettings
from tau_coding.sandbox.egress_settings import egress_settings_from_json, egress_to_json
from tau_coding.sandbox.podman import RUNTIME
from tau_coding.workspace_placement import WorkspacePlacement, parse_workspace_placement


class ShellConfigError(ValueError):
    """Raised when Tau shell settings are invalid."""


@dataclass(frozen=True, slots=True)
class ShellSettings:
    """Shell execution settings loaded from Tau home."""

    shell_command_prefix: str | None = None
    default_project_trust: TrustDefault = "ask"
    tool_result_inline_tokens: int | None = None
    """Tokens of a tool result kept inline before it is buffered to a file."""
    workspace_placement: WorkspacePlacement = "local_process"
    """Where a session's workspace runs when ``--workspace`` does not say.

    A `tau-exec` process of its own by default, so that a large read or edit
    does not stall the loop and the TUI, and a crash in a tool, or an
    out-of-memory kill, takes one call and not the session.
    """
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    """The image and limits of a ``sandbox`` placement's container."""

    def to_json(self) -> dict[str, Any]:
        """Serialize these settings to JSON-compatible data."""
        result: dict[str, Any] = {}
        if self.workspace_placement != "local_process":
            result["workspacePlacement"] = self.workspace_placement.replace("_", "-")
        if self.tool_result_inline_tokens is not None:
            result["toolResultInlineTokens"] = self.tool_result_inline_tokens
        if self.default_project_trust != "ask":
            result["defaultProjectTrust"] = self.default_project_trust
        if self.shell_command_prefix is not None:
            result["shellCommandPrefix"] = self.shell_command_prefix
        sandbox = _sandbox_to_json(self.sandbox)
        if sandbox:
            result["sandbox"] = sandbox
        return result


def shell_settings_path(paths: TauPaths | None = None) -> Path:
    """Return the durable shell settings path."""
    return (paths or TauPaths()).home / "settings.json"


def load_shell_settings(paths: TauPaths | None = None) -> ShellSettings:
    """Load durable shell settings, falling back to built-in defaults."""
    path = shell_settings_path(paths)
    if not path.exists():
        return ShellSettings()
    try:
        raw = loads(path.read_text(encoding="utf-8"))
    except JSONDecodeError as exc:
        raise ShellConfigError(f"Shell settings are not valid JSON: {path}") from exc
    if not isinstance(raw, dict):
        raise ShellConfigError("Shell settings must be a JSON object")
    return shell_settings_from_json(raw)


def shell_settings_from_json(data: dict[str, Any]) -> ShellSettings:
    """Parse shell settings from JSON-compatible data."""
    # Read only settings this version understands so fields written by a newer
    # Tau installation cannot prevent an older installation from starting.
    if "shellCommandPrefix" in data and "shell_command_prefix" in data:
        raise ShellConfigError("Use only one of shellCommandPrefix or shell_command_prefix")

    raw_default = data.get("defaultProjectTrust", "ask")
    if raw_default not in {"ask", "always", "never"}:
        raise ShellConfigError("defaultProjectTrust must be ask, always, or never")

    raw_inline = data.get("toolResultInlineTokens")
    if raw_inline is not None and (
        not isinstance(raw_inline, int) or isinstance(raw_inline, bool) or raw_inline <= 0
    ):
        raise ShellConfigError("toolResultInlineTokens must be a positive integer")

    raw_placement = data.get("workspacePlacement", "local-process")
    if not isinstance(raw_placement, str):
        raise ShellConfigError("workspacePlacement must be in-process, local-process or sandbox")
    try:
        placement = parse_workspace_placement(raw_placement)
    except ValueError as exc:
        raise ShellConfigError(
            "workspacePlacement must be in-process, local-process or sandbox"
        ) from exc

    sandbox = sandbox_settings_from_json(data.get("sandbox", {}))

    raw_prefix = data.get("shellCommandPrefix", data.get("shell_command_prefix"))
    if raw_prefix is not None and not isinstance(raw_prefix, str):
        raise ShellConfigError("shellCommandPrefix must be a string")
    return ShellSettings(
        shell_command_prefix=(raw_prefix.strip() or None) if raw_prefix is not None else None,
        default_project_trust=raw_default,
        tool_result_inline_tokens=raw_inline,
        workspace_placement=placement,
        sandbox=sandbox,
    )


_SANDBOX_KEYS = {
    "image": "image",
    "memoryMb": "memory_mb",
    "cpus": "cpus",
    "pids": "pids",
    "tmpMb": "tmp_mb",
    "hostTools": "host_tools",
}
"""The ``sandbox`` setting's keys, and the `SandboxSettings` fields they set.

The runtime is not one: it is always the wrapper root installs, `RUNTIME`,
since what checks the image is the runtime itself.
"""


def sandbox_settings_from_json(data: Any) -> SandboxSettings:
    """Parse the ``sandbox`` setting: the image and the limits.

    A limit can be changed, never removed: each must be a positive number.
    """
    if not isinstance(data, dict):
        raise ShellConfigError("sandbox must be a JSON object")
    if "runtime" in data:
        raise ShellConfigError(
            f"sandbox.runtime is not a setting: the sandbox always runs with {RUNTIME}"
        )
    values: dict[str, Any] = {}
    for key, name in _SANDBOX_KEYS.items():
        if key not in data:
            continue
        value = data[key]
        if name == "image":
            if not isinstance(value, str) or not value.strip():
                raise ShellConfigError(f"sandbox.{key} must be a non-empty string")
            value = value.strip()
        values[name] = value
    if "egress" in data:
        try:
            values["egress"] = egress_settings_from_json(data["egress"])
        except ValueError as exc:
            raise ShellConfigError(str(exc)) from exc
    try:
        return SandboxSettings(**values)
    except ValueError as exc:
        message = str(exc)
        for key, name in _SANDBOX_KEYS.items():
            message = message.replace(f"the sandbox's {name} ", f"sandbox.{key} ")
        raise ShellConfigError(message) from exc


def _sandbox_to_json(settings: SandboxSettings) -> dict[str, Any]:
    default = SandboxSettings()
    result = {
        key: getattr(settings, name)
        for key, name in _SANDBOX_KEYS.items()
        if getattr(settings, name) != getattr(default, name)
    }
    egress = egress_to_json(settings.egress)
    if egress:
        result["egress"] = egress
    return result
