"""Which of the user's extensions are switched off, and which on.

The user's extension directory and installed package extensions load at every
launch, except a package extension its distribution declares off by default.
A name in ``disabled`` is skipped, and an extension off by default loads only
when its name is in ``enabled``. The lists live in the Tau home, so they hold
for every session and project; ``--no-extensions`` and an explicit ``-e`` path
still say what one launch loads. A missing or unreadable file switches nothing.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

EXTENSION_SETTINGS_FILENAME = "extension-settings.json"


def extension_settings_path(home: Path) -> Path:
    """Return the settings file in the Tau home ``home``."""
    return home / EXTENSION_SETTINGS_FILENAME


@dataclass(frozen=True, slots=True)
class ExtensionSwitches:
    """The extensions the user switched off and those they switched on."""

    disabled: frozenset[str] = frozenset()
    enabled: frozenset[str] = frozenset()


def read_extension_switches(home: Path) -> ExtensionSwitches:
    """Return the extension switches saved in ``home``."""
    try:
        data = json.loads(extension_settings_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ExtensionSwitches()
    if not isinstance(data, dict):
        return ExtensionSwitches()
    return ExtensionSwitches(
        disabled=_names(data.get("disabled")),
        enabled=_names(data.get("enabled")),
    )


def _names(value: object) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(name for name in value if isinstance(name, str) and name)


def write_extension_switches(home: Path, switches: ExtensionSwitches) -> None:
    """Save ``switches`` in ``home``, atomically.

    ``enabled`` is written only when it names something, so a file with no
    extension switched on reads as it did before the key existed.
    """
    path = extension_settings_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, list[str]] = {"disabled": sorted(switches.disabled)}
    if switches.enabled:
        data["enabled"] = sorted(switches.enabled)
    text = json.dumps(data, indent=2) + "\n"
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
