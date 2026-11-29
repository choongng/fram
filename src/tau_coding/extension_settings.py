"""Which of the user's extensions are switched off.

The user's extension directory and installed package extensions load at every
launch. A name listed here is skipped instead, until it is switched back on.
The list lives in the Tau home, so it holds for every session and project;
``--no-extensions`` and an explicit ``-e`` path still say what one launch
loads. A missing or unreadable file switches nothing off.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

EXTENSION_SETTINGS_FILENAME = "extension-settings.json"


def extension_settings_path(home: Path) -> Path:
    """Return the settings file in the Tau home ``home``."""
    return home / EXTENSION_SETTINGS_FILENAME


def read_disabled_extensions(home: Path) -> frozenset[str]:
    """Return the extension names switched off in ``home``."""
    try:
        data = json.loads(extension_settings_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    names = data.get("disabled") if isinstance(data, dict) else None
    if not isinstance(names, list):
        return frozenset()
    return frozenset(name for name in names if isinstance(name, str) and name)


def write_disabled_extensions(home: Path, names: Iterable[str]) -> None:
    """Save ``names`` as the extensions switched off in ``home``, atomically."""
    path = extension_settings_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"disabled": sorted(set(names))}, indent=2) + "\n"
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
