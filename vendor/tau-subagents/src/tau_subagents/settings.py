"""Settings for the subagents extension, ported from pi-subagents.

Settings are read from two JSON files and shallow-merged, project overriding
user:

    ~/.tau/subagents.json          user defaults, on this machine
    .tau/subagents.json            project overrides, in the workspace

Keys mirror pi's camelCase (`maxConcurrent`, `defaultMaxTurns`, `graceTurns`,
`defaultJoinMode`, `transcriptRetentionDays`, `stallNoticeSeconds`,
`jobsRetentionDays`, `jobsLogMaxBytes`, `maxDepth`). Missing files are treated as empty;
malformed JSON is ignored rather than crashing the session. Out-of-range or
wrong-typed values are silently dropped and the field keeps its default.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from pathlib import Path

from tau_exec import Workspace

from .paths import project_tau_dirname, tau_home

# A settings file is a few keys. One longer than this is read as no file.
SETTINGS_MAX_BYTES = 1_000_000

JOIN_MODES = ("async", "group", "smart")
JOBS_RETENTION_DAYS_DEFAULT = 30
JOBS_LOG_MAX_BYTES_DEFAULT = 0
TRANSCRIPT_RETENTION_DAYS_DEFAULT: int | None = None
# Fifteen quiet minutes: long enough that a slow build or test suite rarely
# trips it, short enough that a wedged agent is not left for an hour.
STALL_NOTICE_SECONDS_DEFAULT = 900
# A backstop, not a working limit: a parent, its sub-agents, and two further
# levels cover every sensible use, and a chain that reaches it is a model
# passing its task on instead of doing it.
MAX_DEPTH_DEFAULT = 3


@dataclass(frozen=True, slots=True)
class SubagentSettings:
    """Effective subagent settings for one Tau session."""

    max_concurrent: int = 4
    default_max_turns: int | None = None
    grace_turns: int = 5
    default_join_mode: str = "smart"
    # ADR 0003: durable transcripts under ~/.tau/subagents/. None keeps them
    # indefinitely; a positive value sweeps by age; 0 uses ephemeral storage.
    transcript_retention_days: int | None = TRANSCRIPT_RETENTION_DAYS_DEFAULT
    # Seconds without an event from a background agent before the parent is
    # told it may be stalled, once per quiet stretch. 0 turns the notice off.
    stall_notice_seconds: int = STALL_NOTICE_SECONDS_DEFAULT
    # Age at which a finished job's directory is removed on session_start.
    # 0 never sweeps; a job that is still running is never swept at any value.
    jobs_retention_days: int = JOBS_RETENTION_DAYS_DEFAULT
    # Bytes a job's log may reach before its process group is killed with
    # outcome "log_overflow". 0 means no cap, which is the default because a
    # cap nobody asked for is a job killed for talking too much.
    jobs_log_max_bytes: int = JOBS_LOG_MAX_BYTES_DEFAULT
    # Levels of sub-agents below the session a person started. A sub-agent at
    # this depth cannot spawn another.
    max_depth: int = MAX_DEPTH_DEFAULT


async def load_subagent_settings(
    workspace: Workspace, home: Path | None = None
) -> SubagentSettings:
    """Load and merge user then project settings into a SubagentSettings.

    The user's file is in the Tau home, on this machine. The project's is a
    file of the project, read through its workspace.
    """
    merged = await asyncio.to_thread(_read_file, _user_file(home))
    merged.update(await _read_project_file(workspace))
    return _from_dict(merged)


def load_user_settings(home: Path | None = None) -> SubagentSettings:
    """The user's settings alone: what holds before the project's are read."""
    return _from_dict(_read_file(_user_file(home)))


def _user_file(home: Path | None) -> Path:
    return tau_home(home) / "subagents.json"


def _read_file(path: Path) -> dict[str, object]:
    try:
        return _parse(path.read_bytes())
    except OSError:
        return {}


async def _read_project_file(workspace: Workspace) -> dict[str, object]:
    # A project that cannot be read has no settings of its own, as it has no
    # agent types: the user's settings hold, and the session goes on. A remote
    # workspace fails in more ways than a file does (a lost connection, an
    # error on the far side), and each is a project that cannot be read.
    try:
        (chunk,) = await workspace.read_files(
            [f"{project_tau_dirname()}/subagents.json"],
            max_bytes_each=SETTINGS_MAX_BYTES,
        )
    except Exception:
        return {}
    # A file cut short is not JSON, and one that long is not settings.
    if chunk is None or not chunk.eof:
        return {}
    return _parse(chunk.data)


def _parse(raw: bytes) -> dict[str, object]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _from_dict(data: dict[str, object]) -> SubagentSettings:
    settings = SubagentSettings()
    max_concurrent = _int_in_range(data.get("maxConcurrent"), 1, 1024)
    if max_concurrent is not None:
        settings = replace(settings, max_concurrent=max_concurrent)
    default_max_turns = _int_in_range(data.get("defaultMaxTurns"), 0, 10000)
    if default_max_turns is not None:
        settings = replace(
            settings,
            default_max_turns=None if default_max_turns == 0 else default_max_turns,
        )
    grace_turns = _int_in_range(data.get("graceTurns"), 1, 1000)
    if grace_turns is not None:
        settings = replace(settings, grace_turns=grace_turns)
    join_mode = data.get("defaultJoinMode")
    if isinstance(join_mode, str) and join_mode in JOIN_MODES:
        settings = replace(settings, default_join_mode=join_mode)
    retention = _int_in_range(data.get("transcriptRetentionDays"), 0, 3650)
    if retention is not None:
        settings = replace(settings, transcript_retention_days=retention)
    stall = _int_in_range(data.get("stallNoticeSeconds"), 0, 86_400)
    if stall is not None:
        settings = replace(settings, stall_notice_seconds=stall)
    jobs_retention = _int_in_range(data.get("jobsRetentionDays"), 0, 3650)
    if jobs_retention is not None:
        settings = replace(settings, jobs_retention_days=jobs_retention)
    log_bytes = _int_in_range(data.get("jobsLogMaxBytes"), 0, 2**40)
    if log_bytes is not None:
        settings = replace(settings, jobs_log_max_bytes=log_bytes)
    max_depth = _int_in_range(data.get("maxDepth"), 1, 64)
    if max_depth is not None:
        settings = replace(settings, max_depth=max_depth)
    return settings


def _int_in_range(value: object, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < low or value > high:
        return None
    return value
