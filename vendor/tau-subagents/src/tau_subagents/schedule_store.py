"""File-backed store for scheduled subagents, ported from pi's schedule-store.ts.

Session-scoped: each Tau session owns its schedules at
``<Tau home>/subagent-schedules/<session_id>.json``, beside the transcripts.
pi stores these under the project ``.pi`` directory, and Tau did under the
project's ``.tau``. They are not the project's, though: a schedule is a prompt
this process will run later, so a file that anything in the project can write
is a way to make the session act. It is state of the session, kept where the
session's other state is. ``/new`` starts a fresh empty store; ``/resume``
reloads the same session file.

A session whose schedules are still in the project gets them carried over
once (`carry_over_legacy_store`), on its first start after the move and only
in a project the user trusts. That start leaves a store in the Tau home
whatever it found, an empty one when there was nothing to carry, and a session
that has a store never looks in the project again.

Every mutation takes an exclusive lock, re-reads the latest state from disk,
applies the change, atomic-writes via temp file + rename, then releases the
lock. pi's lock is a file holding the owner's PID, taken over when that process
is gone; a lock file left empty or holding something else was then never
released. This one is `flock` on a file beside the store: the kernel drops it
when its holder exits, however that happens, so nothing is ever stale and
what the file holds does not matter. The file is left in place between uses,
since removing a locked file would let two holders each lock a different one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - not a POSIX system
    fcntl = None  # type: ignore[assignment]

from tau_exec import Workspace

from .paths import project_tau_dirname, tau_home

STORE_VERSION = 1
STORE_DIRNAME = "subagent-schedules"
# A store is a short list of prompts. One longer than this is not carried over.
LEGACY_STORE_MAX_BYTES = 16_000_000
# The store holds prompts, and belongs to the user alone.
STORE_DIR_MODE = 0o700
_LOCK_RETRY_SECONDS = 0.05
_LOCK_MAX_RETRIES = 100


@dataclass(frozen=True, slots=True)
class ScheduledSubagent:
    """A subagent spawn registered to fire on a schedule (snake_case of pi)."""

    id: str
    name: str
    description: str
    schedule: str
    schedule_type: str  # "cron" | "once" | "interval"
    subagent_type: str
    prompt: str
    enabled: bool
    created_at: str
    run_count: int = 0
    interval_ms: int | None = None
    provider: str | None = None
    model: str | None = None
    thinking: str | None = None
    max_turns: int | None = None
    isolation: str | None = None
    last_run: str | None = None
    last_status: str | None = None  # "success" | "error" | "running"
    next_run: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ScheduledSubagent:
        fields = {
            "id",
            "name",
            "description",
            "schedule",
            "schedule_type",
            "subagent_type",
            "prompt",
            "enabled",
            "created_at",
            "run_count",
            "interval_ms",
            "provider",
            "model",
            "thinking",
            "max_turns",
            "isolation",
            "last_run",
            "last_status",
            "next_run",
        }
        return cls(**{key: value for key, value in data.items() if key in fields})


def resolve_store_path(session_id: str, home: Path | None = None) -> Path:
    """Storage path for a session-scoped schedule store, in the Tau home."""
    return tau_home(home) / STORE_DIRNAME / f"{session_id}.json"


def legacy_store_path(session_id: str) -> str:
    """Where a session's store was kept: a path of the project's workspace."""
    return f"{project_tau_dirname()}/{STORE_DIRNAME}/{session_id}.json"


def parse_store(raw: bytes) -> list[ScheduledSubagent] | None:
    """The schedules in the bytes of a store file; None when it is no store."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("jobs", []), list):
        return None
    jobs: dict[str, ScheduledSubagent] = {}
    for item in data.get("jobs", []):
        if isinstance(item, dict):
            try:
                job = ScheduledSubagent.from_dict(item)
            except TypeError:
                continue
            jobs[job.id] = job
    return list(jobs.values())


def adopt_legacy_store(file_path: Path, raw: bytes) -> bool:
    """Make the store at `file_path` from the bytes of an old one, once.

    True when this call made it. Nothing is done when the store is already
    there, so the old file is read into a session at most once, and a second
    call changes nothing. The store appears whole or not at all: it is
    written beside its place and renamed into it, so a crash on the way
    leaves no store, and the next start carries the old one over again. The
    old file is the caller's, and is not touched.
    """
    jobs = parse_store(raw)
    if jobs is None:
        return False
    return _make_store_once(file_path, jobs)


def start_empty_store(file_path: Path) -> bool:
    """Make an empty store at `file_path` unless one is there; True if made.

    What a session's first start leaves when it carried nothing over. The
    store being there is what says the question of an old one is settled.
    """
    return _make_store_once(file_path, [])


def _make_store_once(file_path: Path, jobs: list[ScheduledSubagent]) -> bool:
    if file_path.exists():
        return False
    _ensure_store_dir(file_path)
    with _locked(file_path):
        # Another session process may have made it while this one waited.
        if file_path.exists():
            return False
        _write_store(file_path, jobs)
        return True


async def carry_over_legacy_store(
    workspace: Workspace, session_id: str, file_path: Path, *, trusted: bool
) -> str | None:
    """Settle, on a session's first start, what becomes of its old store.

    A session whose store is in the Tau home already is left alone, and this
    is the only thing checked from its second start on: whatever the first
    start finds, it leaves a store, with the old schedules in it or empty.
    So the project is looked at once in a session's life, and a file that
    appears there later is never read.

    Returns a line to show the user when an old store was found and left
    where it is, which is therefore said once. The old store is a file
    anything in the project could have written, and a schedule is a prompt
    this process will run later. So it is taken only from a project the
    user trusts (`trusted`), and only where the workspace is this process
    itself; a workspace that runs elsewhere is not believed about what the
    session should do later.

    A workspace that fails to answer settles nothing: no store is made, and
    the next start asks again.
    """
    if await asyncio.to_thread(file_path.exists):
        return None
    relative = legacy_store_path(session_id)
    said: str | None = None
    raw: bytes | None = None
    try:
        info = await workspace.info()
        if info.placement != "in_process" or not trusted:
            if await workspace.stat(relative) is not None:
                said = _not_carried(relative, in_process=info.placement == "in_process")
        else:
            (chunk,) = await workspace.read_files(
                [relative], max_bytes_each=LEGACY_STORE_MAX_BYTES
            )
            if chunk is not None:
                if chunk.eof and parse_store(chunk.data) is not None:
                    raw = chunk.data
                else:
                    said = (
                        f"Schedules kept in the project at {relative} could not"
                        " be read, and were not carried over."
                    )
    except (OSError, ValueError):
        return None
    if raw is not None:
        await asyncio.to_thread(adopt_legacy_store, file_path, raw)
    else:
        await asyncio.to_thread(start_empty_store, file_path)
    return said


def _not_carried(relative: str, *, in_process: bool) -> str:
    why = (
        "this project is not trusted"
        if in_process
        else "this session's workspace runs outside Tau"
    )
    return (
        f"Schedules kept in the project at {relative} were not carried over:"
        f" {why}, and a schedule is not taken from one. Schedule them again to"
        " keep them."
    )


def _lock_path(file_path: Path) -> Path:
    return file_path.with_name(file_path.name + ".lock")


def _write_store(file_path: Path, jobs: list[ScheduledSubagent]) -> None:
    """Replace the store at `file_path`, whole: never a part of one."""
    payload = {"version": STORE_VERSION, "jobs": [job.to_dict() for job in jobs]}
    tmp = file_path.with_name(file_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, file_path)


def _ensure_store_dir(file_path: Path) -> None:
    """Make the directory of the store, for this user alone."""
    directory = file_path.parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        directory.mkdir(mode=STORE_DIR_MODE)
        # `mkdir` takes the umask off its mode, and never adds to it.
        directory.chmod(STORE_DIR_MODE)


@contextlib.contextmanager
def _locked(file_path: Path) -> Iterator[None]:
    """Hold the store's lock: `flock`, exclusive, on the file beside it.

    The lock is the kernel's and goes with the descriptor, so a holder that
    dies has let go, and a lock file that is empty or holds anything at all
    is no lock. Waits a bounded time for another holder, then raises.
    """
    lock_path = _lock_path(file_path)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if fcntl is not None:
            _flock(fd, lock_path)
        yield
    finally:
        # Closing releases it. The file stays: see the module docstring.
        os.close(fd)


def _flock(fd: int, lock_path: Path) -> None:
    for _ in range(_LOCK_MAX_RETRIES):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(_LOCK_RETRY_SECONDS)
        else:
            return
    raise RuntimeError(f"Failed to acquire schedule lock: {lock_path}")


class ScheduleStore:
    """Session-scoped, locked, atomic JSON store of scheduled subagents."""

    def __init__(self, file_path: Path) -> None:
        self._file_path = file_path
        self._jobs: dict[str, ScheduledSubagent] = {}
        self._load()

    def _load(self) -> None:
        if not self._file_path.exists():
            return
        try:
            jobs = parse_store(self._file_path.read_bytes())
        except OSError:
            return
        if jobs is None:
            return  # corrupt — start fresh; the next save rewrites it
        self._jobs = {job.id: job for job in jobs}

    def _save(self) -> None:
        _write_store(self._file_path, list(self._jobs.values()))

    def _with_lock(self, mutate):  # noqa: ANN001, ANN202
        _ensure_store_dir(self._file_path)
        with _locked(self._file_path):
            self._load()
            result = mutate()
            self._save()
            return result

    def list(self) -> list[ScheduledSubagent]:
        return list(self._jobs.values())

    def get(self, job_id: str) -> ScheduledSubagent | None:
        return self._jobs.get(job_id)

    def has_name(self, name: str, except_id: str | None = None) -> bool:
        return any(
            job.id != except_id and job.name == name for job in self._jobs.values()
        )

    def add(self, job: ScheduledSubagent) -> None:
        def mutate() -> None:
            self._jobs[job.id] = job

        self._with_lock(mutate)

    def update(self, job_id: str, **patch: object) -> ScheduledSubagent | None:
        if job_id not in self._jobs:
            return None  # no-op fast path — don't lock or touch disk

        def mutate() -> ScheduledSubagent | None:
            existing = self._jobs.get(job_id)
            if existing is None:
                return None
            updated = replace(existing, **patch)
            self._jobs[job_id] = updated
            return updated

        return self._with_lock(mutate)

    def remove(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            return False

        def mutate() -> bool:
            return self._jobs.pop(job_id, None) is not None

        return self._with_lock(mutate)
