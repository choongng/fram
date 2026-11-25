"""The `tau-job` command: start one job from a shell and report on it.

What a job is, and the process behind it, are the local workspace's: see
`tau_exec.local_jobs` and `tau_exec.local_job_store`. This module is the
command line over them, and it re-exports the names the jobs tool still
imports from here.

Process groups, sessions and the fork behind `--detach` are POSIX; on any
other platform this command does not work.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from tau_exec.local_jobs import (
    POLL_SECONDS,
    SPAWN_FAILED_RC,
    TERM_GRACE_SECONDS,
    kill_job,
    spawn,
    spawn_detached,
    supervise_async,
    wait_for_finish,
)

from .jobs import DONE_NAME, MANIFEST_NAME, JobStore
from .paths import jobs_home

__all__ = [
    "POLL_SECONDS",
    "SPAWN_FAILED_RC",
    "TERM_GRACE_SECONDS",
    "UsageError",
    "kill_job",
    "main",
    "spawn",
    "spawn_detached",
    "supervise_async",
    "wait_for_finish",
]


class UsageError(ValueError):
    """A command line `main` can explain in one line and exit 2 over."""


def main(argv: list[str] | None = None) -> int:
    """`tau-job` entry point: parse, spawn, supervise, report.

    Prints `<id>\\t<log path>` on stdout by default, so a script can capture
    the pair, or the manifest and the finished job as one JSON object under
    `--json`. The foreground exit code is the job's own return code, which is
    what lets `tau-job` compose like `timeout`; `--detach` prints the id and
    exits 0 as soon as the supervisor reports it. A missing `--`, an empty
    command, or a bad option is a usage error: one line on stderr, exit 2.
    """
    try:
        spec = _parse_args(sys.argv[1:] if argv is None else argv)
    except UsageError as exc:
        print(f"tau-job: {exc}", file=sys.stderr)
        return 2
    store = _store()
    try:
        if spec.detach:
            job = spawn_detached(
                store,
                label=spec.label,
                argv=spec.argv,
                cwd=spec.cwd,
                cap=spec.cap,
                env=spec.env,
                log_max_bytes=spec.log_max_bytes,
            )
            print(job.id, flush=True)
            return 0
        return asyncio.run(_run_foreground(store, spec))
    except UsageError as exc:  # pragma: no cover - parser already ran
        print(f"tau-job: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"tau-job: {exc}", file=sys.stderr)
        return SPAWN_FAILED_RC


async def _run_foreground(store: JobStore, spec: _Spec) -> int:
    """Spawn, print what was spawned, supervise, return the exit code."""
    job, process = await spawn(
        store,
        label=spec.label,
        argv=spec.argv,
        cwd=spec.cwd,
        cap=spec.cap,
        env=spec.env,
        log_max_bytes=spec.log_max_bytes,
    )
    if not spec.as_json:
        print(f"{job.id}\t{job.log_path}", flush=True)
    outcome = await supervise_async(
        process, job, store, cap=spec.cap, log_max_bytes=spec.log_max_bytes
    )
    if spec.as_json:
        print(_json_report(store, job.id, outcome), flush=True)
    return _exit_code(outcome, process.returncode)


def _exit_code(outcome: str, rc: int | None) -> int:
    """The code `tau-job` exits with, matching how the job ended."""
    if outcome == "timeout":
        return 124
    if rc is None:
        return 1
    return rc if rc >= 0 else 128 + abs(rc)


def _json_report(store: JobStore, job_id: str, outcome: str) -> str:
    """Render the manifest and the finished marker as one JSON object."""
    job = store.get(job_id)
    manifest: object = {}
    done: object = {}
    if job is not None:
        manifest = _read_json(job.dir / MANIFEST_NAME)
        done = _read_json(job.dir / DONE_NAME)
    return json.dumps({"job": manifest, "finished": done, "outcome": outcome})


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}


def _store() -> JobStore:
    """The registry `main` reads, which is `jobs_home()`.

    `paths.jobs_home` is the one place `TAU_JOBS_DIR` is read: a store takes
    its root as an argument, so pointing the variable at a temporary directory
    moves the CLI, the extension's watcher, and a test together. That seam is
    what keeps `main(argv) -> int` free of a required flag: a command line
    that needed `--root` could not be the default shape.
    """
    return JobStore(root=jobs_home())


@dataclass
class _Spec:
    """The parsed `tau-job` command line."""

    label: str = ""
    argv: list[str] = field(default_factory=list)
    cwd: str = "."
    cap: float | None = None
    env: dict[str, str] | None = None
    log_max_bytes: int = 0
    detach: bool = False
    as_json: bool = False


# Options that stand alone, mapped to the attribute they set.
_FLAGS = {"--detach": "detach", "--json": "as_json"}


def _parse_args(raw: list[str]) -> _Spec:
    """Parse the command line, raising `UsageError` for any mistake.

    Hand-written because argv after `--` belongs to the job and must not be
    touched: argparse would raise its own errors and exit the process rather
    than return 2, and an absent `--` is our condition, not its parsing.
    """
    spec = _Spec()
    label = ""
    index = 0
    while index < len(raw):
        option = raw[index]
        if option == "--":
            spec.argv = list(raw[index + 1 :])
            break
        if option in _FLAGS:
            setattr(spec, _FLAGS[option], True)
            index += 1
            continue
        value, index = _option_value(raw, index)
        if option == "--label":
            label = value
        elif option == "--cap":
            spec.cap = _positive_float(value, "--cap")
        elif option == "--cwd":
            spec.cwd = value
        elif option == "--env":
            key, sep, val = value.partition("=")
            if not sep or not key:
                raise UsageError("--env wants K=V")
            spec.env = spec.env if spec.env is not None else {}
            spec.env[key] = val
        elif option == "--log-max-bytes":
            spec.log_max_bytes = _non_negative_int(value, "--log-max-bytes")
        else:
            raise UsageError(f"unknown option: {option}")
    if not spec.argv:
        raise UsageError("usage: tau-job [options] -- command [args...]")
    spec.label = label or _default_label(spec.argv)
    return spec


def _option_value(raw: list[str], index: int) -> tuple[str, int]:
    """Return the value following the option at `index`, and the next index.

    `--` is never an option's value, even in the position where one belongs:
    it opens the job's argv, and eating it here would drop the separator and
    swallow the command. So `--cap -- /bin/true` is a `--cap` with no value
    rather than a silently misparsed job.
    """
    if index + 1 >= len(raw) or raw[index + 1] == "--":
        raise UsageError(f"option {raw[index]} needs a value")
    return raw[index + 1], index + 2


def _positive_float(text: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise UsageError(f"{name} must be a number of seconds") from None
    if value <= 0:
        raise UsageError(f"{name} must be greater than zero")
    return value


def _non_negative_int(text: str, name: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise UsageError(f"{name} must be a whole number of bytes") from None
    if value < 0:
        raise UsageError(f"{name} must not be negative")
    return value


def _default_label(argv: list[str]) -> str:
    """Name a job after its command when `--label` was not given.

    The basename plus its first argument is what a row can read at a glance;
    sixty characters is what a strip row has room for.
    """
    return f"{os.path.basename(argv[0])} {' '.join(argv[1:2])}".strip()[:60]


if __name__ == "__main__":
    raise SystemExit(main())
