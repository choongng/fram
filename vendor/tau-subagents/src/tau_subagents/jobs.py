"""The job registry, as the jobs tool and the watcher still name it.

The registry is the local workspace's now: see `tau_exec.local_job_store`.
What is here are its names under the ones this package used, and a `JobStore`
that finds the registry by itself, at `paths.jobs_home()`.
"""

from __future__ import annotations

from pathlib import Path

from tau_exec.local_job_store import DONE_NAME, LOG_NAME, MANIFEST_NAME, new_job_id
from tau_exec.local_job_store import JobRecord as Job
from tau_exec.local_job_store import JobStore as _RegistryAt

from .paths import jobs_home

__all__ = ["DONE_NAME", "LOG_NAME", "MANIFEST_NAME", "Job", "JobStore", "new_job_id"]


class JobStore(_RegistryAt):
    """The registry at `root`, or the one `paths.jobs_home()` names."""

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(root if root is not None else jobs_home())

    def list(self, *, limit: int = 50) -> list[Job]:  # noqa: A003
        return self.recent(limit=limit)
