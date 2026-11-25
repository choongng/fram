"""Git worktrees for `LocalWorkspace.fork`.

A fork of kind ``"worktree"`` is a detached `git worktree` of the repository
that holds the workspace root. When it is concluded, whatever is uncommitted is
committed and the commits are left on a ``tau-agent-<label>`` branch of that
repository; a worktree in which nothing changed is removed without a trace.

Everything here blocks, so `LocalWorkspace` calls it on a worker thread.
"""

from __future__ import annotations

import functools
import os
import secrets
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tau_exec.workspace import ForkNotSavedError, ForkResult, WsPath, check_fork_label

GIT_TIMEOUT_SECONDS = 5
WORKTREE_ADD_TIMEOUT_SECONDS = 30


@dataclass(frozen=True, slots=True)
class Worktree:
    """A detached worktree made for one fork."""

    path: Path
    branch: str
    """The branch its changes are saved on, when that name is free."""
    base_sha: str
    work_path: Path
    """The directory in the worktree that matches the forked workspace's root."""
    repo: Path


def create_worktree(root: Path, label: str) -> Worktree | None:
    """Make a detached worktree of the repository holding `root`, or ``None``.

    ``None`` when `root` is not in a repository, the repository has no commit
    yet, or `git worktree add` fails. A `root` that the commit does not have
    is made in the worktree, empty, so the fork has a root to work in. Raises
    `ValueError` for a label that cannot be part of a branch name, before
    anything is made.
    """
    check_fork_label(label)
    inside = _git(["rev-parse", "--is-inside-work-tree"], root)
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        return None
    head = _git(["rev-parse", "HEAD"], root)
    if head is None or head.returncode != 0:
        return None
    toplevel = _git(["rev-parse", "--show-toplevel"], root)
    if toplevel is None or toplevel.returncode != 0:
        return None
    repo = Path(toplevel.stdout.strip()).resolve()
    try:
        subdir = root.resolve().relative_to(repo)
    except ValueError:
        subdir = Path()
    path = Path(tempfile.gettempdir()) / f"tau-agent-{label}-{secrets.token_hex(4)}"
    added = _git(
        ["worktree", "add", "--detach", str(path), "HEAD"],
        root,
        timeout=WORKTREE_ADD_TIMEOUT_SECONDS,
    )
    if added is None or added.returncode != 0:
        return None
    worktree = Worktree(
        path=path,
        branch=f"tau-agent-{label}",
        base_sha=head.stdout.strip(),
        work_path=path / subdir if subdir.parts else path,
        repo=repo,
    )
    try:
        # A root that is not in the commit, a directory nothing in which has
        # been committed yet, is not in the worktree either.
        worktree.work_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        remove_worktree(worktree)
        return None
    return worktree


def conclude_worktree(worktree: Worktree, description: str) -> ForkResult:
    """Commit what is uncommitted, keep the commits on a branch, remove the worktree.

    Raises `ForkNotSavedError` when git fails part way. The worktree is then
    left where it is, with the work in it.
    """
    if not worktree.path.exists():
        return ForkResult(has_changes=False)
    status = _git(["status", "--porcelain"], worktree.path)
    if status is None or status.returncode != 0:
        raise _not_saved(worktree, "git status", status)
    if status.stdout.strip():
        for step in (
            ["add", "-A"],
            ["commit", "--no-verify", "-m", f"tau-agent: {description[:200]}"],
        ):
            done = _git(step, worktree.path, timeout=WORKTREE_ADD_TIMEOUT_SECONDS)
            if done is None or done.returncode != 0:
                raise _not_saved(worktree, f"git {step[0]}", done)
    head = _git(["rev-parse", "HEAD"], worktree.path)
    if head is None or head.returncode != 0:
        raise _not_saved(worktree, "git rev-parse", head)
    if head.stdout.strip() == worktree.base_sha:
        remove_worktree(worktree)
        return ForkResult(has_changes=False)
    branch = worktree.branch
    created = _git(["branch", branch], worktree.path)
    if created is None or created.returncode != 0:
        # The name is taken, by an earlier fork with this label.
        branch = f"{worktree.branch}-{int(time.time() * 1000)}"
        created = _git(["branch", branch], worktree.path)
        if created is None or created.returncode != 0:
            raise _not_saved(worktree, "git branch", created)
    remove_worktree(worktree)
    return ForkResult(has_changes=True, ref=branch)


def _not_saved(
    worktree: Worktree, step: str, done: subprocess.CompletedProcess[str] | None
) -> ForkNotSavedError:
    said = "it did not run, or timed out" if done is None else done.stderr.strip()[-500:]
    return ForkNotSavedError(
        f"{step} failed in the worktree at {worktree.path}, which is left as it is"
        f" with the work in it ({said or 'git said nothing'})",
        kept_at=WsPath(str(worktree.path)),
    )


def remove_worktree(worktree: Worktree) -> None:
    """Remove a worktree and what is in it, committed to a branch or not."""
    removed = _git(
        ["worktree", "remove", "--force", str(worktree.path)],
        worktree.repo,
        timeout=WORKTREE_ADD_TIMEOUT_SECONDS,
    )
    if removed is None or removed.returncode != 0:
        prune_worktrees(worktree.repo)


def prune_worktrees(repo: Path) -> None:
    """Have git forget the worktrees whose directories are gone. Best-effort."""
    _git(["worktree", "prune"], repo)


def _git(
    args: list[str], cwd: Path, timeout: int = GIT_TIMEOUT_SECONDS
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=git_environment(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def git_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a git command of this package runs with.

    Git reads where the repository, its work tree and its index are from
    `GIT_DIR` and its like before it looks at the directory it runs in. A
    process started by a git hook or `git rebase -x` has them set, and a
    worktree command run with them would act on that repository. So the
    variables that say where a repository is are not passed on. They are the
    ones git itself drops when it goes from one repository to another
    (`git rev-parse --local-env-vars`), less the two that carry configuration.
    Everything else is the user's and stays: who commits, and which
    configuration files are read.
    """
    source = os.environ if environ is None else environ
    dropped = _variables_of_a_place()
    return {name: value for name, value in source.items() if name not in dropped}


@functools.cache
def _variables_of_a_place() -> frozenset[str]:
    """The variables that tie a git command to one repository.

    Asked of the git that is installed, once, since the list grows with git.
    The copy below is what git 2.47 answers, for when it cannot be asked.
    """
    names: list[str] = []
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--local-env-vars"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        pass
    else:
        if done.returncode == 0:
            names = done.stdout.split()
    return frozenset(names or _LOCAL_VARIABLES) - _CONFIGURATION


_LOCAL_VARIABLES = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)

# Git lists these as local because `git -c` settings are meant for one
# repository. They are how an identity given as `GIT_CONFIG_COUNT`, or with
# `git -c user.name=...`, reaches a commit, so they are passed on.
_CONFIGURATION = frozenset({"GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"})


__all__ = [
    "Worktree",
    "conclude_worktree",
    "create_worktree",
    "git_environment",
    "prune_worktrees",
    "remove_worktree",
]
