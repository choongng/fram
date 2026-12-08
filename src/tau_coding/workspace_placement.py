"""Where a session's workspace runs, how the session index records it, and its key.

A session that makes its own workspace puts it, and the executor over it, in
this process (`in_process`), in a `tau-exec` daemon of its own
(`local_process`), or in a `tau-exec` daemon in a container under gVisor
(`sandbox`, see `tau_coding.sandbox`). The `--workspace` option chooses, and
the ``workspacePlacement`` setting gives the default.

The session index records each session's workspace as a `WorkspaceDescriptor`:
where it ran and its root. The session's `cwd` in the index is its label,
taken from the descriptor's root, the name the user knows the session's
project by.

Persisted jobs
--------------

A job a session persists is reclaimed by a token. A daemon signs the tokens it
hands out, and reclaims only a token signed with its own key. Each daemon a
session starts is given the same key, kept in the Tau home, so a job persisted
under one Tau run can be reclaimed under the next, as it can in-process. A
daemon in a sandbox is given a key derived from it for that project alone
(`tau_coding.sandbox.workspace_token_key`), never the key itself.
"""

from __future__ import annotations

import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

WorkspacePlacement = Literal["in_process", "local_process", "sandbox"]
"""Where a session that makes its own workspace puts it and the executor over it."""

WORKSPACE_PLACEMENTS: tuple[WorkspacePlacement, ...] = ("in_process", "local_process", "sandbox")

TOKEN_KEY_BYTES = 32

_SPELLINGS: dict[str, WorkspacePlacement] = {
    "in-process": "in_process",
    "local-process": "local_process",
    "sandbox": "sandbox",
}


def parse_workspace_placement(value: str) -> WorkspacePlacement:
    """Return the placement `value` names: ``in-process``, ``local-process`` or ``sandbox``.

    The option and the setting spell it with a hyphen; the underscore spelling
    is taken too.
    """
    spelled = value.strip().lower().replace("_", "-")
    try:
        return _SPELLINGS[spelled]
    except KeyError:
        raise ValueError(
            f"Unknown workspace placement: {value}. Use in-process, local-process or sandbox."
        ) from None


@dataclass(frozen=True, slots=True)
class WorkspaceDescriptor:
    """The workspace a session ran in, as the session index records it."""

    placement: WorkspacePlacement
    root: str
    """The workspace's root, as the workspace names it."""

    @property
    def label(self) -> str:
        """The name the session is known by: its workspace's root."""
        return self.root

    def to_json(self) -> dict[str, str]:
        return {"placement": self.placement, "root": self.root}

    @classmethod
    def from_json(cls, data: Any) -> WorkspaceDescriptor | None:
        """Return the descriptor `data` holds, or None for one this Tau does not know."""
        if not isinstance(data, dict):
            return None
        placement = data.get("placement")
        root = data.get("root")
        if placement not in WORKSPACE_PLACEMENTS or not isinstance(root, str) or not root:
            return None
        return cls(placement=placement, root=root)


def executor_token_key(path: Path) -> tuple[bytes, str | None]:
    """Return the key every daemon signs persisted jobs' tokens with, made once.

    The key is a regular file only this user can read. One that cannot be
    read or made, or that is not such a file, is no reason to keep a session
    from starting: a key of this run's own is returned then, so a job
    persisted in it is reclaimed only in it, together with a note that says
    why, for the session to show. A symbolic link is refused rather than
    followed, and so is a key others could read: it signs the tokens that
    let a session take over a job.
    """
    for _ in range(2):
        try:
            return _read_token_key(path), None
        except FileNotFoundError:
            pass
        except _UnusableKey as problem:
            return _runs_own_key(path, str(problem))
        except OSError as error:
            return _runs_own_key(path, f"it could not be read: {error}")
        key = secrets.token_bytes(TOKEN_KEY_BYTES)
        # Written whole beside it, then linked into place, so that a session
        # starting at the same moment never reads half a key.
        staged = path.with_name(f".{path.name}.{secrets.token_hex(8)}")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                file.write(key)
            os.link(staged, path)
        except FileExistsError:
            # Another session made it first; theirs is the key, read again.
            continue
        except OSError as error:
            return _runs_own_key(path, f"it could not be made: {error}")
        finally:
            staged.unlink(missing_ok=True)
        return key, None
    return _runs_own_key(path, "it was made and gone again while it was read")


class _UnusableKey(Exception):
    """The key file is there, and is not one to sign with."""


def _read_token_key(path: Path) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as error:
        if path.is_symlink():
            raise _UnusableKey("it is a symbolic link") from error
        raise
    with os.fdopen(descriptor, "rb") as file:
        status = os.fstat(file.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise _UnusableKey("it is not a regular file")
        if status.st_uid != os.getuid():
            raise _UnusableKey("it belongs to another user")
        if stat.S_IMODE(status.st_mode) & 0o077:
            raise _UnusableKey(
                f"others can read it (mode {stat.S_IMODE(status.st_mode):o}; make it 600)"
            )
        key = file.read(TOKEN_KEY_BYTES + 1)
    if len(key) != TOKEN_KEY_BYTES:
        raise _UnusableKey(f"it is {len(key)} bytes long, not {TOKEN_KEY_BYTES}")
    return key


def _runs_own_key(path: Path, why: str) -> tuple[bytes, str]:
    return secrets.token_bytes(TOKEN_KEY_BYTES), (
        f"the executor's key {path} is not used, because {why}; this run signs "
        "with a key of its own, so a job it keeps running is not reclaimed by another"
    )


__all__ = [
    "WORKSPACE_PLACEMENTS",
    "WorkspaceDescriptor",
    "WorkspacePlacement",
    "executor_token_key",
    "parse_workspace_placement",
]
