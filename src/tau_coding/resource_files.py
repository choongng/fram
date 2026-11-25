"""Reading resource files from the host or from a session's workspace.

Tau's resources (skills, prompt templates, context files, system-prompt files)
live in two places. The user's own are under the Tau home, on the machine the
loop runs on. A project's are in its workspace, which may be another machine.
A `ResourceReader` is the little a loader needs from either, so that one loader
serves both.

`HostReader` never waits for anything, which is what lets the synchronous
loaders in this package drive the same code with `run_host`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Protocol

from tau_exec import FileStat, Workspace, WorkspaceInfo

#: How much of one resource file a batched read asks a workspace for. A file
#: longer than this is fetched whole with a read of its own.
RESOURCE_READ_BYTES = 256 * 1024

type ResourceOrigin = Literal["host", "workspace"]
"""Where a resource's file is: on the machine the loop runs on, or in the workspace.

It is what tells an editor how to read and save the file. A path alone does
not: a project's path and one of the host can be spelt the same.
"""

type ReadText = str | None | Exception
"""A file's text, ``None`` when no file is there, or why it could not be read."""


@dataclass(frozen=True, slots=True)
class ResourceEntry:
    """One entry of a resource directory, with a link taken as what it leads to."""

    name: str
    is_dir: bool
    is_file: bool
    is_link: bool = False
    """Whether the entry is itself a link, wherever it leads or fails to lead."""


class ResourceReader(Protocol):
    """Read access to resource files in one place."""

    namespace: str
    """Names the filesystem read: two readers with one name see the same files."""

    origin: ResourceOrigin
    """What a resource read here is marked with, so that it is saved here too."""

    def path(self, path: str | PurePath) -> PurePath:
        """Return `path` as a path of the machine this reader reads."""
        ...

    async def list_dir(self, directory: PurePath) -> tuple[ResourceEntry, ...] | None:
        """List a directory by name, or return ``None`` when it is not one.

        A directory that is there and cannot be listed raises `OSError`.
        """
        ...

    async def read_texts(self, paths: Sequence[PurePath]) -> list[ReadText]:
        """Read several UTF-8 files, one result per path, in order."""
        ...

    async def exists(self, paths: Sequence[PurePath]) -> list[bool]:
        """Say which of `paths` are there, whether as files or directories."""
        ...

    resolves_links: bool
    """Whether `identity` follows links, so that it alone tells files apart."""

    def identity(self, path: PurePath) -> str:
        """Return a name for `path` that two spellings of one file may share."""
        ...


@dataclass(frozen=True, slots=True)
class ResourceDir:
    """A directory of resources and the reader that reaches it."""

    reader: ResourceReader
    path: PurePath

    @property
    def key(self) -> tuple[str, str]:
        """What tells this directory from another: its place and its path."""
        return (self.reader.namespace, self.reader.identity(self.path))


class HostReader:
    """Reads files of the machine the loop runs on. Its methods never wait."""

    namespace = "host"
    origin: ResourceOrigin = "host"
    resolves_links = True

    def path(self, path: str | PurePath) -> Path:
        return Path(path).expanduser()

    async def list_dir(self, directory: PurePath) -> tuple[ResourceEntry, ...] | None:
        host_dir = Path(directory)
        if not host_dir.is_dir():
            return None
        return tuple(
            ResourceEntry(
                name=entry.name,
                is_dir=entry.is_dir(),
                is_file=entry.is_file(),
                is_link=entry.is_symlink(),
            )
            for entry in sorted(host_dir.iterdir(), key=lambda item: item.name)
        )

    async def read_texts(self, paths: Sequence[PurePath]) -> list[ReadText]:
        return [_read_host_text(Path(path)) for path in paths]

    async def exists(self, paths: Sequence[PurePath]) -> list[bool]:
        return [Path(path).exists() for path in paths]

    def identity(self, path: PurePath) -> str:
        try:
            return str(Path(path).resolve())
        except OSError:
            return str(path)


_HOST = HostReader()


def _read_host_text(path: Path) -> ReadText:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, UnicodeError) as error:
        return error


class WorkspaceReader:
    """Reads files of a session's workspace, through the workspace."""

    origin: ResourceOrigin = "workspace"

    def __init__(self, workspace: Workspace, info: WorkspaceInfo) -> None:
        self._workspace = workspace
        self._windows = info.platform == "win32"
        # A workspace in this process, or in one beside it, sees the host's
        # files under the host's names, so the host can say where its links
        # lead, as it does for the user's own files. Anywhere else the same
        # name is another file, so its paths are never taken for the host's.
        shares_host_files = info.placement in ("in_process", "local_process")
        self.namespace = "host" if shares_host_files else f"workspace:{info.workspace_id}"
        self.resolves_links = shares_host_files

    def path(self, path: str | PurePath) -> PurePath:
        return PureWindowsPath(path) if self._windows else PurePosixPath(path)

    async def list_dir(self, directory: PurePath) -> tuple[ResourceEntry, ...] | None:
        try:
            listed = await self._workspace.list_dir(str(directory))
        except (FileNotFoundError, NotADirectoryError):
            return None
        # A listing does not follow links; a skill directory is often one.
        links = [entry for entry in listed if entry.kind == "symlink"]
        followed = await asyncio.gather(*(self._workspace.stat(entry.path) for entry in links))
        targets = dict(zip((entry.path for entry in links), followed, strict=True))
        entries: list[ResourceEntry] = []
        for entry in listed:
            target: FileStat | None = targets.get(entry.path, entry)
            entries.append(
                ResourceEntry(
                    name=self.path(entry.path).name,
                    is_dir=target is not None and target.kind == "dir",
                    is_file=target is not None and target.kind == "file",
                    is_link=entry.kind == "symlink",
                )
            )
        return tuple(sorted(entries, key=lambda item: item.name))

    async def read_texts(self, paths: Sequence[PurePath]) -> list[ReadText]:
        if not paths:
            return []
        chunks = await self._workspace.read_files(
            [str(path) for path in paths], max_bytes_each=RESOURCE_READ_BYTES
        )
        texts: list[ReadText] = []
        for path, chunk in zip(paths, chunks, strict=True):
            if chunk is not None and chunk.eof:
                texts.append(_decode(chunk.data))
            else:
                # Too long for the batch, or unreadable: ask again for the
                # whole file, or for the reason.
                texts.append(await self._read_whole(path))
        return texts

    async def exists(self, paths: Sequence[PurePath]) -> list[bool]:
        stats = await asyncio.gather(*(self._workspace.stat(str(path)) for path in paths))
        # `stat` follows links, so a link it reports is one that leads nowhere.
        return [stat is not None and stat.kind != "symlink" for stat in stats]

    def identity(self, path: PurePath) -> str:
        if self.resolves_links:
            return _HOST.identity(path)
        # A workspace elsewhere is not asked where its links lead.
        return str(path)

    async def _read_whole(self, path: PurePath) -> ReadText:
        try:
            chunk = await self._workspace.read_file(str(path))
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as error:
            return error
        return _decode(chunk.data)


def _decode(data: bytes) -> ReadText:
    try:
        # As `Path.read_text` does: any line ending is read as a newline.
        return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeError as error:
        return error


def run_host[T](work: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine that reads only through `HostReader`, with no event loop.

    Such a coroutine never waits, so it runs to its end on its first step. This
    is how the synchronous loaders share the code of the asynchronous ones.
    """
    try:
        work.send(None)
    except StopIteration as done:
        value: T = done.value
        return value
    work.close()
    raise RuntimeError("a host resource read waited for something")


def unique_dirs(directories: Sequence[ResourceDir]) -> list[ResourceDir]:
    """Drop every directory already named earlier in the list."""
    seen: set[tuple[str, str]] = set()
    unique: list[ResourceDir] = []
    for directory in directories:
        if directory.key in seen:
            continue
        seen.add(directory.key)
        unique.append(directory)
    return unique


__all__ = [
    "RESOURCE_READ_BYTES",
    "HostReader",
    "ReadText",
    "ResourceDir",
    "ResourceEntry",
    "ResourceReader",
    "WorkspaceReader",
    "run_host",
    "unique_dirs",
]
