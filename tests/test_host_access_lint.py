"""Where the source may still reach the host: processes, and a frontend's files.

Two rules from the disaggregation design (dev-notes/design/disaggregation.md,
section 10.1 and the tests of P0a):

- Only `tau_exec`, the two modules of `tau_coding` that work on the host's own
  installation, and the two that open the user's browser to sign in, start
  processes or look programs up on `PATH`.
- The frontend reads the session's files through its workspace. What still
  reads the host is listed here, each entry with the row it waits for, so that
  the list shrinks as those rows are converted.

The frontend is every module directly in `tau_coding/tui`: the modules section
10.1 names, and the helpers beside them (`state.py`, `config.py` and the rest),
so that a module added later is checked without being listed. The `themes`
package below it is left out. It reads the packaged themes and the directories
its caller names, and it is the call from the frontend that is listed here
(row 30).

Both checks read the syntax tree and follow imports and their aliases. They do
not follow a value: `getattr(os, "system")`, or a function kept in a variable
and called later, gets past them. Without types, a method is known by its name
alone, whatever it is a method of, so three guesses are made, each pinned by a
test below:

- a receiver named `workspace`, and anything of `tau_exec`, is the session's
  workspace, whose `stat`, `glob` and the like are not the host's;
- `is_dir` and `is_file` are also plain fields of the listing records, so they
  count when called or when handed to something that will call them;
- `replace` is a path's when called with one argument, and a string's or a
  dataclass's otherwise.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

#: Modules of `tau_coding` that may run processes on the host: they run `uv`
#: and `git` on the host's own installation, or open the user's browser.
#: `tau_exec` may throughout.
HOST_PROCESS_MODULES = frozenset(
    {
        "tau_coding/updater.py",
        "tau_coding/extension_installer.py",
        # Signing in opens the user's browser, which is the frontend's to open:
        # the browser is on the machine the user sits at, wherever the
        # workspace is.
        "tau_coding/oauth.py",
        "tau_coding/oauth_anthropic.py",
    }
)

FRONTEND_PACKAGE = "tau_coding/tui"

ROW_25 = "row 25: reads a host directory for a caller that has no workspace"
ROW_26 = "row 26: host check kept; a split placement copies the file in (P2b)"
ROW_28 = "row 28, P2b: the sidebar editor's atomic save"
ROW_29 = "row 29, P2b: the template editor"
ROW_30 = "row 30, P2b: project themes"
ROW_31 = "row 31, P2a: `cwd` as a place and a label, resolved on the host"
#: Not a row of 10.1: these are not the session's files.
OWN_SETTINGS = "no row: the user's TUI settings under the Tau home, on the frontend's machine"

#: Every function of a frontend module that touches the host's filesystem, and
#: the row of section 10.1 that will take it away.
HOST_FILE_USES = {
    ("tau_coding/tui/autocomplete.py", "HostFiles.tree"): ROW_25,
    ("tau_coding/tui/autocomplete.py", "HostFiles.children"): ROW_25,
    ("tau_coding/tui/autocomplete.py", "_iter_file_reference_paths"): ROW_25,
    ("tau_coding/tui/file_drop.py", "_token_to_path"): ROW_26,
    ("tau_coding/tui/app.py", "_read_sidebar_file"): ROW_28,
    ("tau_coding/tui/app.py", "_atomic_write_sidebar_file"): ROW_28,
    ("tau_coding/tui/app.py", "TauTuiApp._handle_prompt_template_picker_result"): ROW_29,
    ("tau_coding/tui/app.py", "TauTuiApp._save_prompt_template_edit"): ROW_29,
    ("tau_coding/tui/app.py", "TauTuiApp._reload_session_themes"): ROW_30,
    ("tau_coding/tui/app.py", "run_tui_app"): ROW_30,
    ("tau_coding/tui/app.py", "SessionPickerScreen.__init__"): ROW_31,
    ("tau_coding/tui/app.py", "SessionPickerScreen._group_records_by_project"): ROW_31,
    ("tau_coding/tui/app.py", "SessionPickerScreen._remove_records"): ROW_31,
    ("tau_coding/tui/app.py", "SessionPickerScreen._restore_records"): ROW_31,
    ("tau_coding/tui/app.py", "TauTuiApp._resume_session"): ROW_31,
    ("tau_coding/tui/app.py", "_session_records"): ROW_31,
    ("tau_coding/tui/app.py", "_local_session_records"): ROW_31,
    ("tau_coding/tui/widgets.py", "_context_file_label"): ROW_31,
    # The transcript shortens a tool's path against `cwd`, and names a read of
    # a skill's file by the skill, by resolving both on the host.
    ("tau_coding/tui/state.py", "_display_tool_path"): ROW_31,
    ("tau_coding/tui/state.py", "_resolved_cwd"): ROW_31,
    ("tau_coding/tui/state.py", "_normalized_path"): ROW_31,
    ("tau_coding/tui/config.py", "load_tui_settings"): OWN_SETTINGS,
    ("tau_coding/tui/config.py", "save_tui_settings"): OWN_SETTINGS,
}

_PROCESS_MODULES = frozenset(
    {"subprocess", "asyncio.subprocess", "multiprocessing", "pty", "webbrowser"}
)
_PROCESS_FUNCTIONS = frozenset(
    {
        "anyio.open_process",
        "anyio.run_process",
        "os.fork",
        "os.forkpty",
        "os.popen",
        "os.startfile",
        "os.system",
        "shutil.which",
    }
)
_PROCESS_PREFIXES = ("asyncio.create_subprocess_", "os.exec", "os.posix_spawn", "os.spawn")

_PATH_METHODS = frozenset(
    {
        "chmod",
        "exists",
        "glob",
        "hardlink_to",
        "is_dir",
        "is_file",
        "is_symlink",
        "iterdir",
        "lstat",
        "mkdir",
        "open",
        "read_bytes",
        "read_text",
        "readlink",
        "rename",
        "resolve",
        "rglob",
        "rmdir",
        "samefile",
        "stat",
        "symlink_to",
        "touch",
        "unlink",
        "walk",
        "write_bytes",
        "write_text",
    }
)
#: Path methods that are also plain fields of `FileEntry` and its like.
_FIELD_NAMES = frozenset({"is_dir", "is_file"})
#: Functions that call what they are handed.
_CALLERS = frozenset(
    {"partial", "run_in_executor", "run_sync", "start_soon", "submit", "to_thread"}
)
_OS_FILE_FUNCTIONS = frozenset(
    {
        "access",
        "chmod",
        "chown",
        "close",
        "fdopen",
        "fstat",
        "fsync",
        "link",
        "listdir",
        "lstat",
        "makedirs",
        "mkdir",
        "open",
        "readlink",
        "remove",
        "removedirs",
        "rename",
        "renames",
        "replace",
        "rmdir",
        "scandir",
        "stat",
        "symlink",
        "truncate",
        "unlink",
        "utime",
        "walk",
    }
)
_OS_PATH_FILE_FUNCTIONS = frozenset(
    {
        "exists",
        "getatime",
        "getctime",
        "getmtime",
        "getsize",
        "isdir",
        "isfile",
        "islink",
        "ismount",
        "lexists",
        "realpath",
        "samefile",
    }
)
_FILE_MODULES = frozenset({"glob", "shutil", "tempfile"})
#: Modules whose functions act on a workspace, so that a `stat` or a `glob` of
#: theirs is not the host's.
_WORKSPACE_MODULES = frozenset({"tau_exec"})
_FILE_FUNCTIONS = frozenset(
    {"codecs.open", "io.open", "open", "tau_coding.tui.themes.load_custom_tui_themes"}
)


def _sources(package: str) -> list[Path]:
    return sorted((SRC / package).rglob("*.py"))


def _name(path: Path) -> str:
    return path.relative_to(SRC).as_posix()


def _imports(tree: ast.AST) -> dict[str, str]:
    """Return what each imported name stands for, as a dotted name."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None:
                    # `import a.b` binds `a`.
                    top = alias.name.split(".")[0]
                    names[top] = top
                else:
                    names[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _origin(node: ast.AST, imports: dict[str, str]) -> str | None:
    """Return the dotted name an expression reaches through an import, if it does."""
    if isinstance(node, ast.Name):
        return imports.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _origin(node.value, imports)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _is_process_name(name: str) -> bool:
    return (
        any(name == module or name.startswith(f"{module}.") for module in _PROCESS_MODULES)
        or name in _PROCESS_FUNCTIONS
        or name.startswith(_PROCESS_PREFIXES)
    )


def _starts_processes(tree: ast.AST) -> bool:
    """Whether a module imports or names anything that starts a process."""
    imports = _imports(tree)
    if any(_is_process_name(origin) for origin in imports.values()):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            # `import asyncio.subprocess` binds only `asyncio`.
            if any(_is_process_name(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.Attribute):
            origin = _origin(node, imports)
            if origin is not None and _is_process_name(origin):
                return True
    return False


def _is_file_name(name: str) -> bool:
    module, _, attribute = name.rpartition(".")
    return (
        name in _FILE_FUNCTIONS
        or name.split(".")[0] in _FILE_MODULES
        or (module == "os" and attribute in _OS_FILE_FUNCTIONS)
        or (module == "os.path" and attribute in _OS_PATH_FILE_FUNCTIONS)
    )


def _is_workspace(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    else:
        return False
    return name.lstrip("_") == "workspace" or name.endswith("_workspace")


def _called_name(call: ast.Call) -> str:
    function = call.func
    if isinstance(function, ast.Name):
        return function.id
    return function.attr if isinstance(function, ast.Attribute) else ""


def _host_file_references(tree: ast.AST) -> set[ast.AST]:
    """Return the names and attributes that reach the host's filesystem.

    A reference counts whether or not it is called there: a function handed to
    `asyncio.to_thread` reads the host as surely as one called in place.
    """
    imports = _imports(tree)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            # The builtin `open`, or a name imported from a module of files.
            origin = imports.get(node.id, "open" if node.id == "open" else "")
            if isinstance(node.ctx, ast.Load) and _is_file_name(origin):
                found.add(node)
            continue
        if not isinstance(node, ast.Attribute):
            continue
        origin = _origin(node, imports)
        if origin is not None:
            # Something of an imported module: known by its full name.
            if _is_file_name(origin):
                found.add(node)
                continue
            if origin.split(".")[0] in _WORKSPACE_MODULES:
                continue
        # A method of some object, known by its name alone. The object may be
        # one an import brought in: `Path.read_text(path)`, or a path that
        # another module keeps.
        parent = parents.get(node)
        called = isinstance(parent, ast.Call) and parent.func is node
        if node.attr == "replace":
            with_one_argument = (
                isinstance(parent, ast.Call) and len(parent.args) == 1 and not parent.keywords
            )
            if not called or with_one_argument:
                found.add(node)
        elif node.attr not in _PATH_METHODS or _is_workspace(node.value):
            continue
        elif node.attr in _FIELD_NAMES:
            handed_over = isinstance(parent, ast.Call) and _called_name(parent) in _CALLERS
            if called or handed_over:
                found.add(node)
        else:
            found.add(node)
    return found


def _host_file_functions(tree: ast.Module) -> set[str]:
    """Return the qualified names of the functions that touch the host's files."""
    references = _host_file_references(tree)
    found: set[str] = set()

    def visit(node: ast.AST, scope: tuple[str, ...], function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, (*scope, child.name), function)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                # A function nested in another counts as part of the outer one.
                visit(child, scope, function or ".".join((*scope, child.name)))
            else:
                if child in references:
                    found.add(function or "<module>")
                visit(child, scope, function)

    visit(tree, (), None)
    return found


def _touches_host_files(source: str) -> bool:
    return bool(_host_file_references(ast.parse(source)))


def test_only_the_executor_and_host_side_modules_start_processes() -> None:
    found = {
        _name(path)
        for package in ("tau_ai", "tau_agent", "tau_coding")
        for path in _sources(package)
        if _starts_processes(ast.parse(path.read_text(encoding="utf-8")))
    }

    # A module found and not listed starts a process outside the executor: run
    # it through the workspace. A module listed and not found no longer does:
    # delete it from the list.
    assert found == HOST_PROCESS_MODULES


@pytest.mark.parametrize(
    "source",
    [
        "import subprocess",
        "import subprocess as sp",
        "from subprocess import run",
        "from shutil import which",
        "import shutil\nshutil.which('git')",
        "import shutil as sh\nsh.which('git')",
        "from asyncio import create_subprocess_exec",
        "from asyncio import subprocess",
        "import asyncio.subprocess",
        "import asyncio\nasyncio.create_subprocess_shell('ls')",
        "import asyncio as aio\naio.subprocess.PIPE",
        "import os\nos.system('ls')",
        "import os\nos.popen('ls')",
        "import os\nos.spawnv(os.P_WAIT, 'ls', ['ls'])",
        "import os\nos.execv('ls', ['ls'])",
        "import os\nos.posix_spawn('ls', ['ls'], {})",
        "import os as _os\n_os.system('ls')",
        "from os import system",
        "from os import execvp as go",
        "import os\nrun = os.system",
        "import anyio\nanyio.run_process(['ls'])",
        "import anyio\nanyio.open_process(['ls'])",
        "from anyio import run_process",
        "import pty",
        "from pty import spawn",
        "import multiprocessing",
        "import webbrowser\nwebbrowser.open('https://example.com')",
        "from webbrowser import open as show",
    ],
)
def test_the_lint_sees_each_way_of_starting_a_process(source: str) -> None:
    assert _starts_processes(ast.parse(source))


@pytest.mark.parametrize(
    "source",
    [
        "import shutil\nshutil.rmtree('x')",
        "import os\nos.kill(1, 15)",
        "import os\nos.environ['PATH']",
        "import asyncio\nasyncio.sleep(1)",
        "import anyio\nanyio.sleep(1)",
        "def f(workspace, spec):\n    return workspace.exec(spec, None)",
    ],
)
def test_the_lint_passes_what_starts_no_process(source: str) -> None:
    assert not _starts_processes(ast.parse(source))


def test_frontend_modules_touch_host_files_only_where_a_row_is_still_open() -> None:
    found = {
        (_name(path), function)
        for path in sorted((SRC / FRONTEND_PACKAGE).glob("*.py"))
        for function in _host_file_functions(ast.parse(path.read_text(encoding="utf-8")))
    }

    # An entry found and not listed is a new host read: take it through the
    # workspace. An entry listed and not found has been converted: delete it.
    assert found == set(HOST_FILE_USES)


@pytest.mark.parametrize(
    "source",
    [
        "open('x')",
        "read = open",
        "import io\nio.open('x')",
        "path.open()",
        "path.stat()",
        "path.lstat()",
        "path.glob('*.py')",
        "path.rglob('*.py')",
        "path.touch()",
        "path.rename(other)",
        "path.replace(other)",
        "path.read_text()",
        "path.write_bytes(b'')",
        "path.exists()",
        "path.is_dir()",
        "path.is_file()",
        "path.iterdir()",
        "path.resolve()",
        "self.path.parent.mkdir(parents=True)",
        "import os\nos.listdir('.')",
        "import os\nos.stat('x')",
        "import os\nos.path.isfile('x')",
        "import os\nos.path.getmtime('x')",
        "import os.path\nos.path.exists('x')",
        "from os import path\npath.isdir('x')",
        "from os.path import getsize\ngetsize('x')",
        "from os import listdir\nlistdir('.')",
        "from os import listdir as ls\nls('.')",
        "import os as _os\n_os.listdir('.')",
        "import glob\nglob.glob('*')",
        "from glob import iglob\niglob('*')",
        "import shutil\nshutil.copy('a', 'b')",
        "import tempfile\ntempfile.mkstemp()",
        # Not called where they are named, and still the host's.
        "import asyncio\nasyncio.to_thread(path.read_text)",
        "import asyncio\nasyncio.to_thread(path.is_dir)",
        "import asyncio, os\nasyncio.to_thread(os.listdir, cwd)",
        "from asyncio import to_thread\nfrom os import listdir\nto_thread(listdir, cwd)",
        "read = path.read_bytes",
        "swap = path.replace",
        # A method reached through an import rather than through a value.
        "from pathlib import Path\nPath.read_text(path)",
        "import pathlib\npathlib.Path.exists(path)",
        "from pathlib import Path\nPath('x').read_text()",
        "from tau_coding.paths import SETTINGS\nSETTINGS.read_text()",
        "import tau_coding.paths as places\nplaces.SETTINGS.parent.is_dir()",
        "for found in path.walk():\n    pass",
        "from pathlib import Path\nPath.walk(path)",
    ],
)
def test_the_lint_sees_each_way_of_touching_host_files(source: str) -> None:
    assert _touches_host_files(source)


@pytest.mark.parametrize(
    "source",
    [
        "async def f(workspace):\n    return await workspace.stat('x')",
        "async def f(self):\n    return await self._workspace.glob('*.py')",
        "async def f(self):\n    return await self.session.workspace.read_file('x')",
        "text.replace('a', 'b')",
        "moment.replace(tzinfo=None)",
        "from dataclasses import replace\nreplace(config, cwd=cwd)",
        "if entry.is_dir:\n    pass",
        "FileEntry(entry.name, entry.is_dir)",
        "import os\nos.kill(1, 15)",
        "import os\nos.path.join('a', 'b')",
        "import os\nos.getcwd()",
        "open = 1",
        "from tau_exec import run\nrun.stat",
        "import tau_exec\ntau_exec.testing.FakeWorkspace.glob",
        "import json\njson.loads('1')",
    ],
)
def test_the_lint_passes_what_is_not_the_hosts_files(source: str) -> None:
    assert not _touches_host_files(source)


def test_the_lint_names_the_function_that_touches_host_files() -> None:
    tree = ast.parse(
        "import os\n"
        "class A:\n"
        "    def read(self, path):\n"
        "        return path.read_text()\n"
        "    async def ask(self, workspace):\n"
        "        return await workspace.read_file('x')\n"
        "def swap(a, b):\n"
        "    def inner():\n"
        "        os.replace(a, b)\n"
        "    inner()\n"
        "MARK = os.path.exists('x')\n"
    )

    assert _host_file_functions(tree) == {"A.read", "swap", "<module>"}
