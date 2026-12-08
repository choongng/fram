"""A persistent Python kernel for the `ipython` tool, and its client.

The tool does not import this file to run it: it writes the file into the
workspace's state directory and runs it there with a Python of the workspace,
so it keeps to the syntax of Python 3.8 (annotations are never evaluated). The
client modes use the standard library only; the kernel needs IPython 8 or
later. It has four modes, each given the directory its kernel keeps its
socket, lock, pid and Python files in (``--dir``):

``kernel``
    Serve cells on a Unix socket until idle for ``--idle`` seconds. One kernel
    runs per directory: a second one finds the lock taken and exits. It
    records its pid as soon as it holds the lock, and its Python
    (`sys.executable`), for the client modes to be run with.
    ``--escalate`` sets `ESCALATE_SECONDS`. Exits `NO_IPYTHON`, saying why,
    when its Python has no IPython it can use.
``run``
    Read one request (JSON) on standard input, hand it to the kernel and
    print the kernel's reply as one line starting with `REPLY_PREFIX`. Exits
    `NO_KERNEL` when no kernel answers, after waiting ``--wait`` seconds for
    one to start, and `KERNEL_GONE` when the kernel ended before answering.
``restart``
    Stop the kernel and everything it started (the processes of its session,
    where the system lists them).
``check``
    Say whether this Python can run the kernel: exit 0, or `NO_IPYTHON` and
    why.

A cell runs on the kernel's main thread in IPython's shell, whose namespace is
kept across cells, so IPython's syntax works: magics, ``!command``, top-level
`await`. Modules are reloaded when their files change (``%autoreload 2``),
matplotlib figures are shown when the cell ends, and `input()` and
`breakpoint()` fail at once, since nobody answers them. What a cell writes to
standard output and error, from Python, from C or from the commands it starts,
is captured in the order it was written; the value of its last expression,
its images and its traceback are handed back apart from it.

A cell that runs past its timeout, or whose client goes away (the tool call
was cancelled), gets a `KeyboardInterrupt`, and the kernel keeps its
namespace. A cell that is still running `ESCALATE_SECONDS` later, because it
swallowed the interrupt, ends the kernel instead. A cell stuck in C code that
holds the interpreter lock stops the kernel's own threads too, so the client
watches as well: with no answer `CLIENT_WATCH_SECONDS` after the cell's
timeout and escalation, it kills the kernel.
"""

# ruff: noqa: B905, SIM115  (Python 3.8 syntax: no zip(strict=); files held open on purpose)

from __future__ import annotations

import asyncio
import base64
import builtins
import contextlib
import importlib.util
import io
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Iterator
from typing import IO, Any

REPLY_PREFIX = "FRAM-IPYTHON "
NO_KERNEL = 3
KERNEL_GONE = 4
USAGE = 64
NO_IPYTHON = 5
"""The kernel's exit status when its Python has no IPython it can use."""
MIN_IPYTHON = (8,)
DEFAULT_IDLE_SECONDS = 3600.0
ESCALATE_SECONDS = 10.0
"""How long an interrupted cell has to stop before the kernel ends."""
OUTPUT_CAP = 400_000
"""Bytes of a cell's output kept: the first and last halves."""
RESULT_CAP = 100_000
IMAGE_CAP = 8 * 1024 * 1024
IMAGES_CAP = 24 * 1024 * 1024
"""Bytes of images one cell may show, so that its answer fits one line."""
COMPLETIONS_CAP = 200
"""Matches a completion answers with, at most."""
COMPLETE_SECONDS = 2.0
"""How long a completion may take. It runs the cells' code (a class's
``__dir__``, a property), which may be slow, and no cell starts meanwhile."""
CLIENT_WATCH_SECONDS = 5.0
"""How much longer than the kernel's own escalation the client waits."""
START_LOCK_SECONDS = 5.0
"""How long a kernel waits for one that is ending to let the lock go."""
_MAX_LINE = 64 * 1024 * 1024
_INLINE_BACKEND = "module://matplotlib_inline.backend_inline"
_SUN_PATH = 100
"""Longer socket paths are bound and reached from their directory."""


class _State:
    in_cell = False
    """Whether a cell's code is running, so that an interrupt is its to take."""
    pending = False
    """An interrupt that came while the cell was not in its code: its next."""
    children: set[int] = set()
    """Process groups of the shell commands running for a cell."""
    groups: set[int] = set()
    """Every process group a cell started, for when the kernel ends."""


def _on_interrupt(signum: int, frame: object) -> None:
    """Raise `KeyboardInterrupt` in a running cell; keep one that came while it
    was being set up or wound down, for `_take_pending`."""
    del signum, frame
    if _State.in_cell:
        raise KeyboardInterrupt
    _State.pending = True


def _take_pending() -> None:
    if _State.pending:
        _State.pending = False
        raise KeyboardInterrupt


def _helper_thread(target: Any, *args: Any) -> None:
    """Start a daemon thread that never takes the interrupts meant for cells."""
    threading.Thread(target=_without_interrupts, args=(target, *args), daemon=True).start()


def _without_interrupts(target: Any, *args: Any) -> None:
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    target(*args)


class _CompletionTimeout(BaseException):
    """Raised in a completion that ran past `COMPLETE_SECONDS`."""


def _raise_in(thread: threading.Thread, error: type[BaseException]) -> None:
    """Raise `error` in `thread` at its next line of Python."""
    with contextlib.suppress(Exception):
        import ctypes

        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread.ident or 0), ctypes.py_object(error)
        )


# -- where a kernel is found ---------------------------------------------------


def kernel_paths(folder: str) -> dict[str, str]:
    """The socket, lock, pid and Python files of the kernel kept in `folder`."""
    return {
        "folder": folder,
        "socket": os.path.join(folder, "kernel.sock"),
        "lock": os.path.join(folder, "kernel.lock"),
        "pid": os.path.join(folder, "kernel.pid"),
        "python": os.path.join(folder, "kernel.python"),
    }


def _write_atomically(path: str, text: str) -> None:
    """Write `path` whole, so that a reader never sees it half written."""
    partial = f"{path}.{os.getpid()}"
    with open(partial, "w") as handle:
        handle.write(text)
    os.replace(partial, path)


def _private_folder(folder: str) -> None:
    os.makedirs(folder, mode=0o700, exist_ok=True)
    info = os.stat(folder)
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise SystemExit(f"{folder} belongs to another user")
    os.chmod(folder, 0o700)


@contextlib.contextmanager
def _near(path: str) -> Iterator[str]:
    """The name to bind or reach `path` by: itself, or, for a path too long for
    a socket address, its last part with the working directory moved beside
    it until the block ends."""
    if len(path) <= _SUN_PATH:
        yield path
        return
    here = os.getcwd()
    os.chdir(os.path.dirname(path))
    try:
        yield os.path.basename(path)
    finally:
        os.chdir(here)


# -- the wire: one JSON line each way ---------------------------------------------


def _send(connection: socket.socket, message: dict[str, Any]) -> None:
    connection.sendall(json.dumps(message).encode() + b"\n")


def _receive(connection: socket.socket) -> dict[str, Any] | None:
    data = b""
    while not data.endswith(b"\n"):
        chunk = connection.recv(65536)
        if not chunk:
            return None
        data += chunk
        if len(data) > _MAX_LINE:
            raise ValueError("message too long")
    message: dict[str, Any] = json.loads(data)
    return message


# -- the helpers a cell sees -----------------------------------------------------


class ShellResult(str):
    """A shell command's output, as a string, with its exit code as `code`."""

    code = 0

    def __repr__(self) -> str:
        text = str(self).rstrip("\n")
        if self.code:
            text += ("\n" if text else "") + f"[exit code {self.code}]"
        return text


def _shell(command: str) -> list[str]:
    found = shutil.which("bash")
    return [found, "-c", command] if found else ["/bin/sh", "-c", command]


def _run_shell(command: str, capture: bool, timeout: float | None) -> tuple[int, bytes]:
    """Run `command` in a process group of its own, killed if the cell is.

    Captured output goes to a file, not a pipe, and is read once the shell
    exits: a command it leaves in the background (``cmd &``) holds its output
    open, and reading a pipe to its end would wait for that command."""
    sys.stdout.flush()
    sys.stderr.flush()
    # A group of its own, to be killed with what it starts, but in the
    # kernel's session, so that `_kill_session` finds what it left running.
    output = tempfile.TemporaryFile() if capture else None
    errors = subprocess.STDOUT if capture else None
    env = _command_env()
    if sys.version_info >= (3, 11):  # noqa: UP036 - the sandbox may run an older Python
        process = subprocess.Popen(
            _shell(command),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=errors,
            env=env,
            process_group=0,
        )
    else:  # No `process_group`; `preexec_fn` is the old way to the same.
        process = subprocess.Popen(
            _shell(command),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=errors,
            env=env,
            preexec_fn=os.setpgrp,  # noqa: PLW1509
        )
    _State.children.add(process.pid)
    _State.groups.add(process.pid)
    try:
        process.wait(timeout=timeout)
    except BaseException as failed:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        if output is not None:
            if isinstance(failed, subprocess.TimeoutExpired):
                failed.output = _read_back(output)
            output.close()
        raise
    finally:
        _State.children.discard(process.pid)
    if output is None:
        return process.returncode, b""
    with output:
        return process.returncode, _read_back(output)


def _read_back(file: IO[bytes]) -> bytes:
    """What has been written to `file`, from its start."""
    return os.pread(file.fileno(), _size(file.fileno()), 0)


def _command_env() -> dict[str, str] | None:
    """The environment of a command a cell runs: the kernel's, without the
    plotting backend only an IPython shell can use."""
    if os.environ.get("MPLBACKEND") != _INLINE_BACKEND:
        return None
    return {name: value for name, value in os.environ.items() if name != "MPLBACKEND"}


def bash(command: str, timeout: float | None = None) -> ShellResult:
    """Run `command` in a shell and return its output (`.code` is its exit code)."""
    try:
        code, output = _run_shell(command, True, timeout)
    except subprocess.TimeoutExpired as expired:
        result = ShellResult((expired.output or b"").decode("utf-8", "replace") + "[timed out]\n")
        result.code = -1
        return result
    result = ShellResult(output.decode("utf-8", "replace"))
    result.code = code
    return result


class Kernel:
    """IPython's shell, the cells run in it, and what they showed.

    The shell is `InteractiveShell`, IPython without a terminal, made to hand
    back what a cell shows: the value of its last expression (`result`), its
    rich displays (images to `images`, the rest printed), and its traceback
    (`error`), all without colour. Shell commands (``!``) run through
    `_run_shell`, so the kernel can kill them with the cell.
    """

    def __init__(self, folder: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.cells = 0
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.images: list[str] = []
        self.result: str | None = None
        self.error: str | None = None
        self.shell = _shell_for(self, folder)
        self.shell.user_ns.update(bash=bash, show=self.show)

    def show(self, image: Any, format: str = "png") -> None:
        """Show an image: a path, bytes, a PIL image or a matplotlib figure."""
        if isinstance(image, (str, os.PathLike)):
            with open(image, "rb") as handle:
                data = handle.read()
        elif isinstance(image, (bytes, bytearray)):
            data = bytes(image)
        elif hasattr(image, "savefig"):
            buffer = io.BytesIO()
            image.savefig(buffer, format=format, bbox_inches="tight")
            data = buffer.getvalue()
        elif hasattr(image, "save"):
            buffer = io.BytesIO()
            image.save(buffer, format=format.upper())
            data = buffer.getvalue()
        else:
            raise TypeError("show() takes a path, bytes, a PIL image or a matplotlib figure")
        self._add_image(data)

    def _add_image(self, data: bytes) -> None:
        encoded = base64.b64encode(data).decode("ascii")
        if encoded in self.images:  # A figure that is the last value is also flushed.
            return
        if len(data) > IMAGE_CAP:
            raise ValueError(f"the image is {len(data)} bytes; at most {IMAGE_CAP} can be shown")
        if len(data) + sum(len(shown) * 3 // 4 for shown in self.images) > IMAGES_CAP:
            raise ValueError(f"one cell may show at most {IMAGES_CAP} bytes of images")
        self.images.append(encoded)

    def displayed(self, data: dict[str, Any], *, result: bool) -> None:
        """Take what IPython displays: an image, else its text. With `result`,
        it is the value of the cell's last expression."""
        for kind in ("image/png", "image/jpeg"):
            image = data.get(kind)
            if image is not None:
                raw = image if isinstance(image, bytes) else base64.b64decode(image)
                try:
                    self._add_image(raw)
                except ValueError as refused:
                    print(f"[image not shown: {refused}]")
                if not result:
                    return
                break
        text = data.get("text/plain")
        if text is None:
            return
        if result:
            self.result = _capped(str(text), RESULT_CAP)
        else:
            print(text)

    # -- running a cell ----------------------------------------------------------

    def run(self, code: str) -> dict[str, Any]:
        """Run one cell. Returns its result and error, not its output."""
        self.cells += 1
        self.images = []
        self.result = None
        self.error = None
        interrupted = False
        try:
            _State.in_cell = True
            _take_pending()
            outcome = self.shell.run_cell(code, store_history=True)
            _State.in_cell = False
            failure = outcome.error_before_exec or outcome.error_in_exec
            if isinstance(failure, KeyboardInterrupt):
                interrupted = True
                self.error = "KeyboardInterrupt"
            elif failure is not None and not self.error:
                # A `UsageError` is printed, not raised as a traceback.
                self.error = f"{type(failure).__name__}: {failure}"
        except KeyboardInterrupt:  # Between the cell's code and IPython's.
            _State.in_cell = False
            interrupted = True
            self.error = "KeyboardInterrupt"
        except BaseException as failed:
            _State.in_cell = False
            self.error = _traceback(failed)
        finally:
            _State.in_cell = False
        return {"result": self.result, "error": self.error, "interrupted": interrupted}

    def complete(self, code: str, cursor: int) -> dict[str, Any]:
        """What IPython would complete at `cursor` in `code`: the span to
        replace, and up to `COMPLETIONS_CAP` matches with their kinds."""
        from IPython.core.completer import provisionalcompleter

        cursor = max(0, min(cursor, len(code)))
        matches: list[dict[str, str]] = []
        start = end = cursor
        with provisionalcompleter():
            found = list(self.shell.Completer.completions(code, cursor))
        if found:
            # Matches may replace different spans; widen each to the widest.
            start = min(match.start for match in found)
            end = max(match.end for match in found)
            seen: set[str] = set()
            for match in found:
                text = code[start : match.start] + match.text + code[match.end : end]
                if text in seen:
                    continue
                seen.add(text)
                matches.append({"text": text, "type": str(match.type or "")})
                if len(matches) >= COMPLETIONS_CAP:
                    break
        return {"start": start, "end": end, "matches": matches}

    def await_cell(self, coroutine: Any) -> Any:
        """Run a cell that awaits at its top level; an interrupted one is
        cancelled, so it does not carry on during the next cell."""
        task = self.loop.create_task(coroutine)
        try:
            return self.loop.run_until_complete(task)
        except BaseException:
            task.cancel()
            with contextlib.suppress(BaseException):
                self.loop.run_until_complete(task)
            raise


def ipython_problem() -> str | None:
    """Why this Python cannot run the kernel, or None."""
    try:
        import IPython
    except ImportError:
        return f"IPython is not installed for {sys.executable}."
    if IPython.version_info < MIN_IPYTHON:
        return f"IPython {IPython.__version__} is too old; the kernel needs 8 or later."
    return None


def _shell_for(kernel: Kernel, folder: str) -> Any:
    """Make IPython's shell for `kernel`, set up for cells nobody watches."""
    os.environ["IPYTHONDIR"] = os.path.join(folder, "ipython-dir")
    if (
        "MPLBACKEND" not in os.environ
        and importlib.util.find_spec("matplotlib") is not None
        and importlib.util.find_spec("matplotlib_inline") is not None
    ):
        # Figures are shown when the cell ends, as in Jupyter. Commands the
        # cell runs do not get it (`_command_env`).
        os.environ["MPLBACKEND"] = _INLINE_BACKEND
    from IPython.core.displayhook import DisplayHook
    from IPython.core.displaypub import DisplayPublisher
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.text import SList
    from traitlets.config import Config

    class Hook(DisplayHook):
        def write_output_prompt(self) -> None:
            pass

        def write_format_data(self, format_dict: Any, md_dict: Any = None) -> None:
            kernel.displayed(format_dict, result=True)

        def finish_displayhook(self) -> None:
            pass

    class Publisher(DisplayPublisher):
        def publish(self, data: Any, metadata: Any = None, source: Any = None, **_: Any) -> None:
            kernel.displayed(data, result=False)

    class Shell(InteractiveShell):
        displayhook_class = Hook
        display_pub_class = Publisher

        def _showtraceback(self, etype: Any, evalue: Any, stb: Any) -> None:
            kernel.error = _capped(self.InteractiveTB.stb2text(stb).rstrip("\n"), RESULT_CAP)

        def system(self, cmd: str) -> None:
            code, _ = _run_shell(self.var_expand(cmd, depth=1), False, None)  # type: ignore[no-untyped-call]
            self.user_ns["_exit_code"] = code
            if code:
                print(f"[exit code {code}]")

        def getoutput(self, cmd: str, split: bool = True, depth: int = 0) -> Any:
            output = bash(self.var_expand(cmd, depth=depth + 1))  # type: ignore[no-untyped-call]
            return SList(output.splitlines()) if split else output

    config = Config()
    config.HistoryManager.enabled = False
    config.InteractiveShell.colors = "NoColor"
    config.InteractiveShell.xmode = "Plain"
    # Jedi is slow to start and may run code to infer. IPython's own completer
    # still runs the cells' code (`dir()` calls a class's `__dir__`, reading an
    # attribute runs a property), so `Server._complete` bounds it in time.
    config.IPCompleter.use_jedi = False
    shell = Shell.instance(config=config)
    shell.loop_runner = kernel.await_cell
    for magic, argument in (("load_ext", "autoreload"), ("autoreload", "2")):
        try:
            shell.run_line_magic(magic, argument)
        except Exception as failed:  # noqa: BLE001 - a convenience, not a requirement
            print(f"%{magic} {argument} failed: {failed}", file=sys.stderr)
    builtins.input = _no_input
    sys.breakpointhook = _no_debugger
    return shell


def _no_input(prompt: object = "") -> str:
    raise RuntimeError(
        "input() cannot be answered: nobody is at the keyboard while a cell runs. "
        "Put the value in the code instead."
    )


def _no_debugger(*args: object, **kwargs: object) -> None:
    raise RuntimeError("breakpoint() cannot stop here: nobody is at the keyboard to debug.")


def _traceback(error: BaseException) -> str:
    """The traceback from the cell's own frames on, as Python prints it."""
    if isinstance(error, KeyboardInterrupt):
        return "KeyboardInterrupt"
    trace = error.__traceback__
    while trace is not None and not trace.tb_frame.f_code.co_filename.startswith("<cell-"):
        trace = trace.tb_next
    lines = traceback.format_exception(type(error), error, trace)
    return _capped("".join(lines).rstrip("\n"), RESULT_CAP)


def _capped(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    half = cap // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"


# -- capturing a cell's output -----------------------------------------------------


class _Output:
    """What a cell writes, in a temporary file opened for appending: the first
    half of `OUTPUT_CAP` stays in the file, and a watcher moves what comes
    after into the kept tail and cuts the file back, so a cell that prints
    forever fills neither memory nor disk.

    A file, not a pipe: writing to it never blocks, so C code that writes
    while holding the interpreter lock cannot stall on a reader that needs it.
    Bytes written while the watcher moves the rest may be lost from the cut
    middle. Once the cell is done the file goes to `_Sweeper`, which empties
    it while commands left in the background still write to it.
    """

    SPILL = 4 * 1024 * 1024
    """How far the file may grow past the head before it is cut back."""

    def __init__(self, cap: int) -> None:
        self.half = cap // 2
        made, name = tempfile.mkstemp(prefix="fram-ipython-")
        os.close(made)
        self.file = open(name, "a+b")  # Appending, so a cut-back file stays dense.
        os.unlink(name)
        self.fd = self.file.fileno()
        self.tail = bytearray()
        self.moved = 0
        self.done = threading.Event()
        self.lock = threading.Lock()
        _helper_thread(self._watch)

    def _watch(self) -> None:
        while not self.done.wait(0.2):
            with self.lock:
                if not self.done.is_set() and _size(self.fd) > self.half + self.SPILL:
                    self._move()

    def _move(self) -> None:
        data = os.pread(self.fd, _size(self.fd), self.half)
        os.ftruncate(self.fd, self.half)
        self.moved += len(data)
        self.tail += data
        if len(self.tail) > self.half:
            del self.tail[: len(self.tail) - self.half]

    def seal(self) -> tuple[str, int]:
        """What the cell wrote."""
        with self.lock:
            self.done.set()
            if _size(self.fd) > self.half:
                self._move()
            head = os.pread(self.fd, self.half, 0)
        _Sweeper.take(self.file)
        cut = self.moved - len(self.tail)
        text = head.decode("utf-8", "replace")
        tail = bytes(self.tail).decode("utf-8", "replace")
        if cut <= 0:
            return text + tail, 0
        return f"{text}\n[... {cut} bytes of output cut ...]\n{tail}", cut


def _size(fd: int) -> int:
    return os.fstat(fd).st_size


class _Sweeper:
    """Empties the output files of finished cells that commands left running
    still write to, and closes the ones nothing wrote to after their cell."""

    files: list[tuple[IO[bytes], float]] = []
    lock = threading.Lock()
    started = False

    @classmethod
    def take(cls, file: IO[bytes]) -> None:
        os.ftruncate(file.fileno(), 0)
        with cls.lock:
            cls.files.append((file, time.monotonic()))
            if not cls.started:
                cls.started = True
                _helper_thread(cls._sweep)

    @classmethod
    def _sweep(cls) -> None:
        while True:
            time.sleep(1.0)
            with cls.lock:
                kept = []
                for file, since in cls.files:
                    written = _size(file.fileno()) > 0
                    if written:
                        os.ftruncate(file.fileno(), 0)
                        since = -1.0  # Written to after its cell: kept for good.
                    if since < 0 or time.monotonic() - since < 5.0:
                        kept.append((file, since))
                    else:
                        file.close()
                cls.files = kept


@contextlib.contextmanager
def _captured() -> Iterator[dict[str, Any]]:
    """Send file descriptors 1 and 2 to one file, and collect what came."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    output = _Output(OUTPUT_CAP)
    os.dup2(output.fd, 1)
    os.dup2(output.fd, 2)
    box: dict[str, Any] = {}
    try:
        yield box
    finally:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        box["output"], box["cut"] = output.seal()


class _Request:
    def __init__(self, connection: socket.socket, message: dict[str, Any]) -> None:
        self.connection = connection
        self.message = message
        self.done = threading.Event()
        self.reason: str | None = None
        """Why the cell was interrupted: ``timeout`` or ``cancelled``."""


class Server:
    """The kernel's socket, its queue of cells, and the main thread's loop."""

    def __init__(self, paths: dict[str, str], idle: float, escalate: float) -> None:
        self.paths = paths
        self.idle = idle
        self.escalate = escalate
        self.kernel = Kernel(paths["folder"])
        self.requests: queue.Queue[_Request] = queue.Queue()
        self.running: _Request | None = None
        self.started = 0.0
        self.lock = threading.Lock()
        self.last = time.monotonic()
        self.closing = False
        self.completing = False
        """Whether a completion that ran past `COMPLETE_SECONDS` still runs."""

    def serve(self) -> None:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.paths["socket"])
        with _near(self.paths["socket"]) as name:
            listener.bind(name)
        os.chmod(self.paths["socket"], 0o600)
        listener.listen(8)
        print(f"fram ipython kernel {self.kernel.id} ready", flush=True)
        _helper_thread(self._accept, listener)
        try:
            self._loop()  # Returns when the kernel goes idle.
            _end_commands()
        finally:
            self.forget()

    def forget(self) -> None:
        """Take the kernel's socket and pid files away."""
        for name in ("socket", "pid"):
            with contextlib.suppress(OSError):
                os.unlink(self.paths[name])

    def _loop(self) -> None:
        while True:
            try:
                try:
                    request = self.requests.get(timeout=1.0)
                except queue.Empty:
                    if time.monotonic() - self.last > self.idle and self._close_if_idle():
                        return
                    continue
                self._run(request)
            except KeyboardInterrupt:
                continue  # Not a cell's: `_on_interrupt` drops those.

    def _close_if_idle(self) -> bool:
        """Stop taking cells, unless one came in as the kernel went idle."""
        with self.lock:
            if self.running is not None or not self.requests.empty():
                return False
            self.closing = True
            self.forget()
            return True

    def _accept(self, listener: socket.socket) -> None:
        while True:
            connection, _ = listener.accept()
            _helper_thread(self._handle, connection)

    def _handle(self, connection: socket.socket) -> None:
        try:
            message = _receive(connection)
        except (OSError, ValueError):
            message = None
        if message is None:
            connection.close()
            return
        self.last = time.monotonic()
        op = message.get("op")
        if op == "ping":
            _send(connection, {"kernel": self.kernel.id, "cells": self.kernel.cells})
            connection.close()
            return
        if op == "shutdown":
            _send(connection, {"kernel": self.kernel.id, "stopping": True})
            connection.close()
            self.end()
        if op == "complete":
            self._complete(connection, message)
            return
        with self.lock:
            if self.closing:
                # Ending for want of cells: the client starts another kernel.
                _send(connection, {"closing": True})
                connection.close()
                return
            if self.running is not None or not self.requests.empty():
                seconds = time.monotonic() - self.started if self.running is not None else 0.0
                _send(
                    connection,
                    {
                        "busy": True,
                        "kernel": self.kernel.id,
                        "cell": self.kernel.cells,
                        "seconds": round(seconds, 1),
                    },
                )
                connection.close()
                return
            request = _Request(connection, message)
            self.requests.put(request)
        self._watch(request)

    def _complete(self, connection: socket.socket, message: dict[str, Any]) -> None:
        """Answer a completion now, or say the kernel is busy: the namespace
        is the running cell's, and completing reads it."""
        with self.lock:  # Held throughout, so no cell starts meanwhile.
            if self.running is not None or not self.requests.empty() or self.completing:
                reply: dict[str, Any] = {"busy": True, "kernel": self.kernel.id}
            else:
                reply = self._bounded_complete(
                    str(message.get("code", "")), int(message.get("cursor", 0))
                )
                reply["kernel"] = self.kernel.id
        with contextlib.suppress(OSError):
            _send(connection, reply)
        connection.close()

    def _bounded_complete(self, code: str, cursor: int) -> dict[str, Any]:
        """Complete in a thread of its own, given `COMPLETE_SECONDS`. One that
        runs past them is stopped where Python can stop it; one that cannot
        be (stuck in C code) runs on, and completions say the kernel is busy
        until it ends, though cells run."""
        box: dict[str, Any] = {}

        def complete() -> None:
            try:
                box["reply"] = self.kernel.complete(code, cursor)
            except BaseException as failed:  # noqa: BLE001 - completion is best effort
                box["reply"] = {"start": 0, "end": 0, "matches": [], "error": repr(failed)}
            finally:
                self.completing = False

        self.completing = True
        worker = threading.Thread(target=_without_interrupts, args=(complete,), daemon=True)
        worker.start()
        worker.join(COMPLETE_SECONDS)
        if worker.is_alive():
            _raise_in(worker, _CompletionTimeout)
            worker.join(0.5)
            return {
                "start": 0,
                "end": 0,
                "matches": [],
                "error": f"completion took more than {COMPLETE_SECONDS:g} seconds",
            }
        reply: dict[str, Any] = box["reply"]
        return reply

    def _watch(self, request: _Request) -> None:
        """Interrupt the cell when its client goes away or its time runs out."""
        timeout = request.message.get("timeout")

        def timer() -> None:
            if not request.done.wait(timeout):
                self._interrupt(request, "timeout")

        if timeout:
            _helper_thread(timer)
        try:
            while not request.done.is_set():
                if not request.connection.recv(1):
                    break
        except OSError:
            pass
        if not request.done.is_set():
            self._interrupt(request, "cancelled")

    def _interrupt(self, request: _Request, reason: str) -> None:
        """Interrupt `request`'s cell if it is running, and end the kernel if
        the cell is still running `ESCALATE_SECONDS` later."""
        with self.lock:
            if request.done.is_set() or request.reason:
                return
            request.reason = reason
            if self.running is request:
                self._signal_cell()
        while not request.done.wait(0.05):
            with self.lock:
                if self.running is request:
                    break  # Queued when interrupted: `_run` saw its reason.
        else:
            return
        if not request.done.wait(self.escalate):
            print(f"cell {self.kernel.cells} ignored its interrupt; ending", flush=True)
            self.end()

    def _signal_cell(self) -> None:
        for group in list(_State.children):
            with contextlib.suppress(OSError):
                os.killpg(group, signal.SIGINT)
        signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)

    def end(self) -> None:
        """End the kernel now, with the commands its cells started."""
        self.forget()
        _end_commands()
        os._exit(70)

    def _run(self, request: _Request) -> None:
        with self.lock:
            _State.pending = False  # A late interrupt of an earlier cell.
            self.running = request
            self.started = time.monotonic()
            if request.reason:  # Cancelled while it waited its turn.
                request.done.set()
                self.running = None
                return
        try:
            with _captured() as box:
                try:
                    answer = self.kernel.run(str(request.message.get("code", "")))
                except KeyboardInterrupt:  # As `run` was handing back its answer.
                    _State.in_cell = False
                    answer = {"result": None, "error": "KeyboardInterrupt", "interrupted": True}
        finally:
            with self.lock:
                self.running = None
                request.done.set()
        answer.update(
            kernel=self.kernel.id,
            cell=self.kernel.cells,
            output=box["output"],
            output_cut=box["cut"],
            images=self.kernel.images,
            seconds=round(time.monotonic() - self.started, 3),
            reason=request.reason if answer["interrupted"] else None,
        )
        self.last = time.monotonic()
        with contextlib.suppress(OSError):
            _send(request.connection, answer)
        with contextlib.suppress(OSError):
            request.connection.close()


# -- ending a kernel and what it started ----------------------------------------------


def _end_commands() -> None:
    """Kill what the kernel's cells started, background commands included."""
    for group in list(_State.groups):
        with contextlib.suppress(OSError):
            os.killpg(group, signal.SIGKILL)
    _kill_session(os.getpid())


def _kill_session(leader: int) -> None:
    """SIGKILL every process in `leader`'s session but the caller, when
    `leader` leads one (a kernel started as a job does) and the system lists
    its processes (`/proc`). Commands a cell left running in the background
    end with the kernel this way."""
    try:
        if os.getsid(leader) != leader:
            return
        names = os.listdir("/proc")
    except OSError:
        return
    for _ in range(2):  # Again, for what forked during the first pass.
        for name in names:
            if not name.isdigit() or int(name) == os.getpid():
                continue
            with contextlib.suppress(OSError):
                if os.getsid(int(name)) == leader:
                    os.kill(int(name), signal.SIGKILL)
        with contextlib.suppress(OSError):
            names = os.listdir("/proc")


def _kill_kernel(paths: dict[str, str], pid: int) -> None:
    """Kill the kernel `pid` and its session, and wait for its lock to go.
    A pid that is not this folder's kernel's (one left behind and since
    reused) is left alone."""
    if not _is_kernel(pid, paths["folder"]):
        return
    _kill_session(pid)
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and _running_pid(paths) == pid:
        time.sleep(0.05)
    # Its socket stays: a stale socket refuses connections, and the next
    # kernel replaces it (and another may already have).
    if _running_pid(paths) == 0:
        _forget_pid(paths, pid)


def _is_kernel(pid: int, folder: str) -> bool:
    """Whether `pid` runs the kernel of `folder`, where the system says
    (`/proc`); elsewhere, trust the pid file."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            argv = handle.read().split(b"\0")
    except FileNotFoundError:
        return not os.path.isdir("/proc/self")  # Gone, unless there is no /proc.
    except OSError:
        return False
    return b"kernel" in argv and os.fsencode(folder) in argv


def _forget_pid(paths: dict[str, str], pid: int) -> None:
    """Remove the pid file if it still names `pid`."""
    with contextlib.suppress(OSError, ValueError):
        with open(paths["pid"]) as handle:
            if int(handle.read().strip()) != pid:
                return
        os.unlink(paths["pid"])


# -- the modes -------------------------------------------------------------------------


def _kernel(folder: str, idle: float, escalate: float) -> int:
    import fcntl

    paths = kernel_paths(folder)
    _private_folder(folder)
    lock = open(paths["lock"], "w")
    deadline = time.monotonic() + START_LOCK_SECONDS
    while True:  # A kernel going idle lets it go in a moment.
        try:
            # `lockf`, not `flock`: a child a cell forked does not hold it on.
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.monotonic() >= deadline:
                print("another kernel is running", flush=True)
                return 0
            time.sleep(0.1)
    # At once, before IPython is imported: a client that finds the lock held
    # reads the pid file, and must not find the last kernel's there.
    _write_atomically(paths["pid"], str(os.getpid()))
    _write_atomically(paths["python"], sys.executable)
    try:
        problem = ipython_problem()
        if problem is not None:
            print(problem, flush=True)
            return NO_IPYTHON
        signal.signal(signal.SIGINT, _on_interrupt)
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
        sys.stdin = open(os.devnull)
        Server(paths, idle, escalate).serve()
        return 0
    finally:
        _forget_pid(paths, os.getpid())


def _connect(path: str, wait: float) -> socket.socket | None:
    deadline = time.monotonic() + wait
    while True:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with _near(path) as name:
                client.connect(name)
            return client
        except OSError:
            client.close()
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.1)


def _ask(
    folder: str, request: dict[str, Any], wait: float, limit: float | None = None
) -> tuple[int, dict[str, Any] | None]:
    """Send `request` and return the kernel's reply. With no reply within
    `limit` seconds the kernel is stuck past its own escalation, holding the
    interpreter lock: kill it."""
    paths = kernel_paths(folder)
    client = _connect(paths["socket"], wait)
    if client is None:
        return NO_KERNEL, None
    pid = _running_pid(paths)  # 0 if it has not written its pid file yet.
    with client:
        client.settimeout(limit)
        try:
            _send(client, request)
            reply = _receive(client)
        except socket.timeout:  # noqa: UP041 - not TimeoutError before 3.10
            # The kernel that took the cell, if it still holds the lock.
            holder = _running_pid(paths)
            if holder and pid in (0, holder):
                pid = holder
                print(f"no answer in {limit:g} seconds; killing the kernel", file=sys.stderr)
                _kill_kernel(paths, pid)
            reply = None
        except (OSError, ValueError):
            reply = None
    if reply is not None and reply.get("closing"):
        return NO_KERNEL, None  # It went idle as we asked: start another.
    return (0, reply) if reply is not None else (KERNEL_GONE, None)


def _run_client(folder: str, wait: float) -> int:
    request = json.loads(sys.stdin.read() or "{}")
    timeout = request.get("timeout")
    limit = float(timeout) + ESCALATE_SECONDS + CLIENT_WATCH_SECONDS if timeout else None
    status, reply = _ask(folder, request, wait, limit)
    if reply is not None:
        sys.stdout.write(REPLY_PREFIX + json.dumps(reply) + "\n")
    return status


def _restart(folder: str) -> int:
    paths = kernel_paths(folder)
    pid = _running_pid(paths)
    if pid == 0:
        print("no kernel")
        return 0
    # A short limit: a kernel stuck in C code cannot answer, and is killed.
    _ask(folder, {"op": "shutdown"}, 0, limit=2.0)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and _running_pid(paths) == pid:
        time.sleep(0.05)
    if _running_pid(paths) == pid:  # It did not go: still holding the lock.
        _kill_kernel(paths, pid)
    print("stopped")
    return 0


def _running_pid(paths: dict[str, str]) -> int:
    """The kernel's pid, or 0 when no kernel holds the lock (a stale pid file)."""
    import fcntl

    try:
        with open(paths["pid"]) as handle:
            pid = int(handle.read().strip())
        lock = open(paths["lock"], "a")
    except (OSError, ValueError):
        return 0
    with lock:
        try:
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return pid  # Held: the kernel is alive.
        fcntl.lockf(lock, fcntl.LOCK_UN)
        return 0


def main(argv: list[str]) -> int:
    mode = argv[0] if argv else ""
    options = dict(zip(argv[1::2], argv[2::2]))
    folder = options.get("--dir")
    if folder is None or mode not in ("kernel", "run", "restart", "check"):
        print(
            "usage: (kernel [--idle S] [--escalate S] | run [--wait S] | restart | check) --dir D",
            file=sys.stderr,
        )
        return USAGE
    if mode == "check":
        problem = ipython_problem()
        print(problem or "ok")
        return NO_IPYTHON if problem else 0
    if mode == "kernel":
        idle = float(options.get("--idle", DEFAULT_IDLE_SECONDS))
        return _kernel(folder, idle, float(options.get("--escalate", ESCALATE_SECONDS)))
    if mode == "run":
        return _run_client(folder, float(options.get("--wait", 0)))
    return _restart(folder)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
