"""The `ipython` tool: Python cells in a kernel that lives in the workspace.

Variables, imports and loaded data persist from one call to the next, as in
Prime Agent's Python REPL. The kernel is `tau_exec.ipython_kernel`, written
into the workspace's state directory and run by the workspace's own
``python3``, so it needs nothing installed there: it works in a local workspace
and in a sandboxed one alike, through `Workspace.start_job`, `Workspace.exec`
and `Workspace.write_file` only.

Each call runs a short client (the same script) with `Workspace.exec`, which
hands the cell to the kernel over a Unix socket in the state directory and
prints the reply. So each workspace has its own kernel. When no kernel
answers, the tool starts one as a job and asks again, and tells the model a
new kernel was started, since nothing defined before is in it. A job ends with
its workspace, and the kernel ends by itself after ``idle_seconds`` without a
cell.

A cell that runs past its timeout, or whose call is cancelled, is interrupted
with `KeyboardInterrupt`; the kernel and its variables are kept. A cell that
ignores the interrupt ends the kernel (see `tau_exec.ipython_kernel`).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import monotonic
from typing import Protocol

from tau_exec.errors import ToolInputError
from tau_exec.executor import (
    ImagePart,
    TextPart,
    ToolCallContext,
    ToolExecute,
    ToolOutcome,
    ToolSpec,
)
from tau_exec.image_processing import (
    ImageProcessingFailure,
    detect_supported_image_mime_type,
    process_image,
)
from tau_exec.ipython_kernel import (
    CLIENT_WATCH_SECONDS,
    DEFAULT_IDLE_SECONDS,
    ESCALATE_SECONDS,
    KERNEL_GONE,
    NO_IPYTHON,
    NO_KERNEL,
    REPLY_PREFIX,
)
from tau_exec.text_output import append_status_block
from tau_exec.tool_args import optional_float_arg, str_arg
from tau_exec.workspace import (
    ExecSpec,
    ExecStatus,
    Job,
    JobSpec,
    JobsUnavailableError,
    ListSink,
    Workspace,
)

#: Seconds a cell may run when the call names no timeout.
DEFAULT_CELL_TIMEOUT_SECONDS = 120.0
#: Seconds the tool waits for a kernel it started to answer.
START_SECONDS = 30.0
#: Seconds a client is given past its cell's timeout before it is killed: past
#: the kernel's escalation and the client's own watch, which kills a stuck
#: kernel, with time to do it.
CLIENT_GRACE_SECONDS = ESCALATE_SECONDS + CLIENT_WATCH_SECONDS + 10.0
#: What `ipython` returns for a cell that showed nothing.
NO_OUTPUT = "(no output)"
JOB_LABEL = "ipython kernel"
_REPLY_BYTES = 64 * 1024 * 1024
_LOG_BYTES = 16 * 1024 * 1024


@cache
def kernel_source() -> bytes:
    """The kernel script, as it is written into the workspace."""
    return (Path(__file__).parent / "ipython_kernel.py").read_bytes()


@cache
def _script_name() -> str:
    return f"ipython-kernel-{hashlib.sha256(kernel_source()).hexdigest()[:12]}.py"


@dataclass(frozen=True, slots=True)
class _Place:
    """Where a workspace's kernel script and kernel files are."""

    script: str
    folder: str


async def _place(workspace: Workspace) -> _Place:
    """Write the kernel script into the workspace's state directory unless it
    is there already, and say where the kernel's own files go."""
    state = (await workspace.info()).state_dir.rstrip("/")
    script = f"{state}/{_script_name()}"
    found = await workspace.stat(script)
    if found is None or found.size != len(kernel_source()):
        await workspace.write_file(script, kernel_source())
    return _Place(script=script, folder=f"{state}/ipython")


async def _kernel_python(workspace: Workspace, folder: str) -> str:
    """The Python the workspace's kernel runs on, which it recorded, to run
    its client with: a path of the workspace's, wherever the caller runs.
    ``python3`` when none is recorded."""
    with contextlib.suppress(Exception):
        recorded = await workspace.read_file(f"{folder}/kernel.python", limit=4096)
        python = recorded.data.decode("utf-8").strip()
        if python:
            return python
    return "python3"


async def stop_kernel(workspace: Workspace) -> bool:
    """End the workspace's kernel, if it has one; say whether it had.

    The next `ipython` call starts a fresh one. For a session that starts
    over (`/new`), so it does not inherit the last one's variables.
    """
    state = (await workspace.info()).state_dir.rstrip("/")
    if await workspace.stat(f"{state}/ipython/kernel.pid") is None:
        return False  # No kernel runs here.
    place = await _place(workspace)
    python = await _kernel_python(workspace, place.folder)
    stdout: ListSink[bytes] = ListSink(max_bytes=4096)
    argv = [python, place.script, "restart", "--dir", place.folder]
    process = await workspace.exec(ExecSpec(argv=argv, timeout=30.0), stdout)
    await process.wait()
    return b"".join(stdout.items).strip() == b"stopped"


@dataclass(frozen=True, slots=True)
class KernelCompletion:
    """What the kernel would complete: replace ``code[start:end]`` with one of
    `matches`, each a text and its kind (``function``, ``path``, ``magic``...).
    `busy` is True, with no matches, while a cell runs."""

    start: int
    end: int
    matches: tuple[tuple[str, str], ...] = ()
    busy: bool = False


async def complete(workspace: Workspace, code: str, cursor: int) -> KernelCompletion | None:
    """Ask the workspace's kernel to complete `code` at `cursor`; None when
    there is no kernel, or its answer is not a span around `cursor`.
    Completion never starts a kernel: it reads what the cells defined."""
    state = (await workspace.info()).state_dir.rstrip("/")
    if await workspace.stat(f"{state}/ipython/kernel.pid") is None:
        return None
    place = await _place(workspace)
    python = await _kernel_python(workspace, place.folder)
    stdout: ListSink[bytes] = ListSink(max_bytes=_REPLY_BYTES)
    request = json.dumps({"op": "complete", "code": code, "cursor": cursor}).encode()
    argv = [python, place.script, "run", "--dir", place.folder]
    process = await workspace.exec(ExecSpec(argv=argv, stdin=request, timeout=10.0), stdout)
    try:
        status = await process.wait()
    except BaseException:
        with contextlib.suppress(Exception):
            await process.kill()
        raise
    if status.exit_code != 0:
        return None
    text = b"".join(stdout.items).decode("utf-8", "replace")
    answer = next(
        (
            json.loads(line[len(REPLY_PREFIX) :])
            for line in reversed(text.splitlines())
            if line.startswith(REPLY_PREFIX)
        ),
        None,
    )
    if not isinstance(answer, dict):
        return None
    if answer.get("busy"):
        return KernelCompletion(start=cursor, end=cursor, busy=True)
    start, end = answer.get("start"), answer.get("end")
    if not (isinstance(start, int) and isinstance(end, int)):
        return None
    if not 0 <= start <= cursor <= end <= len(code):
        return None  # Not a span the prompt could replace.
    raw = answer.get("matches")
    matches = tuple(
        (str(match.get("text", "")), str(match.get("type", "")))
        for match in (raw if isinstance(raw, list) else [])
        if isinstance(match, dict)
    )
    return KernelCompletion(start=start, end=end, matches=matches)


def ipython_tool_spec(*, default_timeout: float = DEFAULT_CELL_TIMEOUT_SECONDS) -> ToolSpec:
    """Return the spec of an `ipython` tool with this default timeout."""
    return ToolSpec(
        name="ipython",
        label="ipython",
        description=(
            "Execute Python code in a persistent IPython kernel running in the workspace, "
            "from its root directory. Variables, imports and loaded data persist across "
            "calls, and changed modules are reloaded before each cell. Returns what the "
            "code printed (including the output of commands it ran), then the value of a "
            "final expression, then any traceback; images displayed (matplotlib figures, "
            "IPython.display.Image, `show(image)` for a path, bytes or PIL image) are "
            "returned as images. IPython syntax works: magics such as `%timeit`, "
            "`!command`, `files = !ls`, top-level `await`. `bash('cmd')` returns a "
            "command's output as a string, with its exit status as `.code`. Nobody answers "
            "`input()` or a debugger. A cell that runs past its timeout is "
            "interrupted with KeyboardInterrupt and the kernel keeps its state; "
            f"the default timeout is {default_timeout:g} seconds. Set `restart` to start a "
            "fresh kernel first, which forgets everything defined so far."
        ),
        prompt_snippet="ipython - persistent Python kernel for computation, data and scripting",
        prompt_guidelines=(
            "Use ipython for multi-step computation and data work: load data once and "
            "keep it in variables across calls instead of re-reading it.",
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run in the kernel"},
                "timeout": {
                    "type": "number",
                    "description": (
                        f"Seconds the cell may run (optional, default {default_timeout:g})"
                    ),
                },
                "restart": {
                    "type": "boolean",
                    "description": (
                        "Start a fresh kernel before running the code; everything defined "
                        "so far is lost. Use it when the kernel is stuck or busy."
                    ),
                },
            },
            "required": ["code"],
        },
        execution_mode="sequential",
        # Like bash: a cell may change anything, and nothing says whether it
        # did, so the repeat guard judges it by its result (`guards`).
    )


#: Pythons tried in turn when none is named: the project's own, then the system's.
PYTHON_CANDIDATES = (".venv/bin/python", "python3")
#: The variable `setup_executor` reads a named Python from, where the tool runs.
PYTHON_ENV = "TAU_IPYTHON_PYTHON"


class _NoPython(Exception):
    """No Python of the workspace can run the kernel; the message says what to do."""


async def _check(workspace: Workspace, python: str, script: str, folder: str) -> str | None:
    """Why `python` cannot run the kernel, or None when it can."""
    stdout: ListSink[bytes] = ListSink(max_bytes=4096)
    argv = [python, script, "check", "--dir", folder]
    try:
        process = await workspace.exec(ExecSpec(argv=argv, timeout=60.0), stdout, stderr=stdout)
        status = await process.wait()
    except OSError as error:
        return str(error)
    said = b"".join(stdout.items).decode("utf-8", "replace").strip()
    if status.exit_code == 0:
        return None
    if status.exit_code == NO_IPYTHON:
        return said
    return said.splitlines()[-1] if said else f"it exited with code {status.exit_code}"


async def _choose_python(workspace: Workspace, named: str | None, place: _Place) -> str:
    """The Python to run the kernel with: `named`, else the first candidate
    that has IPython. Raises `_NoPython` saying what to install."""
    install = (
        "Install IPython 8 or later (`apt install python3-ipython`, or "
        f"`uv add --dev ipython` in the project), or set `{PYTHON_ENV}` to a Python "
        "that has it. A sandboxed workspace has no network: its image must have it "
        "(Fram's deploy/workload builds one that does)."
    )
    if named is not None:
        problem = await _check(workspace, named, place.script, place.folder)
        if problem is None:
            return named
        raise _NoPython(
            f"The ipython tool cannot run its kernel with `{named}`: {problem}\n{install}"
        )
    root = (await workspace.info()).root.rstrip("/")
    tried: list[str] = []
    for candidate in PYTHON_CANDIDATES:
        python = candidate if "/" not in candidate else f"{root}/{candidate}"
        if "/" in candidate and await workspace.stat(python) is None:
            continue
        problem = await _check(workspace, python, place.script, place.folder)
        if problem is None:
            return python
        tried.append(f"`{candidate}`: {problem}")
    raise _NoPython(
        "The ipython tool needs IPython 8 or later, and no Python here has it.\n"
        + "\n".join(f"- {line}" for line in tried)
        + f"\n{install}"
    )


def ipython_tool(
    *,
    python: str | None = None,
    default_timeout: float = DEFAULT_CELL_TIMEOUT_SECONDS,
    idle_seconds: float = DEFAULT_IDLE_SECONDS,
) -> ToolExecute:
    """Return the function that runs one `ipython` call.

    `python` is the workspace's command that runs the kernel. Without one,
    the tool uses the project's ``.venv/bin/python`` if it has IPython, else
    ``python3``, and says what to install when neither has it. A kernel the
    tool starts ends after `idle_seconds` without a cell.
    """
    if default_timeout <= 0:
        raise ValueError("default_timeout must be greater than 0")
    #: The Python chosen for each workspace, by its id.
    chosen: dict[str, str] = {}

    async def ipython(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        code = str_arg(arguments, "code")
        timeout = optional_float_arg(arguments, "timeout")
        if timeout is not None and timeout <= 0:
            raise ToolInputError("timeout must be greater than 0")
        restart = arguments.get("restart", False)
        if not isinstance(restart, bool):
            raise ToolInputError("restart must be true or false")
        timeout = timeout or default_timeout
        if ctx.cancel.is_set():
            raise ToolInputError("Cell cancelled")
        started_at = monotonic()
        env = dict(ctx.env) or None
        place = await _place(ctx.workspace)
        workspace_id = (await ctx.workspace.info()).workspace_id
        if workspace_id not in chosen:
            try:
                chosen[workspace_id] = await _choose_python(ctx.workspace, python, place)
            except _NoPython as missing:
                return _error(str(missing))
        kernel_python = chosen[workspace_id]
        argv = [kernel_python, place.script]
        where = ["--dir", place.folder]
        notes: list[str] = []
        if restart:
            stopped = await _client(ctx, [*argv, "restart", *where], b"", 30.0, env)
            if stopped.cancelled:
                return ToolOutcome(content=[TextPart("Cell cancelled")], is_error=True)
        request = json.dumps({"op": "run", "code": code, "timeout": timeout}).encode()
        exec_timeout = timeout + CLIENT_GRACE_SECONDS
        reply = await _client(ctx, [*argv, "run", *where], request, exec_timeout, env)
        if reply.no_kernel:
            try:
                job = await ctx.workspace.start_job(
                    JobSpec(
                        label=JOB_LABEL,
                        argv=[*argv, "kernel", *where, "--idle", f"{idle_seconds:g}"],
                        env=env,
                        log_max_bytes=_LOG_BYTES,
                        owner="ipython",
                    )
                )
            except JobsUnavailableError:
                return _error(
                    "This workspace cannot keep a Python kernel running (it runs no jobs)."
                )
            except OSError as error:
                return _error(
                    f"The Python kernel could not be started with `{kernel_python}`: {error}"
                )
            notes.append(
                "Started a new Python kernel: nothing defined in earlier calls is in it."
                if not restart
                else "Started a fresh Python kernel, as asked."
            )
            waiting = [*argv, "run", *where, "--wait", f"{START_SECONDS:g}"]
            reply = await _client(ctx, waiting, request, exec_timeout + START_SECONDS, env)
            if reply.no_kernel:
                return _error(await _start_failure(job, kernel_python))
        if reply.cancelled:
            return ToolOutcome(content=[TextPart("Cell cancelled")], is_error=True)
        if reply.gone:
            return _error(
                "The Python kernel ended while running the cell: the cell ignored its "
                "interrupt or was stuck in C code, or the kernel crashed. Everything "
                "defined so far is gone; the next call starts a fresh kernel."
            )
        if reply.answer is None:
            return _error(reply.problem or "The Python kernel gave no answer.")
        answer = reply.answer
        if answer.get("busy"):
            return _error(
                f"The Python kernel is busy with another cell (cell {answer.get('cell')}, "
                f"running for {answer.get('seconds')} seconds), perhaps one being interrupted. "
                "Call again in a moment. Only if it stays busy, call with `restart: true`, "
                "which ends that cell and loses every variable."
            )
        return _outcome(answer, notes, ctx, timeout, monotonic() - started_at)

    return ipython


@dataclass(frozen=True, slots=True)
class _Reply:
    answer: dict[str, object] | None = None
    no_kernel: bool = False
    gone: bool = False
    cancelled: bool = False
    problem: str | None = None


async def _client(
    ctx: ToolCallContext,
    argv: list[str],
    request: bytes,
    timeout: float,
    env: Mapping[str, str] | None,
) -> _Reply:
    """Run the kernel's client in the workspace, stopping it if the call is cancelled."""
    stdout: ListSink[bytes] = ListSink(max_bytes=_REPLY_BYTES)
    stderr: ListSink[bytes] = ListSink(max_bytes=1024 * 1024)
    spec = ExecSpec(argv=argv, stdin=request, env=env, timeout=timeout)
    process = await ctx.workspace.exec(spec, stdout, stderr=stderr)
    finished = asyncio.ensure_future(process.wait())
    cancel_asked = asyncio.ensure_future(ctx.cancel.wait())
    try:
        await asyncio.wait({finished, cancel_asked}, return_when=asyncio.FIRST_COMPLETED)
        cancelled = not finished.done()
        if cancelled:
            await process.kill()
        status: ExecStatus = await finished
    finally:
        cancel_asked.cancel()
        if not finished.done():
            finished.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await finished
    if cancelled:
        return _Reply(cancelled=True)
    if status.exit_code == NO_KERNEL:
        return _Reply(no_kernel=True)
    if status.exit_code == KERNEL_GONE:
        return _Reply(gone=True)
    text = b"".join(stdout.items).decode("utf-8", "replace")
    for line in reversed(text.splitlines()):
        if line.startswith(REPLY_PREFIX):
            return _Reply(answer=json.loads(line[len(REPLY_PREFIX) :]))
    problem = b"".join(stderr.items).decode("utf-8", "replace").strip()
    if status.timed_out:
        problem = (
            f"The Python kernel did not answer within {timeout:g} seconds, even after "
            "interrupting the cell. Call again with `restart: true` to start a fresh kernel."
        )
    return _Reply(problem=problem or f"The kernel's client exited with code {status.exit_code}.")


async def _start_failure(job: Job, python: str) -> str:
    """Why a kernel the tool started never answered, from its job's log."""
    with contextlib.suppress(Exception):
        await job.wait(timeout=1.0)
    log = ""
    with contextlib.suppress(Exception):
        log = (await job.tail(max_bytes=4000)).data.decode("utf-8", "replace").strip()
    with contextlib.suppress(Exception):
        await job.kill(how="kill")
    said = f" It said:\n{log}" if log else ""
    return f"The Python kernel (started with `{python}`) did not come up.{said}"


def _error(text: str) -> ToolOutcome:
    return ToolOutcome(content=[TextPart(text)], is_error=True)


def _outcome(
    answer: Mapping[str, object],
    notes: list[str],
    ctx: ToolCallContext,
    timeout: float,
    seconds: float,
) -> ToolOutcome:
    parts = [str(answer.get(key) or "") for key in ("output", "result", "error")]
    text = "\n".join(part.rstrip("\n") for part in parts if part) or NO_OUTPUT
    reason = answer.get("reason")
    if answer.get("interrupted"):
        if reason == "timeout":
            text = append_status_block(
                text,
                f"Cell interrupted after its {timeout:g}-second timeout; the kernel kept its "
                "state. Pass a larger `timeout` if the work needs longer.",
            )
        else:
            text = append_status_block(text, "Cell interrupted; the kernel kept its state.")
    images: list[ImagePart] = []
    raw_images = answer.get("images")
    for data in raw_images if isinstance(raw_images, list) else ():
        image, note = _image(str(data), ctx)
        if image is not None:
            images.append(image)
        if note:
            text = append_status_block(text, note)
    for note in notes:
        text = f"{note}\n\n{text}"
    return ToolOutcome(
        content=[TextPart(text), *images],
        is_error=bool(answer.get("error")),
        details={
            "kernel": str(answer.get("kernel", "")),
            "cell": cell if isinstance(cell := answer.get("cell"), int) else None,
            "interrupted": reason if isinstance(reason, str) else None,
            "images": len(images),
            "duration_seconds": round(seconds, 3),
        },
    )


def _image(data: str, ctx: ToolCallContext) -> tuple[ImagePart | None, str | None]:
    if not ctx.hints.accepts_images:
        return None, "An image was shown, but this model cannot see images."
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        return None, "An image was shown, but it could not be decoded."
    mime_type = detect_supported_image_mime_type(raw)
    if mime_type is None:
        return None, "An image was shown, but it is not a PNG, JPEG, GIF or WebP image."
    limit = ctx.hints.max_image_bytes
    processed = (
        process_image(raw, mime_type)
        if limit is None
        else process_image(raw, mime_type, max_bytes=limit)
    )
    if isinstance(processed, ImageProcessingFailure):
        return None, f"An image was shown, but it cannot be sent: {processed.message}."
    encoded = base64.b64encode(processed.data).decode("ascii")
    return ImagePart(data=encoded, mime_type=processed.mime_type), None


class ToolRegistry(Protocol):
    """What `setup_executor` needs of the API an extension's is handed."""

    def register_tool(self, spec: ToolSpec, execute: ToolExecute) -> None: ...


def setup_executor(tau: ToolRegistry) -> None:
    """Register the `ipython` tool where the session's commands run.

    The entry point of `tau_coding.ipython_extension`, defined here so that an
    executor process that has `tau_exec` and not `tau_coding`, as a sandbox's
    has, can import it. ``TAU_IPYTHON_PYTHON`` is read where the tool runs: in
    a sandbox, the executor's environment, which has none of the host's.
    """
    python = os.environ.get(PYTHON_ENV, "").strip() or None
    tau.register_tool(ipython_tool_spec(), ipython_tool(python=python))


__all__ = [
    "DEFAULT_CELL_TIMEOUT_SECONDS",
    "NO_OUTPUT",
    "ipython_tool",
    "ipython_tool_spec",
    "kernel_source",
    "setup_executor",
]
