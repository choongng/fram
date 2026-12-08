"""The `ipython` tool, over a real local workspace and a real Python kernel."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import tau_exec.ipython_tool as ipython_tool_module
from tau_exec import LocalWorkspace, ModelHints, TextPart, ToolCallContext, ToolOutcome
from tau_exec.ipython_kernel import KERNEL_GONE, NO_IPYTHON, NO_KERNEL, REPLY_PREFIX
from tau_exec.ipython_tool import complete, ipython_tool, ipython_tool_spec, stop_kernel

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the kernel needs Unix sockets")

KERNEL = Path(__file__).parents[1] / "src" / "tau_exec" / "ipython_kernel.py"
# The smallest valid PNG: one transparent pixel.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def workspace(tmp_path: Path) -> AsyncIterator[LocalWorkspace]:
    space = LocalWorkspace(tmp_path / "root", state_dir=tmp_path / "state")
    (tmp_path / "root").mkdir()
    try:
        yield space
    finally:
        await space.aclose()


def _ctx(workspace: LocalWorkspace, *, images: bool = True) -> ToolCallContext:
    hints = ModelHints(accepts_images=images, max_image_bytes=None, keep_copy_over_bytes=1_000_000)
    return ToolCallContext(workspace=workspace, tool_call_id="call-1", hints=hints)


def _text(outcome: ToolOutcome) -> str:
    return "".join(part.text for part in outcome.content if isinstance(part, TextPart))


# -- the tool ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_variables_persist_from_one_call_to_the_next(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)

    first = await run({"code": "x = 20\nprint('set')"}, _ctx(workspace))
    second = await run({"code": "x * 2 + 2"}, _ctx(workspace))

    assert _text(first).startswith("Started a new Python kernel")
    assert "set" in _text(first)
    assert _text(second) == "42"
    assert not second.is_error
    assert isinstance(second.details, dict)
    assert second.details["cell"] == 2


@pytest.mark.anyio
async def test_a_cell_runs_from_the_workspace_root(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)
    root = (await workspace.info()).root

    outcome = await run({"code": "import os\nos.getcwd()"}, _ctx(workspace))

    assert _text(outcome).endswith(repr(os.path.realpath(root)))


@pytest.mark.anyio
async def test_an_exception_is_an_error_with_its_traceback(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)

    outcome = await run({"code": "print('before')\n1 / 0"}, _ctx(workspace))

    assert outcome.is_error
    assert "before" in _text(outcome)
    assert "Cell In[1], line 2" in _text(outcome)
    assert "ZeroDivisionError" in _text(outcome)


@pytest.mark.anyio
async def test_shell_lines_and_the_bash_helper(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)

    outcome = await run(
        {"code": "!echo from-the-shell\nr = bash('echo captured; exit 3')\n(str(r), r.code)"},
        _ctx(workspace),
    )

    assert "from-the-shell" in _text(outcome)
    assert "('captured\\n', 3)" in _text(outcome)


@pytest.mark.anyio
async def test_a_cell_past_its_timeout_is_interrupted_and_the_kernel_keeps_its_state(
    workspace: LocalWorkspace,
) -> None:
    run = ipython_tool(python=sys.executable)
    await run({"code": "kept = 'yes'"}, _ctx(workspace))

    slow = await run({"code": "import time\ntime.sleep(30)", "timeout": 0.5}, _ctx(workspace))
    after = await run({"code": "kept"}, _ctx(workspace))

    assert slow.is_error
    assert "KeyboardInterrupt" in _text(slow)
    assert "0.5-second timeout" in _text(slow)
    assert _text(after) == "'yes'"


@pytest.mark.anyio
async def test_a_cancelled_call_interrupts_its_cell(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)
    await run({"code": "kept = 1"}, _ctx(workspace))
    ctx = _ctx(workspace)

    call = asyncio.ensure_future(run({"code": "import time\ntime.sleep(30)"}, ctx))
    await asyncio.sleep(1.0)
    ctx.cancel.set()
    cancelled = await asyncio.wait_for(call, 10)
    after = await run({"code": "kept + 1"}, _ctx(workspace))

    assert cancelled.is_error
    assert _text(cancelled) == "Cell cancelled"
    assert _text(after) == "2"


@pytest.mark.anyio
async def test_restart_starts_a_fresh_kernel(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)
    await run({"code": "gone = 1"}, _ctx(workspace))

    outcome = await run({"code": "'gone' in globals()", "restart": True}, _ctx(workspace))

    assert _text(outcome).startswith("Started a fresh Python kernel, as asked.")
    assert _text(outcome).endswith("False")


@pytest.mark.anyio
async def test_a_kernel_gone_idle_is_replaced_and_the_model_told(
    workspace: LocalWorkspace,
) -> None:
    run = ipython_tool(python=sys.executable, idle_seconds=0.5)
    await run({"code": "gone = 1"}, _ctx(workspace))
    await asyncio.sleep(2.5)

    after = await run({"code": "'gone' in globals()"}, _ctx(workspace))

    assert _text(after).startswith("Started a new Python kernel")
    assert _text(after).endswith("False")


@pytest.mark.anyio
async def test_an_image_shown_reaches_a_model_that_sees_images(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)
    (Path((await workspace.info()).root) / "pixel.png").write_bytes(PIXEL)

    seen = await run({"code": "show('pixel.png')"}, _ctx(workspace))
    unseen = await run({"code": "show('pixel.png')"}, _ctx(workspace, images=False))

    assert [part.mime_type for part in seen.content[1:]] == ["image/png"]  # type: ignore[union-attr]
    assert len(unseen.content) == 1
    assert "this model cannot see images" in _text(unseen)


@pytest.mark.anyio
async def test_a_kernel_that_cannot_start_says_why(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python="/bin/false")

    outcome = await run({"code": "1"}, _ctx(workspace))

    assert outcome.is_error


def _wrapper(path: Path, *flags: str) -> Path:
    """A Python at `path` that runs the tests' Python with `flags`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec {sys.executable} {" ".join(flags)} "$@"\n')
    path.chmod(0o755)
    return path


@pytest.mark.anyio
async def test_a_python_without_ipython_says_what_to_install(
    workspace: LocalWorkspace, tmp_path: Path
) -> None:
    bare = _wrapper(tmp_path / "bare" / "python", "-S")  # -S: no site-packages, no IPython.

    named = await ipython_tool(python=str(bare))({"code": "1"}, _ctx(workspace))

    assert named.is_error
    assert "IPython is not installed" in _text(named)
    assert "uv add --dev ipython" in _text(named)


@pytest.mark.anyio
async def test_the_projects_virtual_environment_is_preferred(
    workspace: LocalWorkspace, tmp_path: Path
) -> None:
    venv = _wrapper(tmp_path / "root" / ".venv" / "bin" / "python")

    outcome = await ipython_tool()(
        {"code": "import sys; sys.argv, sys.executable"}, _ctx(workspace)
    )

    assert not outcome.is_error, _text(outcome)
    assert sys.executable in _text(outcome)
    assert venv.exists()


@pytest.mark.anyio
async def test_no_python_with_ipython_lists_what_was_tried(
    workspace: LocalWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _wrapper(tmp_path / "root" / ".venv" / "bin" / "python", "-S")
    monkeypatch.setattr(ipython_tool_module, "PYTHON_CANDIDATES", (".venv/bin/python",))

    outcome = await ipython_tool()({"code": "1"}, _ctx(workspace))

    assert outcome.is_error
    text = _text(outcome)
    assert "`.venv/bin/python`" in text
    assert "apt install python3-ipython" in text
    assert "TAU_IPYTHON_PYTHON" in text


@pytest.mark.anyio
async def test_the_kernel_completes_what_cells_defined(workspace: LocalWorkspace) -> None:
    assert await complete(workspace, "x", 1) is None  # No kernel yet, and none started.
    await ipython_tool(python=sys.executable)(
        {"code": "alpha_one = alpha_two = 1"}, _ctx(workspace)
    )

    names = await complete(workspace, "y = alpha_ + 1", 10)
    magics = await complete(workspace, "%timei", 6)

    assert names is not None and (names.start, names.end) == (4, 10)
    assert names.matches == (("alpha_one", "variable"), ("alpha_two", "variable"))
    assert magics is not None and ("%timeit", "magic") in magics.matches


def _fake_kernel(state: Path, reply: dict[str, object]) -> None:
    """A kernel folder whose recorded Python is a script that answers `reply`."""
    folder = state / "ipython"
    folder.mkdir(parents=True)
    (folder / "kernel.pid").write_text("1")
    answer = folder / "answer"
    answer.write_text(f"#!/bin/sh\necho '{REPLY_PREFIX}{json.dumps(reply)}'\n")
    answer.chmod(0o755)
    (folder / "kernel.python").write_text(f"{answer}\n")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("start", "end", "kept"),
    [(1, 3, True), (3, 3, True), (-1, 3, False), (2, 1, False), (3, 9, False), (0, 2, False)],
)
async def test_a_completion_must_be_a_span_around_the_cursor(
    workspace: LocalWorkspace, tmp_path: Path, start: int, end: int, kept: bool
) -> None:
    """Asked through the Python the kernel recorded, whatever the caller's."""
    match = {"text": "abc", "type": "variable"}
    _fake_kernel(tmp_path / "state", {"start": start, "end": end, "matches": [match]})

    found = await complete(workspace, "x.abc", 3)

    if kept:
        assert found is not None and (found.start, found.end) == (start, end)
        assert found.matches == (("abc", "variable"),)
    else:
        assert found is None


def test_the_spec_names_its_default_timeout() -> None:
    spec = ipython_tool_spec(default_timeout=45)

    assert spec.name == "ipython"
    assert spec.execution_mode == "sequential"
    assert "45 seconds" in spec.description


# -- the kernel script on its own ----------------------------------------------------------


@pytest.fixture
def kernel(tmp_path: Path) -> Iterator[Path]:
    folder = tmp_path / "k"
    process = subprocess.Popen(
        [
            sys.executable,
            str(KERNEL),
            "kernel",
            "--dir",
            str(folder),
            "--idle",
            "60",
            "--escalate",
            "1",
        ],
        stdout=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        yield folder
    finally:
        process.kill()
        process.wait()


def _ask(
    folder: Path, request: dict[str, object], wait: float = 10
) -> tuple[int, dict[str, object]]:
    done = subprocess.run(
        [sys.executable, str(KERNEL), "run", "--dir", str(folder), "--wait", f"{wait:g}"],
        input=json.dumps(request).encode(),
        capture_output=True,
        check=False,
        timeout=60,
    )
    line = done.stdout.decode()
    reply: dict[str, object] = (
        json.loads(line[len(REPLY_PREFIX) :]) if line.startswith(REPLY_PREFIX) else {}
    )
    return done.returncode, reply


def test_no_kernel_is_its_own_exit_code(tmp_path: Path) -> None:
    assert _ask(tmp_path / "none", {"code": "1"}, wait=0) == (NO_KERNEL, {})


def test_output_from_c_and_from_commands_is_captured_in_order(kernel: Path) -> None:
    code = "import os\nprint('one', flush=True)\nos.system('echo two')\nprint('three')"

    _, reply = _ask(kernel, {"code": code})

    assert reply["output"] == "one\ntwo\nthree\n"


def test_top_level_await_and_the_last_value(kernel: Path) -> None:
    _, reply = _ask(kernel, {"code": "import asyncio\nawait asyncio.sleep(0)\n_ = 5\n_ + 1"})

    assert reply["result"] == "6"


def test_a_shell_line_inside_a_string_is_left_alone(kernel: Path) -> None:
    _, reply = _ask(kernel, {"code": 'text = """\n!not a command\n"""\ntext'})

    assert reply["result"] == "'\\n!not a command\\n'"


def test_ipython_syntax_works(kernel: Path) -> None:
    _, timed = _ask(kernel, {"code": "%timeit -n1 -r1 sum(range(10))"})
    _, captured = _ask(kernel, {"code": "lines = !printf 'a\\nb'\nlines"})
    _, missing = _ask(kernel, {"code": "%no_such_magic"})

    assert "per loop" in str(timed["output"])
    assert captured["result"] == "['a', 'b']"
    assert "UsageError" in str(missing["error"])


def test_input_and_breakpoint_fail_at_once(kernel: Path) -> None:
    _, asked = _ask(kernel, {"code": "input('name? ')"})
    _, stopped = _ask(kernel, {"code": "breakpoint()"})

    assert "nobody is at the keyboard" in str(asked["error"])
    assert "nobody is at the keyboard" in str(stopped["error"])


def test_rich_displays_send_images_and_print_text(kernel: Path) -> None:
    code = (
        "import base64\n"
        "from IPython.display import Image, display\n"
        f"png = base64.b64decode({base64.b64encode(PIXEL).decode()!r})\n"
        "display(Image(data=png))\n"
        "display('shown')\n"
        "Image(data=png)"
    )

    _, reply = _ask(kernel, {"code": code})

    assert reply["error"] is None
    assert reply["output"] == "'shown'\n"
    # The same image twice is shown once.
    assert reply["images"] == [base64.b64encode(PIXEL).decode()]
    assert reply["result"] == "<IPython.core.display.Image object>"


def test_changed_modules_are_reloaded(kernel: Path, tmp_path: Path) -> None:
    module = tmp_path / "reloaded_module.py"
    module.write_text("def answer():\n    return 1\n")
    _ask(kernel, {"code": f"import sys\nsys.path.insert(0, {str(tmp_path)!r})"})
    _, before = _ask(kernel, {"code": "import reloaded_module\nreloaded_module.answer()"})
    module.write_text("def answer():\n    return 2\n")
    os.utime(module, (module.stat().st_atime, module.stat().st_mtime + 5))

    _, after = _ask(kernel, {"code": "reloaded_module.answer()"})

    assert (before["result"], after["result"]) == ("1", "2")


def test_a_second_cell_while_one_runs_is_told_the_kernel_is_busy(kernel: Path) -> None:
    slow = subprocess.Popen(
        [sys.executable, str(KERNEL), "run", "--dir", str(kernel), "--wait", "10"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    assert slow.stdin is not None
    started = kernel.parent / "started"
    code = f"import time\nopen({str(started)!r}, 'w').close()\ntime.sleep(3)"
    slow.stdin.write(json.dumps({"code": code}).encode())
    slow.stdin.close()
    reply: dict[str, object] = {}
    try:
        deadline = time.monotonic() + 30
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        _, reply = _ask(kernel, {"code": "1"})
        _, completion = _ask(kernel, {"op": "complete", "code": "tim", "cursor": 3})
        assert reply.get("busy") is True, reply
        assert completion.get("busy") is True, completion
        assert "matches" not in completion
    finally:
        slow.wait()


def test_a_cell_that_ignores_its_interrupt_ends_the_kernel(kernel: Path) -> None:
    code = "import time\ntry:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    time.sleep(60)"

    status, reply = _ask(kernel, {"code": code, "timeout": 0.2})

    assert (status, reply) == (KERNEL_GONE, {})
    assert _ask(kernel, {"code": "1"}, wait=0)[0] == NO_KERNEL


def test_a_wrapped_comparison_is_not_a_shell_line(kernel: Path) -> None:
    code = "a, b = 1, 2\nok = (a\n      != b)\nalso = a \\\n  != b\n!echo shell\n(ok, also)"

    _, reply = _ask(kernel, {"code": code})

    assert reply["error"] is None
    assert reply["output"] == "shell\n"
    assert reply["result"] == "(True, True)"


def test_a_bang_inside_a_multi_line_string_is_text(kernel: Path) -> None:
    code = 'n = 1\nplain = """\n!echo no\n"""\nformed = f"""\n!echo {n}\n"""\n(plain, formed)'

    _, reply = _ask(kernel, {"code": code})

    assert reply["error"] is None
    assert reply["result"] == repr(("\n!echo no\n", "\n!echo 1\n"))


def test_c_code_writing_much_while_holding_the_lock_is_not_stuck(
    kernel: Path,
) -> None:
    code = "import ctypes\nctypes.PyDLL(None).write(1, b'x' * 200000, 200000)"

    _, reply = _ask(kernel, {"code": code, "timeout": 5})

    assert reply["output"] == "x" * 200000
    assert not reply.get("interrupted")


def test_a_cell_printing_forever_is_cut_back_as_it_goes(kernel: Path) -> None:
    code = "import sys\nfor _ in range(30000): sys.stdout.write('y' * 1000)"

    _, reply = _ask(kernel, {"code": code})

    output = str(reply["output"])
    assert "bytes of output cut" in output
    assert output.endswith("y" * 1000)


def test_output_past_the_cap_keeps_its_head_and_tail(kernel: Path) -> None:
    from tau_exec.ipython_kernel import OUTPUT_CAP

    code = (
        "import sys\nprint('first')\n"
        "for _ in range(4000): sys.stdout.write('x' * 1000)\nprint('last')"
    )

    _, reply = _ask(kernel, {"code": code})

    output = str(reply["output"])
    assert output.startswith("first\n") and output.endswith("last\n")
    assert "bytes of output cut" in output
    assert len(output) < OUTPUT_CAP + 200
    assert reply["output_cut"] == 4_000_000 + len("first\nlast\n") - OUTPUT_CAP


def test_a_cell_stuck_in_c_code_is_ended_by_its_client(kernel: Path) -> None:
    """`sum(range(...))` holds the interpreter lock, so the kernel's own
    threads cannot interrupt it: the client kills the kernel instead."""
    status, reply = _ask(kernel, {"code": "sum(range(10**11))", "timeout": 0.2}, wait=10)

    assert (status, reply) == (KERNEL_GONE, {})
    assert _ask(kernel, {"code": "1"}, wait=0)[0] == NO_KERNEL


def test_restart_ends_a_stuck_kernel_and_what_it_left_running(kernel: Path) -> None:
    _, reply = _ask(kernel, {"code": "bash('sleep 300 > /dev/null 2>&1 & echo $!').strip()"})
    sleeper = int(str(reply["result"]).strip("'"))
    stuck = subprocess.Popen(
        [sys.executable, str(KERNEL), "run", "--dir", str(kernel)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    assert stuck.stdin is not None
    stuck.stdin.write(json.dumps({"code": "sum(range(10**11))", "timeout": 600}).encode())
    stuck.stdin.close()
    try:
        time.sleep(1.0)
        done = subprocess.run(
            [sys.executable, str(KERNEL), "restart", "--dir", str(kernel)],
            capture_output=True,
            check=False,
            timeout=20,
        )
        assert done.stdout.decode().strip() == "stopped"
        assert stuck.wait(timeout=10) == KERNEL_GONE
    finally:
        stuck.kill()
        stuck.wait()
    for _ in range(50):
        if not Path(f"/proc/{sleeper}").exists():
            break
        time.sleep(0.1)
    assert not Path(f"/proc/{sleeper}").exists()


def test_a_command_left_in_the_background_does_not_hold_its_cell(kernel: Path) -> None:
    code = "out = bash('sleep 30 & echo started')\nlines = !sleep 30 & echo also\n(out, lines)"

    _, reply = _ask(kernel, {"code": code, "timeout": 20})

    assert reply["result"] == "(started, ['also'])"
    assert float(str(reply["seconds"])) < 10


def test_a_slow_completion_does_not_hold_the_kernel(kernel: Path) -> None:
    from tau_exec.ipython_kernel import COMPLETE_SECONDS

    slow = "class Slow:\n    def __dir__(self):\n        while True:\n            pass\ns = Slow()"
    _ask(kernel, {"code": slow})

    began = time.monotonic()
    _, stopped = _ask(kernel, {"op": "complete", "code": "s.", "cursor": 2})
    took = time.monotonic() - began
    _, after = _ask(kernel, {"code": "1 + 1"})
    _, again = _ask(kernel, {"op": "complete", "code": "len", "cursor": 3})

    assert stopped["matches"] == [] and "more than" in str(stopped["error"])
    assert took < COMPLETE_SECONDS + 5
    assert after["result"] == "2"
    # Stopped, not left running: completion works again.
    assert "len" in [match["text"] for match in again["matches"]]  # type: ignore[attr-defined, index]


def test_a_kernel_records_its_pid_and_python_and_takes_its_pid_away(tmp_path: Path) -> None:
    folder = tmp_path / "k"
    bare = _wrapper(tmp_path / "bare" / "python", "-S")  # No IPython: it exits at once.

    done = subprocess.run(
        [str(bare), str(KERNEL), "kernel", "--dir", str(folder)],
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert done.returncode == NO_IPYTHON
    assert (folder / "kernel.python").read_text() == sys.executable
    assert not (folder / "kernel.pid").exists()


def test_restart_does_not_kill_a_process_a_stale_pid_names(tmp_path: Path) -> None:
    """A kernel killed outright leaves its pid behind, and the pid may be
    reused; another kernel holding the lock does not make it a kernel's."""
    import fcntl

    folder = tmp_path / "k"
    folder.mkdir()
    stranger = subprocess.Popen(["sleep", "60"])
    try:
        (folder / "kernel.pid").write_text(str(stranger.pid))
        with open(folder / "kernel.lock", "w") as lock:
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # As a kernel starting up.
            subprocess.run(
                [sys.executable, str(KERNEL), "restart", "--dir", str(folder)],
                capture_output=True,
                check=False,
                timeout=30,
            )
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


# -- starting over ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_stopping_a_workspace_with_no_kernel_does_nothing(
    workspace: LocalWorkspace,
) -> None:
    assert await stop_kernel(workspace) is False


@pytest.mark.anyio
async def test_a_stopped_kernel_is_replaced_by_an_empty_one(workspace: LocalWorkspace) -> None:
    run = ipython_tool(python=sys.executable)
    await run({"code": "kept = 1"}, _ctx(workspace))

    assert await stop_kernel(workspace) is True
    after = await run({"code": "'kept' in globals()"}, _ctx(workspace))

    assert _text(after).startswith("Started a new Python kernel")
    assert _text(after).endswith("False")


class _Loop:
    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}

    def on(self, event: str, handler: Any) -> None:
        self.handlers[event] = handler

    def register_prompt_prefix(self, prefix: str, handler: Any, **_: Any) -> None:
        self.handlers[prefix] = handler


@pytest.mark.anyio
@pytest.mark.parametrize(("reason", "kept"), [("new", "False"), ("resume", "True")])
async def test_the_extension_ends_the_kernel_for_a_new_conversation_only(
    workspace: LocalWorkspace, monkeypatch: pytest.MonkeyPatch, reason: str, kept: str
) -> None:
    from tau_coding import ipython_extension
    from tau_coding.extensions import SessionStartEvent

    # Read where the tool runs, not here: in a sandbox this path is the
    # host's. Ending the kernel runs the Python the kernel recorded.
    monkeypatch.setenv(ipython_tool_module.PYTHON_ENV, "/no/such/python")
    loop = _Loop()
    ipython_extension.setup_loop(loop)  # type: ignore[arg-type]
    run = ipython_tool(python=sys.executable)
    await run({"code": "kept = 1"}, _ctx(workspace))

    context = SimpleNamespace(workspace=workspace)
    await loop.handlers["session_start"](SessionStartEvent(reason=reason), context)  # type: ignore[arg-type]

    after = await run({"code": "'kept' in globals()"}, _ctx(workspace))
    assert _text(after).endswith(kept)
