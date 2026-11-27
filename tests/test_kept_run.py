"""`run_kept`: a command an extension runs, kept and cut as a bash result is."""

from __future__ import annotations

import posixpath

import pytest

from tau_coding.extensions import BufferLimits, ExecSpec, KeptRun, run_kept
from tau_exec.kept_output import KEPT_OUTPUT_DIR
from tau_exec.testing import FAKE_STATE_DIR, FakeWorkspace

SMALL = BufferLimits(inline_chars=200, window_chars=120, window_lines=6)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _kept(name: str) -> str:
    return posixpath.join(FAKE_STATE_DIR, KEPT_OUTPUT_DIR, name)


@pytest.mark.anyio
async def test_a_passing_command_is_kept_whole_and_shown_whole() -> None:
    workspace = FakeWorkspace()
    workspace.script(["pytest", "-q"], output="3 passed\n")

    kept = await run_kept(workspace, ExecSpec(argv=["pytest", "-q"]), name="check-unit")

    assert isinstance(kept, KeptRun)
    assert kept.passed
    assert kept.exit_code == 0
    assert kept.output == "3 passed\n"
    assert kept.view == "3 passed\n"
    assert kept.kept_at == _kept("run-check-unit.txt")
    assert workspace.file_bytes(kept.kept_at) == b"3 passed\n"


@pytest.mark.anyio
async def test_any_command_that_fails_says_so_as_bash_does() -> None:
    workspace = FakeWorkspace()
    workspace.script(["sh", "-c", "echo boom; exit 1"], output="boom\n", exit_code=1)

    kept = await run_kept(
        workspace, ExecSpec(argv=["sh", "-c", "echo boom; exit 1"]), name="anything"
    )

    assert not kept.passed
    assert kept.exit_code == 1
    assert kept.view.startswith("boom")
    assert kept.view.rstrip().endswith("Command exited with code 1")


@pytest.mark.anyio
async def test_a_silent_command_reads_as_no_output() -> None:
    workspace = FakeWorkspace()
    workspace.script(["python3", "-m", "doctest", "contract.md"], output="")

    kept = await run_kept(
        workspace, ExecSpec(argv=["python3", "-m", "doctest", "contract.md"]), name="doctest"
    )

    assert kept.passed
    assert kept.output == ""
    assert kept.view == "(no output)"
    assert kept.kept_at is not None


@pytest.mark.anyio
async def test_long_output_keeps_both_ends_and_names_the_kept_copy() -> None:
    lines = [f"line {n}" for n in range(1, 101)]
    workspace = FakeWorkspace()
    workspace.script(["make", "test"], output="\n".join(lines) + "\n", exit_code=2)

    kept = await run_kept(workspace, ExecSpec(argv=["make", "test"]), name="t", limits=SMALL)

    assert kept.view.startswith("[Output cut: ")
    assert "line 1\n" in kept.view
    assert "Command exited with code 2" in kept.view
    assert "line 50\n" not in kept.view
    assert f"full output: {kept.kept_at}" in kept.view
    assert kept.output.count("\n") == 100


@pytest.mark.anyio
async def test_a_second_run_of_the_same_name_does_not_overwrite_the_first() -> None:
    workspace = FakeWorkspace()
    workspace.script(["true"], output="first")

    first = await run_kept(workspace, ExecSpec(argv=["true"]), name="same")
    workspace.script(["true"], output="second")
    second = await run_kept(workspace, ExecSpec(argv=["true"]), name="same")

    assert first.kept_at != second.kept_at
    assert first.kept_at is not None and second.kept_at is not None
    assert workspace.file_bytes(first.kept_at) == b"first"
    assert workspace.file_bytes(second.kept_at) == b"second"


@pytest.mark.anyio
async def test_a_failed_save_leaves_the_run_and_says_why() -> None:
    class Unwritable(FakeWorkspace):
        async def write_file(self, path: str, data: bytes, *, create_parents: bool = True):  # type: ignore[no-untyped-def]
            raise PermissionError("read-only")

    workspace = Unwritable()
    workspace.script(["true"], output="x" * 400)

    kept = await run_kept(workspace, ExecSpec(argv=["true"]), name="ro", limits=SMALL)

    assert kept.passed
    assert kept.kept_at is None
    assert "PermissionError" in kept.keep_failure
    assert "could not be saved (PermissionError: read-only)" in kept.view


@pytest.mark.anyio
async def test_a_timed_out_command_has_not_passed() -> None:
    workspace = FakeWorkspace()
    workspace.script(["sleep", "99"], hangs=True)

    kept = await run_kept(workspace, ExecSpec(argv=["sleep", "99"], timeout=0.05), name="slow")

    assert kept.timed_out
    assert not kept.passed
    assert "Command timed out after 0.05 seconds" in kept.view
