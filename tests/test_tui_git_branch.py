"""The session chrome's git branch, asked of the session's workspace."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tau_coding.tui.git_branch import NO_GIT_BRANCH, WorkspaceGitBranch
from tau_exec import ExecSpec, Process, Sink
from tau_exec.testing import FAKE_ROOT, FakeExecResult, FakeWorkspace

pytestmark = pytest.mark.anyio

GIT = ("git", "branch", "--show-current")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _HeldGit(FakeWorkspace):
    """A workspace whose git reads the branch, then waits at a gate to be let go."""

    def __init__(self) -> None:
        super().__init__()
        self.branch = "main"
        self.gates: list[asyncio.Event] = []

    async def exec(self, spec: ExecSpec, output: Sink[bytes]) -> Process:
        self.script(GIT, output=f"{self.branch}\n")
        gate = asyncio.Event()
        self.gates.append(gate)
        await gate.wait()
        return await super().exec(spec, output)

    async def gate(self, number: int) -> asyncio.Event:
        """Return the gate the check of that number waits at, once it is there."""
        while len(self.gates) <= number:
            await asyncio.sleep(0)
        return self.gates[number]


async def test_the_branch_is_unknown_until_git_has_answered() -> None:
    workspace = FakeWorkspace()
    workspace.script(GIT, output="main\n")
    changes: list[None] = []
    watch = WorkspaceGitBranch(workspace, on_change=lambda: changes.append(None))

    assert watch.current() == NO_GIT_BRANCH
    await watch.wait()

    assert watch.current() == "main"
    assert changes == [None]
    assert [spec.argv for spec in workspace.exec_calls] == [GIT]
    assert not Path(FAKE_ROOT).exists()
    watch.close()


async def test_git_is_asked_again_only_when_the_answer_is_old() -> None:
    workspace = FakeWorkspace()
    branches = iter(["main", "feature"])

    def answer(spec: ExecSpec) -> FakeExecResult:
        return FakeExecResult(output=f"{next(branches)}\n".encode())

    workspace.script(GIT, answer)
    now = [0.0]
    watch = WorkspaceGitBranch(workspace, recheck_seconds=5.0, clock=lambda: now[0])
    watch.current()
    await watch.wait()

    assert [watch.current() for _ in range(3)] == ["main"] * 3
    await watch.wait()
    assert len(workspace.exec_calls) == 1

    now[0] = 6.0
    assert watch.current() == "main"
    await watch.wait()
    assert watch.current() == "feature"
    assert len(workspace.exec_calls) == 2
    watch.close()


async def test_a_branch_switched_while_nothing_draws_is_picked_up() -> None:
    workspace = FakeWorkspace()
    branch = ["main"]
    workspace.script(GIT, lambda spec: FakeExecResult(output=f"{branch[0]}\n".encode()))
    changed = asyncio.Event()
    watch = WorkspaceGitBranch(workspace, on_change=changed.set, recheck_seconds=0.01)
    watch.current()
    await watch.wait()
    changed.clear()

    # Several checks pass with the same answer. None of them tells anyone, and
    # nobody asks for the branch again, yet the watch goes on.
    while len(workspace.exec_calls) < 4:
        await asyncio.sleep(0.01)
    assert not changed.is_set()
    branch[0] = "feature"
    await asyncio.wait_for(changed.wait(), timeout=5)

    assert watch.current() == "feature"
    watch.close()


async def test_a_question_during_a_check_is_answered_by_one_more_check() -> None:
    workspace = _HeldGit()
    watch = WorkspaceGitBranch(workspace, recheck_seconds=60.0)
    watch.current()
    first = await workspace.gate(0)

    # The check under way read "main" before the branch was switched.
    workspace.branch = "feature"
    watch.current()
    first.set()
    (await workspace.gate(1)).set()
    await watch.wait()

    assert watch.current() == "feature"
    assert len(workspace.gates) == 2
    watch.close()


async def test_questions_during_the_follow_up_check_start_no_other() -> None:
    workspace = _HeldGit()
    watch = WorkspaceGitBranch(workspace, recheck_seconds=60.0)
    watch.current()
    first = await workspace.gate(0)
    watch.current()
    first.set()
    second = await workspace.gate(1)

    # A busy screen keeps asking. Git is not run without pause for it.
    watch.current()
    second.set()
    await watch.wait()
    await asyncio.sleep(0.01)

    assert len(workspace.gates) == 2
    watch.close()


async def test_a_check_nobody_asked_during_is_not_followed() -> None:
    workspace = _HeldGit()
    watch = WorkspaceGitBranch(workspace, recheck_seconds=60.0)
    watch.current()
    (await workspace.gate(0)).set()
    await watch.wait()
    await asyncio.sleep(0.01)

    assert len(workspace.gates) == 1
    watch.close()


async def test_the_watch_stops_when_it_is_closed() -> None:
    workspace = FakeWorkspace()
    workspace.script(GIT, output="main\n")
    watch = WorkspaceGitBranch(workspace, recheck_seconds=0.01)
    watch.current()
    await watch.wait()
    watch.close()
    asked = len(workspace.exec_calls)

    await asyncio.sleep(0.05)

    assert len(workspace.exec_calls) == asked


WARNING = "warning: unable to access '/etc/gitconfig': Permission denied"


@pytest.mark.parametrize(
    ("output", "branch"),
    [
        (f"{WARNING}\nmain\n\n", "main"),
        (f"main\n{WARNING}\n", "main"),
        (f"{WARNING}\nfeature/x\nhint: see the manual\n", "feature/x"),
        # A detached HEAD prints no name, so a warning alone is no branch.
        (f"{WARNING}\n", NO_GIT_BRANCH),
        ("fatal error\n", NO_GIT_BRANCH),
    ],
)
async def test_the_branch_is_the_line_that_could_be_a_name(output: str, branch: str) -> None:
    workspace = FakeWorkspace()
    workspace.script(GIT, output=output)
    watch = WorkspaceGitBranch(workspace)
    watch.current()
    await watch.wait()

    assert watch.current() == branch
    watch.close()


@pytest.mark.parametrize("exit_code", [1, 128])
async def test_no_repository_means_no_branch(exit_code: int) -> None:
    workspace = FakeWorkspace()
    workspace.script(GIT, output="fatal: not a git repository\n", exit_code=exit_code)
    watch = WorkspaceGitBranch(workspace)
    watch.current()
    await watch.wait()

    assert watch.current() == NO_GIT_BRANCH
    watch.close()


async def test_a_detached_head_and_a_workspace_without_git_mean_no_branch() -> None:
    detached = FakeWorkspace()
    detached.script(GIT, output="")
    without_git = FakeWorkspace()
    for workspace in (detached, without_git):
        watch = WorkspaceGitBranch(workspace)
        watch.current()
        await watch.wait()
        assert watch.current() == NO_GIT_BRANCH
        watch.close()


async def test_a_closed_watch_asks_nothing() -> None:
    workspace = FakeWorkspace()
    workspace.script(GIT, output="main\n")
    watch = WorkspaceGitBranch(workspace)
    watch.close()

    assert watch.current() == NO_GIT_BRANCH
    assert workspace.exec_calls == []
