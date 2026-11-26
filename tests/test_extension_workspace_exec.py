"""An extension runs a command through `context.workspace` with names from
`tau_coding.extensions` alone."""

from __future__ import annotations

from pathlib import Path

import pytest

from tau_coding.extensions import ExecSpec, ExecStatus, ListSink, Workspace, run, run_split
from tau_exec import LocalWorkspace

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_an_extension_runs_a_command_with_its_streams_apart(tmp_path: Path) -> None:
    workspace: Workspace = LocalWorkspace(tmp_path, state_dir=tmp_path / ".state")
    try:
        spec = ExecSpec(
            command='echo "${HOME-gone}"; echo err >&2',
            unset=("HOME",),
            contained=True,
            scratch=True,
        )
        stdout, stderr, status = await run_split(workspace, spec)
        merged, _ = await run(workspace, spec)
        sink: ListSink[bytes] = ListSink()
        process = await workspace.exec(ExecSpec(argv=["true"]), sink, stderr=ListSink())
        ended = await process.wait()
    finally:
        await workspace.aclose()

    assert (stdout, stderr) == (b"gone\n", b"err\n")
    assert isinstance(status, ExecStatus) and status.exit_code == 0
    assert sorted(merged.split()) == [b"err", b"gone"]
    assert (ended.exit_code, sink.ended) == (0, True)
