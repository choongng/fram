"""The tools that return a child's report ask Tau not to cut it."""

from pathlib import Path

import pytest
from test_extension import _load_runtime

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_report_tools_ask_tau_for_the_whole_result(
    tmp_path: Path,
) -> None:
    runtime = _load_runtime(tmp_path)

    declared = {
        tool.name: getattr(tool, "output_window", None)
        for tool in runtime.extension_tools
    }
    assert declared["agent"] == declared["get_subagent_result"] == "whole"
    del declared["agent"], declared["get_subagent_result"]
    assert set(declared.values()) <= {None, "ends"}
