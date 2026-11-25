"""Minimal Tau extension: one custom tool.

Install by copying into the `extensions/` folder of the agent's home, or run:

    tau -e examples/extensions/hello_tool.py
"""

from collections.abc import Mapping

from tau_coding.extensions import ExecutorAPI
from tau_exec import TextPart, ToolCallContext, ToolOutcome, ToolSpec

HELLO = ToolSpec(
    name="hello",
    label="hello",
    description="Greet someone by name.",
    parameters={
        "type": "object",
        "properties": {
            "who": {"type": "string", "description": "Who to greet."},
        },
    },
    prompt_snippet="Greet someone by name.",
)


async def _run_hello(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
    del ctx  # the workspace, the call's id and its cancel signal; unused here
    who = str(arguments.get("who", "world"))
    return ToolOutcome(content=[TextPart(f"Hello, {who}!")])


def setup_executor(tau: ExecutorAPI) -> None:
    """Register the hello tool where the session's commands and files are."""
    tau.register_tool(HELLO, _run_hello)
