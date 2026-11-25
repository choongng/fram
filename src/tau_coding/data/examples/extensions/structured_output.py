"""Submit a final structured answer without an automatic follow-up model call.

Run: tau -e examples/extensions/structured_output.py
Then ask: "Summarize this repository and submit a structured output."
The result lives in the tool message's details; this example writes no external file.
"""

from collections.abc import Mapping

from tau_coding.extensions import ExecutorAPI
from tau_exec import TextPart, ToolCallContext, ToolInputError, ToolOutcome, ToolSpec

STRUCTURED_OUTPUT = ToolSpec(
    name="structured_output",
    label="Structured output",
    description="Submit a final structured answer. Call this alone as your last action.",
    parameters={
        "type": "object",
        "properties": {
            "headline": {"type": "string"},
            "summary": {"type": "string"},
            "actionItems": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["headline", "summary", "actionItems"],
    },
    prompt_snippet="Submit a final structured answer.",
    prompt_guidelines=(
        "For structured output, call structured_output alone as your final action.",
    ),
)


async def _submit(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
    del ctx
    # Tool parameters describe the model-facing schema. Validate inputs before
    # accepting a submission: failures must remain non-terminating tool errors.
    headline = arguments.get("headline")
    summary = arguments.get("summary")
    action_items = arguments.get("actionItems")
    if not isinstance(headline, str) or not isinstance(summary, str):
        raise ToolInputError("headline and summary must be strings")
    if not isinstance(action_items, list) or not all(
        isinstance(item, str) for item in action_items
    ):
        raise ToolInputError("actionItems must be a list of strings")
    return ToolOutcome(
        content=[
            TextPart(f"{headline}\n\n{summary}" + "".join(f"\n- {item}" for item in action_items))
        ],
        details={"headline": headline, "summary": summary, "actionItems": action_items},
        # The turn ends here: the model is not called again to read the result.
        terminate=True,
    )


def setup_executor(tau: ExecutorAPI) -> None:
    """Register a final-answer tool; the name itself has no special meaning."""
    tau.register_tool(STRUCTURED_OUTPUT, _submit)
