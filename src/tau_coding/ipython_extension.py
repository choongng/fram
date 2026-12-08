"""The `ipython` tool as a package extension, for interactive sessions.

Installed with Fram but off by default (`tau_coding.optional_extensions`
entry point ``ipython``), since the kernel needs a Python the person has set up
for it. Switch it on with ``/extensions on ipython``.

The tool runs where the session's commands run (`setup_executor`, defined in
`tau_exec.ipython_tool` so that a sandbox's executor can import it), against
the session's workspace, so its kernel is a job of that workspace and ends
with it. ``TAU_IPYTHON_PYTHON`` names the Python that runs the kernel, read
where the tool runs (in a sandbox, the executor's environment, which has none
of the host's). Without it the tool takes the project's ``.venv/bin/python``
if that has IPython, else ``python3``; the kernel needs IPython 8 or later.

The kernel belongs to the workspace, not the conversation, so `/new` ends it
(`setup_loop`): a new conversation does not inherit the last one's variables.
Ending it and completing at the prompt run the kernel's client with the
Python the kernel recorded, a path of the workspace's.

The person can run cells in the same kernel from the prompt: `setup_loop`
registers the prompt prefix ``%``. ``%code`` runs ``code`` and adds the cell
and its output to the conversation, for the model to see, as ``!`` does for a
shell command. ``%%code`` runs it for the person alone: the cell is shown and
kept in the session, and never sent to the model. Either starts no turn, and
neither runs while the agent does.
"""

from __future__ import annotations

from rich.markup import escape

from tau_agent.tools import AgentToolResult, ToolReportedError
from tau_coding.extensions import (
    CustomMessageView,
    ExtensionContext,
    FrontendAPI,
    LoopAPI,
    MessageRenderOptions,
    PrefixedPrompt,
    PromptCompletion,
    PromptCompletionMatch,
    SessionStartEvent,
)
from tau_exec.ipython_tool import (
    NO_OUTPUT,
    complete,
    setup_executor,
    stop_kernel,
)

#: The `custom_type` of the messages ``%`` and ``%%`` add.
CELL_MESSAGE_TYPE = "ipython"
#: Seconds a cell the person runs may take. They stop it with Esc, as they
#: stop a turn, so the limit is only there for one left behind.
PERSON_CELL_TIMEOUT_SECONDS = 24 * 3600.0
#: Characters of a cell's output a message keeps: its head and its tail.
OUTPUT_LIMIT = 20_000
#: Lines of output the transcript shows before the row is expanded.
PREVIEW_LINES = 12


def setup_loop(tau: LoopAPI) -> None:
    """End the workspace's kernel on `/new`, and run ``%`` cells in it."""

    async def on_session_start(event: object, context: ExtensionContext) -> None:
        if isinstance(event, SessionStartEvent) and event.reason == "new":
            await stop_kernel(context.workspace)

    tau.on("session_start", on_session_start)

    async def run_cell(prompt: PrefixedPrompt, context: ExtensionContext) -> str | None:
        try:
            result = await context.run_tool(
                "ipython", {"code": prompt.text, "timeout": PERSON_CELL_TIMEOUT_SECONDS}
            )
            ok = True
        except ToolReportedError as error:
            result, ok = error.result, False
        except KeyError:
            return "The ipython tool is not available here."
        output, images = _result_text(result)
        tau.send_custom_message(
            cell_message(prompt.text, output, images=images),
            custom_type=CELL_MESSAGE_TYPE,
            details={
                "code": prompt.text,
                "output": _cut(output),
                "ok": ok,
                "images": images,
                "added_to_context": not prompt.private,
            },
            trigger_turn=False,
            exclude_from_context=prompt.private,
        )
        return None

    async def complete_cell(
        text: str, cursor: int, context: ExtensionContext
    ) -> PromptCompletion | None:
        # The text after `%` may start with white space or a new line: the
        # kernel completes the code itself.
        lead = len(text) - len(text.lstrip())
        if cursor < lead:
            return None
        answer = await complete(context.workspace, text[lead:], cursor - lead)
        if answer is None or not answer.matches:
            return None
        return PromptCompletion(
            start=answer.start + lead,
            end=answer.end + lead,
            matches=tuple(PromptCompletionMatch(text, kind) for text, kind in answer.matches),
        )

    tau.register_prompt_prefix(
        "%", run_cell, description="Run Python in the ipython kernel", complete=complete_cell
    )


def setup_frontend(tau: FrontendAPI) -> None:
    """Draw the cells the person runs with ``%`` and ``%%``."""
    tau.register_message_renderer(CELL_MESSAGE_TYPE, render_cell)


def cell_message(code: str, output: str, *, images: int = 0) -> str:
    """The text a cell adds to the conversation, worded as ``!`` words a command."""
    note = f"\n\n({images} image(s) shown to the user are not included.)" if images else ""
    return (
        "Python cell run by the user in the ipython kernel.\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Output:\n```text\n{_cut(output)}\n```{note}"
    )


def render_cell(message: CustomMessageView, options: MessageRenderOptions) -> str:
    """The transcript row of a cell: its status, the code, then the output."""
    details = message.details or {}
    code = details.get("code")
    output = details.get("output")
    if not isinstance(code, str) or not isinstance(output, str):
        return escape(message.content)
    ok = details.get("ok") is not False
    status = "[green]✓[/green]" if ok else "[red]✗[/red]"
    where = "added to context" if details.get("added_to_context") else "not sent to the model"
    lines = [f"{status} python · {where}"]
    lines.extend(f"[dim]>>>[/dim] {escape(line)}" for line in code.splitlines() or [""])
    shown = output.splitlines()
    if not options.expanded and len(shown) > PREVIEW_LINES:
        hidden = len(shown) - PREVIEW_LINES
        shown = [*shown[:PREVIEW_LINES], f"… {hidden} more lines (expand to see them)"]
    lines.extend(escape(line) for line in shown)
    images = details.get("images")
    if isinstance(images, int) and images:
        lines.append(f"[dim]{images} image(s) not shown[/dim]")
    return "\n".join(lines)


def _result_text(result: AgentToolResult) -> tuple[str, int]:
    text = "\n".join(part.text for part in result.content if part.type == "text")
    images = sum(1 for part in result.content if part.type == "image")
    return (text or NO_OUTPUT), images


def _cut(output: str) -> str:
    if len(output) <= OUTPUT_LIMIT:
        return output
    half = OUTPUT_LIMIT // 2
    dropped = len(output) - 2 * half
    return f"{output[:half]}\n… {dropped} characters cut …\n{output[-half:]}"


__all__ = [
    "CELL_MESSAGE_TYPE",
    "cell_message",
    "render_cell",
    "setup_executor",
    "setup_frontend",
    "setup_loop",
]
