"""Tau extension that says when a command that passed now fails.

Demonstrates the `tool_result` hook reading a tool's structured `details`. The
bash tool records each command's `exit_code` there. This extension remembers,
for each command text, whether it last exited 0, and when a command that
passed earlier in the session now exits with another code, it adds a line to
the result saying so. That is the self-review signal "something I changed
since broke this", and it works for any command, whatever language or test
tool it runs: it reads exit codes, not output.

Replacing a result's content makes the transcript's marker for a long output
name the session's own copy rather than the executor's; both hold the whole
output.

Install by copying into `~/.tau/extensions/`, or run:

    tau -e examples/extensions/check_flips.py
"""

from tau_coding.extensions import LoopAPI, ToolResultHookEvent, ToolResultHookResult


def setup_loop(tau: LoopAPI) -> None:
    """Subscribe the flip check, with this generation's record of commands."""
    passed: dict[str, bool] = {}

    def note_flip(event: ToolResultHookEvent, context) -> ToolResultHookResult | None:  # noqa: ANN001
        del context
        details = event.result.details
        if event.tool_name != "bash" or not isinstance(details, dict):
            return None
        command, code = details.get("command"), details.get("exit_code")
        if not isinstance(command, str) or details.get("timed_out") or details.get("cancelled"):
            return None
        was_passing = passed.get(command, False)
        passed[command] = code == 0
        if code == 0 or not was_passing:
            return None
        note = (
            f"[check_flips: this command passed earlier in the session and now exits {code}. "
            "If code changed since, look there first.]"
        )
        return ToolResultHookResult(content=f"{event.result.text}\n\n{note}")

    tau.on("tool_result", note_flip)
