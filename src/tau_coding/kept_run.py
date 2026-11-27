"""Run a command for an extension and keep what the bash tool would keep.

`run` and `run_split` (in `tau_exec.workspace`) hand back a command's bytes
and its `ExecStatus`. An extension that runs a command on its own behalf, a
check say, and shows the result to a model also needs what the bash tool's
results get on the way to the transcript: the whole output saved where the
model's tools can read it, and a view that keeps the start and end of long
output with a marker naming the saved file. `run_kept` returns all of it as
one `KeptRun`, made by the same code bash's results go through, so the two
read alike.

A kept run is not a tool call. It is not in the transcript and no
`tool_result` hook sees it; what the extension does with the record is its
own business. See dev-notes/kept-runs.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from tau_coding.tool_buffers import BufferLimits, ends_view
from tau_exec.bash_tool import NO_OUTPUT, end_note
from tau_exec.kept_output import keep_text, output_file_name
from tau_exec.text_output import append_status_block
from tau_exec.workspace import ExecSpec, Workspace, run

#: The context window the default view is cut for, in tokens: the limits a
#: session on a mid-sized model gives a bash result.
DEFAULT_VIEW_CONTEXT_TOKENS = 128_000


@dataclass(frozen=True, slots=True)
class KeptRun:
    """One command run to its end: how it ended, its output and where it is kept."""

    exit_code: int | None
    """The command's return code; negative on POSIX for a signal."""
    timed_out: bool
    killed: bool
    """The executor stopped it: a timeout or a cancelled wait."""
    duration_seconds: float
    output: str
    """Everything it printed, standard output and standard error in the order
    they came, decoded as UTF-8 with a bad byte replaced."""
    kept_at: str | None
    """The saved copy of `output`, a path on the executor, or None when it
    could not be written (`keep_failure` says why)."""
    view: str
    """`output` as a bash result shows it: `(no output)` for none, a closing
    line for a command that did not exit 0, and long output cut in the middle
    with a marker naming `kept_at`."""
    keep_failure: str = ""

    @property
    def passed(self) -> bool:
        """Whether the command ran to its end and exited 0."""
        return self.exit_code == 0 and not self.timed_out and not self.killed


async def run_kept(
    workspace: Workspace,
    spec: ExecSpec,
    *,
    name: str,
    limits: BufferLimits | None = None,
) -> KeptRun:
    """Run `spec` to its end in `workspace` and keep its output.

    The output is saved under the workspace's kept-output directory as
    `run-<name>.txt`, or beside an earlier file of that name with a number
    added. A save that fails does not fail the run: `kept_at` is None and the
    view's marker says why. `limits` sets where the view is cut; the default is
    a bash result's in a session on a `DEFAULT_VIEW_CONTEXT_TOKENS` window.

    Raises `OutputStreamError` as `run` does, when the output stream ended with
    an error.
    """
    data, status = await run(workspace, spec)
    output = data.decode("utf-8", errors="replace")
    kept_at: str | None = None
    failure = ""
    try:
        kept_at = await keep_text(workspace, output_file_name("run", name), data)
    except OSError as exc:
        failure = f"{type(exc).__name__}: {exc}"
    text = output or NO_OUTPUT
    note = end_note(status.exit_code, timed_out=status.timed_out, timeout=spec.timeout)
    if note:
        text = append_status_block(text, note)
    limits = limits or BufferLimits.for_context_window(DEFAULT_VIEW_CONTEXT_TOKENS)
    return KeptRun(
        exit_code=status.exit_code,
        timed_out=status.timed_out,
        killed=status.killed,
        duration_seconds=status.duration_seconds,
        output=output,
        kept_at=kept_at,
        view=ends_view(text, limits, location=kept_at, failure=failure),
        keep_failure=failure,
    )


__all__ = ["DEFAULT_VIEW_CONTEXT_TOKENS", "KeptRun", "run_kept"]
