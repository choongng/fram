# Kept runs: a command an extension runs, kept as bash keeps it

## What was added

`run_kept(workspace, spec, name=...)` in `src/tau_coding/kept_run.py`, exported
from `tau_coding.extensions` with its record, `KeptRun`, and `BufferLimits`. It
runs a command to its end and returns:

- how it ended: `exit_code`, `timed_out`, `killed`, `duration_seconds`, and
  `passed` (exit 0, not timed out, not killed);
- `output`, everything it printed, standard error merged in;
- `kept_at`, the whole output saved as `run-<name>.txt` under the workspace's
  kept-output directory, or None with `keep_failure` saying why;
- `view`, the output as a bash result shows it: `(no output)` for none, a
  closing "Command exited with code N" line, and long output cut in the middle
  with a marker naming `kept_at`.

## Why it exists

An extension that runs a command on its own behalf, a task's check say, used
`run_split` and got bytes and an `ExecStatus`. To show the result to a model it
then had to save, trim and annotate the output itself, and its version read
differently from the bash results the same model sees for its own commands. A
kept run gives it the same record bash's results get on the way to the
transcript, made by the same code: `keep_text` (the executor's kept copy),
`end_note` (bash's closing line) and `ends_view` (the session's both-ends cut).
Nothing here knows any test tool: a check is a command, and its record is the
same for pytest, cargo, a doctest or a shell script.

A kept run is not a tool call. It is not in the transcript, and no `tool_result`
hook sees it, so one extension cannot rewrite another's checks.

## How it maps to Pi

Pi's bash tool keeps a large output whole in a file and shows the model a window
of it. Tau splits that across the executor (the kept copy) and the session (the
window). `run_kept` is that same pair offered to extensions, for commands that
are not the model's own calls.

## How to test it

```bash
uv run pytest tests/test_kept_run.py -q
```

The tests run commands on a `FakeWorkspace`: a passing one, a failing shell
command, a silent one, long output cut at both ends, two runs of one name, a
save that fails and a timeout.
