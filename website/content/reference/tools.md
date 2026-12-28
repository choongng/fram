---
title: Built-in tools
description: The read, write, edit, and bash tools the agent uses to work in your project.
---

Tools are the actions the agent can take in your working directory. The model
decides when to call them; Tau executes them and streams the results back. Tau
ships four built-in coding tools: `read`, `write`, `edit`, and `bash`.

All paths are resolved against the session's working directory (`--cwd`, or the
directory you launched Tau from).

> [!NOTE]
> This page documents tool *behavior* — what the model can do on your machine. To
> build a frontend or register your own tools, see
> [Building a custom frontend](/internals/custom-frontend/).

## `read`

Reads a file from disk.

```json
{ "path": "README.md", "offset": 1, "limit": 40 }
```

| Argument | Required | Type | Description |
| --- | --- | --- | --- |
| `path` | yes | string | File to read (relative to `cwd`). |
| `offset` | no | integer | 1-indexed start line (`0` = start of file). |
| `limit` | no | integer | Maximum number of lines to return. |

For text files, `read` shows each line as `N#hhh| text`, where `N` is its line
number and `hhh` a short hash; a line over 180 characters continues on `N.2| `
rows. These prefixes are not file content, and `edit` accepts old text copied
with them. `read` applies `offset`/`limit` to file lines and truncates to at
most 2,000 lines or 50 KB (whichever comes first), appending a hint like
`[42 more lines in file. Use offset=101 to continue.]`. In a session, a result
over the inline limit in [Context](../guides/context.md) is cut again between
lines, with a `[Read cut: ...]` note naming the offset to continue from and an
outline of the file's definitions or headings. Supported images (JPEG, static
PNG, GIF, WebP, and BMP) are detected from their file content and sent to
vision-capable models as image attachments. BMP files are converted to PNG. Tau
validates images and, when necessary, resizes them without upscaling or changing
their aspect ratio. The processed attachment is limited to 2,000 pixels on
either side and 5 MB. Processing also rejects source files above 50 MB or 40
million pixels. Animated PNG and JPEG XL inputs receive explicit
unsupported-format notices. If decoding, conversion, or resizing cannot produce
a safe attachment, Tau returns a clear omission notice.

When the active model does not accept images, `read` returns an explicit
text-only notice that says the image contents are unavailable and recommends
switching to a vision-capable model. It does not attach or process the image.
Provider serialization applies the same defensive downgrade to image blocks from
older sessions or other tools. This avoids invalid requests and reduces pressure
on text-only models to invent a visual description.

The Textual TUI shows this notice, but does not render images inline; native
terminal-image rendering remains outside the `read` tool's provider-neutral
contract.

Fails when `path` is missing/invalid, the file doesn't exist, the path is a
directory, `offset` is past the end, or the file is neither UTF-8 text nor a
supported image.

## `write`

Creates or overwrites a complete UTF-8 text file.

```json
{ "path": "src/example.py", "content": "print('hello')\n" }
```

| Argument | Required | Type | Description |
| --- | --- | --- | --- |
| `path` | yes | string | File to write (relative to `cwd`). |
| `content` | yes | string | Complete file contents. |

Creates missing parent directories and overwrites any existing file. Writes to
the same path are serialized within a process, so concurrent `write`/`edit` calls
on one file don't interleave.

## `edit`

Applies exact text replacements to one file.

```json
{
  "path": "src/example.py",
  "edits": [
    { "oldText": "print('hello')", "newText": "print('hello, Tau')" }
  ]
}
```

| Argument | Required | Type | Description |
| --- | --- | --- | --- |
| `path` | yes | string | File to edit (relative to `cwd`). |
| `edits` | yes | array | One or more `{oldText, newText}` replacements. |

If every edit names the same `path` and the top-level `path` is missing, that
path is used.

Each `oldText` must be non-empty, match exactly (whitespace included), appear
**exactly once**, and not overlap another edit. All edits validate before
anything is written — if any fails, the file is left unchanged. Line endings are
normalized for matching, and the file is written back with the ending of its
first line on every line, so a CRLF file stays CRLF. Successful results include
a diff, a unified patch, and the first changed line number.

## `bash`

Runs a shell command in the working directory.

```json
{ "description": "Running tests", "command": "pytest -q", "timeout": 30 }
```

| Argument | Required | Type | Description |
| --- | --- | --- | --- |
| `description` | no | string | Short summary of the command's purpose, shown as the call's label. |
| `command` | yes | string | Shell command to run. |
| `timeout` | no | number | Max runtime in seconds (> 0). Default `600`. |

A call without a `description` still runs, and its result ends with a note
asking for one.

Runs under `bash` from `PATH` on macOS and Linux, or `/bin/sh` when bash is not
installed (see [Shell settings](/reference/configuration/#shell-settings)).
Combines stdout and stderr and succeeds on exit code `0`. Large output is
reduced to its **tail**, and the full text is saved to a file named in the
result (see [Large tool results](/guides/context/#large-tool-results)). Nonzero
exits, timeouts and cancelled commands are marked as errors in the transcript
and in the tool execution end event, with the captured output and exit details
preserved. On POSIX, a timeout kills the whole process group.

A call without `timeout` is stopped after 600 seconds, and the result says the
default was hit so the model can retry with a larger value. Set
`TAU_BASH_TIMEOUT_SECONDS` to change that default for a session (an empty,
non-numeric or non-positive value keeps 600). Commands you type yourself with
`!` have no default timeout.

## `ipython`

Runs Python in a kernel that stays up between calls, so variables, imports and
loaded data carry over from one call to the next. It comes from the `ipython`
package extension, which Fram installs but leaves off, since the kernel needs a
Python set up for it. Switch it on with `/extensions on ipython`.

```json
{ "code": "import csv\nrows = list(csv.DictReader(open('data.csv')))\nlen(rows)" }
```

| Argument | Required | Type | Description |
| --- | --- | --- | --- |
| `code` | yes | string | Python to run. |
| `timeout` | no | number | Seconds the cell may run. Default `120`. |
| `restart` | no | boolean | Start a fresh kernel first, forgetting everything defined so far. |

The result is what the cell printed, then the value of its last line if that
line is an expression, then a traceback if the cell raised. A traceback makes
the result an error. Output written by C code and by the commands a cell runs is
captured too, in order. Output over 400 KB keeps its head and tail. Images the
cell displays (a matplotlib figure, `IPython.display.Image`) are sent to the
model; a model that does not take images is told they were left out.

The kernel is IPython 8 or later, running from the working directory, so
IPython's syntax works: magics such as `%timeit` and `%time`, `!command`,
`files = !ls`, and top-level `await`. Modules are reloaded when their files
change (`%autoreload 2`), and matplotlib draws inline when it is installed.
Nobody is at the keyboard, so `input()` and `breakpoint()` raise at once. Two
helpers are defined:

- `bash("cmd", timeout=None)` returns a command's output as a string, with its
  exit status as `.code`, once its shell exits, so `bash("server &")` returns
  while the server runs on;
- `show(image)` displays an image: a file path, image bytes, a PIL image, or a
  matplotlib figure.

When `TAU_IPYTHON_PYTHON` names a Python, the tool runs the kernel with it, and
a call fails if that Python has no IPython. Otherwise it takes the first of
these that has IPython:

1. the project's `.venv/bin/python`, so cells see the project's packages;
2. `python3` from `PATH`.

When neither has it, the call fails and says what to do:
`apt install python3-ipython`, `uv add --dev ipython` in the project, or setting
`TAU_IPYTHON_PYTHON`. The variable is read where the tool runs; in a sandbox
that is the container, which does not see the host's environment.

A cell past its timeout gets a `KeyboardInterrupt`. The kernel and everything it
holds survive, and the result says the timeout was hit. Stopping the run
interrupts the cell the same way. A cell that catches the interrupt and keeps
running ends the kernel after 10 more seconds, and one stuck in a C call that
cannot be interrupted ends it 5 seconds after that. A command the cell is
waiting on is killed with the cell. One left running in the background
(`!server > server.log 2>&1 &`) runs until the kernel ends; give it a file for
its output, since what it writes to the cell's output after the cell is done is
dropped.

You can run a cell in the same kernel yourself: `%code` at the prompt adds it to
the conversation, and `%%code` keeps it from the model. See [Running Python
directly](/guides/tui/#running-python-directly).

Only one cell runs at a time. Sessions that share a workspace, such as a child
session and its parent, share one kernel: while a cell of one runs, the other's
calls are told the kernel is busy, and a restart from either wipes what both
defined. When the kernel has been replaced without being asked, after a crash or
an hour with no cells, the next result starts with
`Started a new Python kernel`, so the model knows its earlier variables are
gone. The kernel lives as long as the session's workspace, and `/new` ends it,
so a new conversation starts with an empty one. In a [sandbox](/guides/sandbox/)
the kernel runs in the container, which has no network, so the workload image
must have IPython; the one `deploy/workload` builds does.

## `history`

Reads earlier entries of the current session branch from the session file,
including entries a compaction removed from context.

| Parameter | Description |
|---|---|
| `refs` | Entries by reference: `#12`, `#12-#40` or `12,15`. Returned in full, up to the size shown inline for any tool result (at most 20,000 characters); the answer names the first entry left out. |
| `query` | Case-insensitive search over entry text and tool arguments. |
| `tool` | Only calls and results of this tool. Combines with `query`. |

`#N` is the entry's position in the session file. References appear in the index
at the start of a compaction summary and in `history` results. A session built
with an explicit tool list does not get this tool.

## Files listed as refs

A frontend or extension that keeps a table of what a session was shown (see
`tau_agent.refs`) can ask `read`, `write` and `edit` to list the file they
touched in their result's `details`, under `refs`, by creating them with
`lists_refs=True` (`create_read_tool`, `create_write_tool`, `create_edit_tool`,
or `register_builtin_tools`). A tool that takes refs can then be given a file by
its path rather than the model retyping it. Each listing has the path relative
to the working directory, the absolute path, and up to 2,001 characters of text,
one more than a ref keeps, so a table can tell it was cut: for `read`, the lines
it showed; for `write` and `edit`, the file as it now is. A file outside the
working directory, one that is not UTF-8 text, or one holding only blanks is not
listed. Without `lists_refs`, the default, nothing is listed and the tools do no
extra work. The model does not see the listing.

These refs are not the `refs` argument of `history`, which names entries of the
session file for the model to read again.

## Choosing the right tool

- **`read`** — inspect files (instead of `cat`/`sed`).
- **`write`** — new files or complete rewrites.
- **`edit`** — precise changes to an existing file.
- **`bash`** — tests, linters, searches, project inspection.
- **`ipython`** — multi-step computation and data work, where loading something
  once and keeping it saves calls.
