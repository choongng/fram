# The `ipython` tool: a persistent Python kernel

## What was added

- A tool, `ipython`, that runs Python cells in a kernel that stays up between
  calls, so variables, imports and loaded data carry over. It is modelled on the
  `python_repl` tool of Prime Intellect's [Prime
  Agent](https://github.com/PrimeIntellect-ai/prime-agent)
  (`crates/pa-core/src/tools/ipython.rs`).
- The `ipython` package extension, which offers the tool. It is installed but
  off by default, declared in the `tau_coding.optional_extensions` group, since
  the kernel needs a Python set up for it; `/extensions on ipython` switches it
  on, and the choice is saved under `enabled` in `extension-settings.json`. The
  fram-agent wheel declares it too.
- The prompt prefix `%`, from the same extension: `%code` runs a cell in the
  kernel and adds it to the conversation, and `%%code` runs it for the person
  alone.
- A workload image with IPython for `tau --workspace sandbox`, and an image
  check that warns when an image has none.

## Why it exists

Models doing data work with `bash` re-run `python -c` for every step, reloading
files and recomputing what they already had. A kernel that keeps its state turns
that into one load and many short cells. A person working with the model on data
wants to look at what the kernel holds without asking the model to, and
sometimes to show the model what they found; `%` is what Jupyter users type for
the kernel, and it pairs with `!`/`!!`.

## How it is built

- `tau_exec/ipython_kernel.py` is one script that runs IPython's
  `InteractiveShell` in a process of its own, under any Python with IPython 8 or
  later. It imports IPython only inside the functions the kernel runs, so the
  client modes need the standard library alone. It has four modes:
  - `kernel --dir D` serves cells on a Unix socket in `D`. It holds a lock file,
    so there is one kernel per folder, and exits after `--idle` seconds (3600)
    with no cells. As soon as it holds the lock it writes its pid, which it
    removes when it exits, and its Python (`kernel.python`, its
    `sys.executable`).
  - `run --dir D` is the client. It sends one JSON request from stdin and prints
    one reply line, prefixed `FRAM-IPYTHON `. It exits 3 when there is no kernel
    and 4 when the kernel died during the cell. A request with
    `"op": "complete"` asks IPython's completer instead, without jedi, which is
    slow and may import what it reads. The kernel answers `busy` while a cell
    runs or waits, since completing reads the namespace the cell is changing.
    IPython's completer still runs the cells' code (a class's `__dir__`, a
    property), so a completion runs in a thread of its own for at most
    `COMPLETE_SECONDS` (2), and is then stopped where Python can stop it. One
    stuck in C code runs on, and completions answer `busy` until it ends.
  - `restart --dir D` asks the kernel to shut down over the socket, then kills
    it if it is still there. It kills only a process whose command line in
    `/proc` is this folder's kernel, never one that a stale pid file names.
  - `check --dir D` exits 0 when this Python can run the kernel, and 5
    (`NO_IPYTHON`) with the reason when it cannot.
- A cell runs on the kernel's main thread. File descriptors 1 and 2 point at an
  unlinked temporary file while it runs, so output from print, C code and child
  processes is captured in order. A file, not a pipe: C code that writes while
  holding the interpreter lock would block on a full pipe whose reader needs
  that lock. A watcher thread moves what comes past the head into a kept tail
  and cuts the file back, so a cell that prints forever fills neither memory nor
  disk. After the cell, a sweeper empties the file for as long as a background
  command still writes to it. `bash()` and `show()` are helpers in the
  namespace. `bash()` and `x = !cmd` capture to a file as well, read once the
  shell exits: a command left in the background holds a pipe open, so reading
  one to its end would wait for that command.
- The cell itself goes to `shell.run_cell`, so IPython parses it: magics, `!`,
  `x = !cmd`, the last expression's value. A subclass of `InteractiveShell`
  turns a value and `display()` into the result, printed text or images, keeps
  IPython's plain traceback as the cell's error, runs `!` lines through the
  kernel's own shell runner (so an interrupt kills them), and uses the kernel's
  persistent event loop.
- The shell is set up for a model, not a person: no history file, no colours,
  plain tracebacks, `%autoreload 2`, and an `IPYTHONDIR` inside the kernel's
  folder. `input()` and `breakpoint()` raise at once. When matplotlib and
  `matplotlib_inline` are both installed, figures come back as images.
- A watcher thread interrupts the cell when its timeout passes or the client
  goes away (the tool call was cancelled), with SIGINT to the main thread, and
  kills the process groups of the shell commands the cell started. A cell that
  swallows the interrupt is given `ESCALATE_SECONDS` (10), and then the kernel
  exits. A cell stuck in a C call that holds the interpreter lock stops the
  kernel's own threads as well, so the client watches too, and kills the kernel
  `CLIENT_WATCH_SECONDS` (5) after that.
- Shell commands run in process groups of their own, inside the kernel's
  session. Ending the kernel kills every process of that session it finds in
  `/proc`, which covers commands left running in the background.
- `tau_exec/ipython_tool.py` is the tool. It uses only the `Workspace` protocol,
  so it works in a local workspace and in a sandbox alike. It writes the script
  into the workspace's state directory and runs the client with `exec`. It picks
  the Python once per workspace: the one it was given, else the project's
  `.venv/bin/python` if it has IPython, else `python3`, each asked with `check`.
  When there is no kernel, it starts one with `start_job`, and the result then
  starts with "Started a new Python kernel". `complete()` sends a completion
  request and returns `None` when there is no kernel rather than starting one,
  or when the span it answers does not hold the cursor; `stop_kernel()` ends it.
  Both run the client with the Python the kernel recorded, a path in the
  workspace, since they are called from the host, where the sandbox's Python is
  not.
- `setup_executor`, which registers the tool, is in `tau_exec.ipython_tool` too,
  so the executor in a sandbox, which has `tau_exec` but not `tau_coding`, can
  import it. `TAU_IPYTHON_PYTHON` names the kernel's Python.
- `tau_coding/ipython_extension.py` re-exports it, ends the kernel on `/new`
  (`setup_loop`), and registers the prompt prefix `%`, which completes against
  the kernel. A cell runs through `context.run_tool` with a 24-hour timeout (Esc
  stops it), and adds a `custom_type="ipython"` message whose `details` hold the
  code, the output (head and tail of 20,000 characters), whether it failed, and
  whether it went to the model; `%%` sets `exclude_from_context`.
  `setup_frontend` registers `render_cell`, which draws `>>>` lines and a
  preview of 12 output lines.
- The tool guards treat an `ipython` call as they treat `bash`: a cell may
  change anything, so one whose result differs from its last run counts as a
  change.

## Differences from Prime Agent

- A slow cell is interrupted, not moved to the background. The model gets one
  result per call, and the kernel keeps its state.
- There is no snapshot and restore: a replaced kernel starts empty, and the
  model is told so.
- It runs IPython's shell inside a kernel of its own rather than a Jupyter
  kernel, so it needs IPython and nothing else (no ZeroMQ, no `ipykernel`).
- It is offered alongside `bash`, `read`, `write` and `edit`, not instead of
  them.

## Limits

- The kernel belongs to the workspace, not the conversation. `/new` ends it, so
  a new conversation starts with an empty one; `/resume` and `/reload` keep it.
  A child session sharing the workspace loses its kernel too when its parent
  runs `/new`.
- The kernel's job ends with the workspace, or after an hour with no cells.
- Where there is no `/proc` (macOS), a background command outlives the kernel
  unless the kernel ends itself.
- A sandbox's image needs IPython for the tool to work there. Without it, a call
  fails and says so, and the image check warns when the session starts.
- A cell from the prompt runs only while the agent is idle and no other cell of
  the person's runs. Images it shows are counted, not drawn.
- Tab completes from the kernel's namespace, so only once a cell has started the
  kernel; completion never starts one.

## How to test it

- `uv run pytest tests/test_exec_ipython_tool.py` runs the tool over a real
  local workspace and the kernel script on its own: persistence, timeouts,
  cancellation, restarts, images, a busy kernel, a cell that ignores its
  interrupt, one stuck in C code, output past the cap, an idle kernel replaced,
  IPython's syntax, completion, the choice of Python, and `/new` ending the
  kernel.
- `tests/test_prompt_cells.py` runs `%` and `%%` end to end against a real
  kernel, a magic and completion included.
- `tests/test_package_extensions.py` checks that the extension is off until
  switched on, and that the executor imports it from `tau_exec`.
  `tests/conftest.py` hides it from the rest of the suite.
- `tests/test_sandbox.py` checks the image check's warning.
- `tests/test_sandbox_gvisor.py` runs the kernel in a real gVisor sandbox:
  cells, Tab at the prompt, nothing left a zombie by a restart, and `/new`
  ending it. It is skipped when the image has no IPython;
  `TAU_SANDBOX_TEST_IPYTHON_IMAGE` names one that has, such as one built from
  `deploy/workload` under another tag.
- By hand: run `/extensions on ipython`, then ask for `x = 41` in one call and
  `x + 1` in the next, or type `%x = 41` and then `%%x + 1`.
