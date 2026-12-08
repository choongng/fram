# Prompt prefixes: `!` and the ones extensions add

## What this is

A prompt prefix is a character that, typed at the start of the prompt, sends the
prompt to something other than the model. `!` sends it to the shell; an
extension can add its own, to send the prompt to a tool or service of its own.
Typed twice (`!!`, `%%`), the prefix keeps what runs from the model: it is shown
to the person only. The `ipython` extension's `%`, which runs a cell in its
kernel, is one (see [ipython-tool.md](ipython-tool.md)).

Before this change `!` was wired through every layer by name, and an extension
that wanted a prefix of its own had only an `input` hook, which reads the prompt
after it was submitted. Such a prefix had none of what `!` had: no highlighting
while typed, no completion, no print mode, and no row while it ran. This note
designs one mechanism for both, so that an extension's prefix is a peer of `!`.

## How Pi does it

Pi has no registry of prefixes. Its extensions see `!` and `!!` through a
`user_bash` event, which may run the command elsewhere (`operations`, such as
over SSH) or supply the result without running anything. Any other prefix is
handled by the generic `input` event, returning `handled`, as Tau's extensions
had to before this. Completion is separate:
`pi.registerCommand(name, { getArgumentCompletions })` for command arguments,
and `ctx.ui.addAutocompleteProvider(...)` for the editor, which wraps the
provider that was there before.

Tau goes further than Pi here, on purpose: a prefix that only an `input` hook
knows about cannot be highlighted, completed, or routed by a frontend before the
prompt is sent. Pi's `user_bash` is a narrower thing (changing how `!` runs) and
would sit on top of this if Tau wants it later.

## The design

### Declared on the loop side

```python
tau.register_prompt_prefix(
    "%",
    run_cell,
    description="Run a cell",
    runs_during_run=False,
)

async def run_cell(prompt: PrefixedPrompt, context: ExtensionContext) -> str | None:
    ...  # run prompt.text; prompt.private is True for %%
```

- The prefix is one of `$ % & : ; = ? ^` (`PROMPT_PREFIX_CHARACTERS`), and no
  other prefix uses it. It is an allow-list: none of these begins Markdown (`#`,
  `-`, `*`, `+`, `>`, a backtick, `~`, `|`, `[`, `<`, a digit), so a prompt
  written as a heading, a list or a quote still goes to the model. `/` is for
  commands, `@` for file references, and `!` is the session's own.
- The handler runs the text, adds what it wants to the conversation (with
  `tau.send_custom_message(..., trigger_turn=False)`), and returns a notice for
  the person, or `None`. An exception becomes a notice too.
- `runs_during_run` says whether the prefix may be used while the agent runs.
  `!` may; `%` may not, since its messages would join the run.

### Listed in the snapshot

`SessionState.prompt_prefixes` is a tuple of
`PromptPrefix(prefix, description, runs_during_run, completes)`, `!` first. A
frontend parses the prompt with `parse_prompt_prefix(text, prefixes)`, which
gives `PrefixedPrompt(prefix, text, private)` or `None`, using the rules `!`
always had: surrounding white space is ignored, a doubled prefix is private, and
a prefix with nothing after it is an ordinary prompt. The same list drives the
prompt's highlighting, its completion, and whether the prompt may be sent during
a run.

A snapshot from an older loop has no list, and the default is `!` alone, so a
frontend behaves as before with it.

### Run with one call

`SessionClient.run_prompt_prefix(prefix, text, *, private)` runs an extension's
prefix and answers with `PromptPrefixResult(messages, notice, ok)`: `messages`
are what the handler added to the conversation, so a frontend draws them as it
draws the same messages when the session is read back, through the extension's
message renderer. The call crosses the session wire like every other client
call.

`!` keeps its own call, `run_terminal_command`, and its own result, with the
exit code. Its row fills in as the command runs and `!!` adds nothing to the
session, so there are no messages to return for it. A frontend routes by prefix:
`!` to `run_terminal_command`, any other to `run_prompt_prefix`. Pi's RPC `bash`
command is unchanged.

### Completion

A prefix may also complete: `register_prompt_prefix(..., complete=fn)`, and its
`PromptPrefix` says `completes=True`. Completion runs where the handler does,
since it needs what the handler talks to or the workspace, so it is one more
client call, `complete_prompt_prefix(prefix, text, cursor)`. It answers with
`PromptCompletion(start, end, matches)`: the span of `text` to replace and the
`PromptCompletionMatch(text, kind)` that may replace it, or `None`. `text` and
the offsets count from just after the prefix, as the handler's `text` does. A
completer that raises answers `None`, and its failure is recorded once, until
the extensions reload, rather than on every key.

The TUI asks only on Tab, when nothing is listed, so a completer that runs code
is not asked on every key. The request runs in a worker that replaces the one
before it, and an answer to a prompt that has changed since is dropped. One
match goes into the prompt. Several are listed, and while they are, typing
narrows the cached answer at once and asks again in the background. A match is
taken with Tab or Enter, and Enter then only puts it in the prompt; the next
Enter sends it. Escape closes the list.

A prefixed prompt sent while one with the same prefix still runs stays in the
prompt, with a notice. The TUI used to start it at once, which cancelled the one
running: that one then added nothing to the session, and whatever was running it
might still be busy with it. Esc cancels a running `!` command or prefixed
prompt, before it cancels compaction or the turn; a `!` command cancelled so
adds nothing to the context.

The prefix typed, such as `!`, `!!` or `%`, is drawn in the indicator column
beside the input instead of in it, in place of the `τ` or the spinner. It stays
in the prompt's text, so submitting, history, completion and Backspace work on
it as before. `PromptInput` cuts its columns from the first row it draws, keeps
the cursor after it (a selection may still start in it, so select-all and Delete
clear the mode), and shifts mouse clicks and the terminal cursor to match.

`!` keeps its file-path completion, which runs in the frontend over the
workspace index.

## How to test it

- `tests/test_prompt_prefixes.py`: parsing, registration rules, and the session
  running an extension's prefix, refusing it during a run, and returning the
  messages its handler added.
- The TUI tests for `!` pass unchanged; the `%` tests drive the generic path.
  Tab's completion tests use a fake completer: one match applied, a list
  narrowed by typing, Enter running the prompt, Escape, and a prefix that does
  not complete.
- `tests/test_session_wire.py` sends a completion over the wire.
