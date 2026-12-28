---
title: The interactive session
description: Get fluent in Tau's terminal UI — prompting, steering, the command palette, tool output, and pickers.
---

Running `tau` with no arguments opens the interactive terminal UI (TUI). This is
where most work happens. This guide covers the moving parts; for the exact keys
see [Keyboard shortcuts](/reference/keybindings/).

## Sending a prompt

Type into the prompt box at the bottom and press **Enter** to submit. The editor
has no highlighted background; thin rules above and below frame it and change
color to reflect shell mode without boxing it in. While the agent is working,
the `τ` beside the prompt becomes a gently pulsing braille-dot spinner (`⣾⣽⣻⢿`) and
returns to `τ` when the run ends.
**Ctrl+J** inserts a newline for multi-line prompts, in any terminal. To use
another key, remap `insert_newline` in `~/.tau/tui.json`; see
[Keyboard shortcuts](/reference/keybindings/#prompting). Tau streams the
assistant's reply above the prompt, showing tool calls as they run. When OpenAI
returns several reasoning-summary parts, Tau keeps them as separate Markdown
paragraphs rather than joining their headings together. In supported terminal
emulators, Tau also updates the tab title: named sessions show as
`τ | <name>`, and active runs add an animated running indicator so you can see
work continuing from another tab. When a run fully settles while Tau's terminal
surface is unfocused, Tau emits a desktop notification by default on supported
terminals: OSC 9 for Ghostty, iTerm2, and MinTTY, and OSC 99 for Kitty. Unknown
terminals are left untouched. Set `turn_notification` to `"bell"` to let the
terminal mark the tab or apply its configured bell behavior instead, or `"off"`
to disable notifications. BEL and operating-system desktop notifications may
produce sounds according to the user's terminal and system settings; see
[Configuration](/reference/configuration/#tui-settings).

Chat Completions providers can interleave reasoning and answer fragments (for
example, DeepSeek through Hugging Face). Tau keeps each channel in one continuous
block while streaming and saving the reply, rather than splitting sentences at
channel switches. Previously saved replies retain their original block layout.

Clicking anywhere in the window returns focus to the prompt, so you can scroll
the transcript and keep typing without tabbing back.

If a provider request fails after retries, Tau shows the failure as an explicit
error block in the transcript, using the provider's own error message (for
example `server_is_overloaded` details instead of a generic failure). The block
includes a diagnostic log path and a reminder that the run ended. You can submit
another prompt without starting a new session; empty failed provider turns are
retained for diagnostics but are not replayed to the model as invalid
conversation history.

## Cancelling and steering a run

While the agent is working you don't have to wait:

- **Esc** cancels the active run. Cancellation is treated as an intentional stop,
  not an error.
- **Enter** (while running) queues your text as **steering** — extra guidance
  applied to the current run at its next turn.
- `/queue <prompt>` queues a **follow-up** instead — a prompt that waits until
  the current run would otherwise finish. Unlike Pi, Tau gives this no key:
  Alt combinations are lost to many terminals and tmux setups.
- Press **Up** on an empty prompt while running to pull the most recently queued
  follow-up back into the prompt for editing.

You can also submit while a run is finishing up, compacting, or retrying. Tau
holds the prompt in a **waiting** row above the input and delivers it as soon as
it can: into the retry, or as the next turn once the run has finished. **Esc**
or `/new` before then drops it; **Up** on an empty prompt recalls it. Tau
refuses `/resume` while a run is working or a prompt is waiting, so a prompt
never runs in a session it was not written for.

A cancelled run takes a moment to stop: Tau saves what the run produced and
extensions get to react to its end. A prompt you send right after **Esc** waits
in the same **waiting** row and starts as soon as that is done. Press **Esc**
again to drop it and to stop waiting for extensions; what the run produced is
still saved.

## The command palette and slash commands

In-session commands start with `/`. Open the **command palette** with **Ctrl+K**
to search and run them. Common ones:

- `/session` — show model, tools, skills, and context usage for the session. Text selected in this modal is copied to the clipboard automatically.
- `/system` — show the active system prompt grouped by source in the transcript without adding it to context or session history
- `/settings` — every session setting in one list (see below)
- `/model` — choose the active model, star models, and set each model's
  default thinking level (see [Models and starring](#models-and-starring))
- `/tools` — search active tools by origin and open their full descriptions
- `/extensions` — switch extensions off or on: **Space** (or a click on a
  row's box) marks the highlighted one to switch, and **Apply** (**Enter** or
  **Ctrl+S**) applies the changes and reloads; **Escape** throws them away
- `/compact` — summarize and shrink the context
- `/resume`, `/tree` — open previous sessions or branch from history
- `/prompts` — search prompt templates, insert an invocation, or edit the template file with **Ctrl+E** or the **Edit…** button under the list
- `/hotkeys` — show the keyboard shortcuts
- `/local` — choose and manage a registered local backend
- `/sidebar` — show or hide the sidebar for this session

Autocomplete suggestions float over the transcript, just above the prompt, so
opening or closing them moves nothing on screen. When slash-command autocomplete
is open, **Enter** applies the highlighted suggestion without submitting it; use
the arrow keys first to choose a different suggestion. **Tab** also applies the
highlighted suggestion.

The suggestions show each command's usage, such as `/keepalive [on|off]`. After
a command and a space, they offer the values the word under the caret can take:
`/keepalive ` offers `on` and `off`, `/theme ` the theme names,
`/export --format ` the formats. Where a value has no fixed list, a hint shows
what goes there instead: `/name ` hints `[new name]`, and `/autocompact 1` hints
`[tokens|percent%|off]`.

Command values differ from the rule above in one case. While you have typed none
of the value, **Enter** submits the command as it is, so `/keepalive ` and
**Enter** shows keepalive's status; **Tab** takes the highlighted value. Once
you choose a value with the arrow keys, or type part of one (`/keepalive o`),
**Enter** fills it in without submitting, and a second **Enter** runs the
command. A command given a value it cannot read answers with what it expected
and its usage.

### Dialogs

Every dialog the commands open works the same way. It ends in a row of buttons
named for what they do, such as `Close · Archive · Resume`, and any of them can
be clicked. The rightmost is the default, and **Enter** presses it from anywhere
in the dialog; it is dimmed, and Enter does nothing, when there is nothing to
do. **Esc** presses **Cancel** or **Close**: Cancel in a dialog that asks you
for something, so nothing changes; Close in a panel or viewer, keeping what you
did there. In the login flow Esc cancels the whole flow, and a **Back** button
returns to the step before, when there is one.

**Tab** moves through a dialog's fields and sections and then onto its buttons,
and **Shift+Tab** goes back. On the buttons a pointer marks one, `▸Cancel`, and
it is drawn as the default; **Left** and **Right** move the mark and **Enter**
or **Space** presses that button, so every button can be reached without a
mouse. When the focus leaves the buttons, the default goes back to the dialog's
own. Tab never chooses anything itself.

**Enter** commits or opens: it runs the highlighted row's action, or opens what
the row leads to. It never changes a value in place. A value changes with
**Space**, which switches or ticks the highlighted row, with **Left** and
**Right**, which choose among its values, or with a click on it. A row's other
actions, such as archiving a session, are buttons, reached with **Tab**. In the
session picker's archived view (**Ctrl+F**), **Enter** restores the highlighted
session and resumes it; the **Unarchive** button only restores it.

The extensions screen is a form: it holds your changes until **Apply**, and
**Esc** throws them away. The Models dialog saves each change as you make it.

The line at a dialog's foot names the keys its buttons do not show, such as
`Ctrl+F shows archived`. A key whose help ends with `…`, such as `L labels…`,
asks for more before it acts. When Tau asks before deleting something, the
highlight starts on **Cancel**. The full list is under [Keyboard
shortcuts](/reference/keybindings/#dialogs).

### The settings list

`/settings` opens every session setting in one list: each row has the setting's
name on the left, its value on the right, and what it does underneath. Move with
**Up** and **Down**. Each row is its own control and changes in its own way, and
a click on its value does what its key does:

- **On or off** (keepalive, timed compaction) switches at once with **Space**.
- **A choice** (thinking level) moves either way with **Left** and **Right**.
- **A typed value** opens an input on **Enter**, with its own **Cancel** and
  **Apply** beside it: the auto-compact threshold takes a token count, a
  percentage (`80%`) or `off`; the reasoning guard takes `on`, `off` or a budget
  in characters. **Enter** applies it and **Escape** abandons it.
- **A screen** (model, theme, extensions, local backends, logging in, adding an
  API endpoint) opens on **Enter** on top of the list. When it closes, the list
  shows the new value of the model, theme or extensions. The **Model** row also
  counts the starred models.

**Delete** (or **Backspace**) returns the highlighted setting to its default:
the value the session started with, from a launch flag, an environment variable,
the model, or Tau's own default. A setting at its default shows its value
dimmed, followed by `· default`; once you change it, it shows in full. The
thinking level, auto-compact, timed compaction, keepalive and the reasoning
guard have defaults to return to; on the other rows **Delete** does nothing.

A value that does not read, or that the session refuses, leaves the setting as
it was, with the reason in red under the row. A row the session cannot change,
such as the thinking level of a model without thinking levels, is greyed, and
the reason shows under it. The list's one button is **Close**. **Escape** closes
the list, or during an edit abandons the edit first.

A setting's command given no value opens the list at that setting: `/keepalive`,
`/autocompact`, `/autocompact timed` and `/reasoning-guard`. The command's
status, such as what keepalive will do while the session waits, shows above the
list and stays in the transcript.

The full list is in the [Slash commands reference](/reference/slash-commands/). For local inference, see the [local backends guide](/guides/local-inference/).

### Local backends

`/local` first opens an explicit backend chooser. One backend is preselected but
still requires confirmation; a recommended backend is only a marker. Tau's
built-in `llama.cpp` backend automatically probes its one effective
saved/environment/default endpoint; **Configure** accepts another URL and an
optional secret key. It renders models and backend actions as separate arrow-key
navigable sections. Only the focused section shows a `focused` marker, accent
border, and highlighted row; Tab moves to the next section and then to the
**Close** button, the panel's only one. Enter runs the focused section's
highlighted row, and the help line names what it will do; Escape closes.
Expensive load/download operations require a separate confirmation with model
details, and active downloads show a full-width block bar with router-reported
byte progress, including after reopening `/local`. The actions section exposes
Hugging Face search/download, explicit active-download cancellation, status,
refresh, Doctor, and reset; the model section owns load, use, and unload.

Configure, refresh, status, Doctor, and reset work asynchronously, show
structured progress/diagnostics, and are cancelled when the screen closes. A
server-side download instead continues in llama.cpp when `/local` closes.
Cached model snapshots remain visible as stale during server downtime.
State-changing actions require an idle agent. Reset does not stop llama.cpp or
delete model files; credential deletion is separately confirmed. For explicit
startup and troubleshooting, see the [local inference guide](/guides/local-inference/).

## Running shell commands directly

You can run a shell command yourself without asking the model:

- `!<command>` runs it in the session's working directory **and** records the
  command and output in the conversation context.
- `!!<command>` runs it and shows the output **without** adding it to context.

Shell commands are non-interactive: their stdin is disconnected from the TUI.
Programs that require an interactive terminal should be run in a separate terminal.

As soon as the input starts with `!`, the whole input and its top and bottom rules turn
the same amber/orange color as a tool while it is running, and the `!` moves out
of the input into the place of the `τ` beside it, so you can tell at a glance
that submitting will execute a shell command instead of messaging the model. A
second `!` makes `!!`, which fills both columns before the input. The prefix is
still part of what you typed: **Backspace** at the start of the input removes
it, one character at a time, and the cursor never moves in front of it. The
same goes for an extension's prefix, such as `%`.

While typing a path after `!`/`!!`, press **Tab** to complete filenames from the
working directory. Dot-prefixed paths such as `.env` and `.agents/` are included.

A second `!` command sent while one still runs stays in the prompt until the
first ends. **Esc** cancels the running command, before it cancels a run; a
cancelled command adds nothing to the context. The same holds for a prompt sent
with an extension's prefix.

> [!NOTE] Aliases
> These commands (and the agent's `bash` tool) run in a non-interactive shell, so
> your `~/.zshrc`/`~/.bashrc` aliases aren't loaded automatically. To use your own
> aliases, set a `shellCommandPrefix` — see
> [Shell settings](/reference/configuration/#shell-settings).

## Running Python directly

With the `ipython` extension switched on (`/extensions on ipython`; it is off by
default), you can run Python in the same kernel the model's [`ipython`
tool](/reference/tools/#ipython) uses:

- `%<code>` runs the code and adds the cell and its output to the conversation,
  so the model sees them.
- `%%<code>` runs it and shows the output **without** sending it to the model.
  The cell is still kept in the session.

Neither starts a turn. The code can span several lines, starting on the line
after the `%`, and variables carry over between your cells and the model's.
**Esc** interrupts a cell that runs too long, and the kernel keeps its state. A
cell can only be run while the agent is idle, and one at a time: while the agent
or another cell runs, the prompt keeps your cell and says so. `tau -p "%code"`
runs a cell in print mode.

The kernel is IPython, so its magics work. The prompt's own `%` comes first:
`% %timeit sum(x)` times a line, and `%timeit sum(x)` does too, since IPython
runs a magic typed without its `%`. Put a cell magic on the line after the
prompt's `%`, as `%%writefile notes.txt` there.

**Tab** completes names, attributes, magics and paths from the kernel, once a
cell has started it. One match is filled in; several are listed, and typing
narrows the list. **Tab** or **Enter** puts the highlighted one in the prompt
without running it, and **Esc** closes the list. Nothing is listed while a cell
is running.

## Referencing files with `@`

Type `@` in the prompt to open file suggestions from the project tree, and insert
a path like `@src/app.py`. Use an explicit parent-relative path such as `@../` to
complete files and directories outside the project root. External completion
follows only the path you type instead of scanning the surrounding filesystem.
Dot-prefixed content such as `.env` and `.agents/` is included. Tau still skips
known metadata and generated directories such as `.git`, `.venv`, `node_modules`,
`__pycache__`, `build`, and `dist`. Press **Tab** to insert the highlighted file;
press **Enter** to submit exactly what you typed without inserting it. The same
rule applies to `@` suggestions in skill and custom-prompt argument text.

Suggestions come from an index of the session's workspace that Tau builds in the
background, so typing never waits for the filesystem. The first `@` after
startup may show nothing for a moment in a very large tree. A file created while
Tau is running appears within a few seconds of the next time you use completion.
The index holds up to 50,000 paths; a larger tree is completed from the levels
nearest its root. A symbolic link to a directory is offered, but `@` does not
suggest what is inside it.

## Dropping files into the prompt

Drag one or more files from your file manager onto the terminal window and Tau
inserts their filesystem paths into the prompt at the cursor, separated by
spaces. Paths that contain spaces are quoted automatically, and any text you
already typed is preserved. This works anywhere over the TUI, not just above
the input box, because the terminal delivers the drop as text input.

Drops are also accepted from sources that do not give the terminal keyboard focus
first, such as the macOS Dock's Downloads stack.

## Tool output

Tool calls keep a static marker in the transcript while they run: orange means
in progress, green means success, and red means failure. That status color applies
to the semantic description, such as `Running tests` or `Read 5 files`; command
snippets, arguments, and file lists stay neutral gray. The prompt-area activity
indicator provides the run-wide animation without adding a second spinner to each
tool row.

Adjacent built-in tool calls from one model response share one transcript block,
with one compact line per logical action. Each line retains its own status color,
and adjacent reads, edits, or writes remain clustered under one headline with
every file path listed beneath it. File paths for `read` and `edit` calls are
displayed relative to the session working directory, even when the model passes
an absolute path, so the transcript stays compact. Expanded groups retain each
invocation and result: edit and write rows show their patch or written content,
and read rows show a preview of each file. The collapsed path list keeps each
read's line range as `file:start-end`. The complete block remains one selectable
text surface, including across line boundaries.

Same-tool runs continue across consecutive narration-free responses, so a
provider that serializes one call at a time still produces one block. Assistant
text or thinking, a different tool, a failed call, and a new user prompt all end
the run. A run stops growing after eight rows and the next call starts a fresh
block. Each file-group member counts toward this limit, including groups inside
mixed-tool blocks. Extension tools, custom rendered call cards, and skill loads
remain separate.

Tool results (like long `read` or `bash` output) render as compact previews so
the transcript stays readable. Tau requires the model to give each `bash` call a
brief description such as `Running tests`. Tau shows that description in full;
collapsed rows never show command text. Press **Ctrl+O** to keep the description
visible and reveal the exact command
and result beneath it. Malformed provider output,
custom integrations, and older sessions can still lack a description; those calls
show the generic `Running shell command` label until expanded.

When one model response reads or edits several files, adjacent calls of the same
type share one group. The group lists every path, reports progress as results
arrive, and shows an aggregate failure count when needed. Consecutive
narration-free responses continue the same group; shell calls and extension tools
remain separate.

Toggle a group into its individual call list with **Ctrl+O**. Expanded read rows
show each file's preview, so the group still answers what was read instead of
hiding the contents. The same toggle reveals exact shell commands and full output
for other tools. Compaction and grouping affect only the TUI display; execution,
session history, and print-mode transcripts retain every complete call and
result.

Markdown link hover styling underlines only the linked text, never the rest of its
row. The transcript renders local Markdown links like `[app](file:///src/app.py)`
the same way as `[app](/src/app.py)`.

User message blocks use the same theme background as the prompt field and sidebar,
with light vertical padding so they read as blocks rather than highlighted lines.
This visually ties submitted prompts to the composer.

## Long sessions

Tau keeps long transcripts responsive by mounting only a window of messages in
the terminal at once. Your complete session remains in display state and durable
history. When older or newer messages are outside the current window, a small
boundary row appears; keep scrolling toward it to page through the rest of the
conversation.

Paging does not summarize, delete, or compact context. Use `/compact` separately
when you want to reduce what is sent to the model.

## Picking models and themes

### Models and starring

**`/model`** opens the Models dialog: a tree of models on the left, and on the
right a pane for the highlighted one. The **Starred** group comes first, the
models **Ctrl+P** cycles through; then a group for each usable provider. A
starred model is listed in both. `★` marks a starred model and `●` the active
one. The Starred group and the active model's provider start open. Type to
search: the tree opens every group with a match and leaves out the rest.

- **Up** and **Down** move through the tree while you type. On a group's header,
  **Enter** opens or closes it, and **Use Model** is dimmed.
- **Use Model** (**Enter**) switches to the highlighted model and closes.
  **Close** (**Esc**) keeps the active model.
- **Tab** moves into the pane and back. There **Up** and **Down** move between
  its two controls: **Space** ticks `Starred`, and **Left** and **Right** choose
  the model's `Default thinking` level, the level a session uses when it starts
  on the model or switches to it from a level the model does not offer.
  `not set` leaves it to the provider. Clicking either control changes it too.
  The pane also shows the model's context window, output limit, input types, and
  price when the catalog has one.
- **Ctrl+P** cycles forward through your starred models; **Shift+Ctrl+P** cycles
  backward. Neither opens the dialog.

A star or a default is saved as soon as you change it, so there is nothing to
apply when you close. If the session refuses a change, the dialog puts it back
and a notice says why. Under 90 columns the pane sits below the list.

The dialog opens from cached/bundled models immediately, then refreshes catalogs
in the background, including the account-scoped Codex snapshot, and updates the
open list, which renders only visible rows. Closing the dialog stops its catalog
refresh. Use `tau update --models` to force public-catalog refresh or
`TAU_OFFLINE=1` to disable catalog network access.

> [!NOTE] Tau departs from Pi here
> Pi calls these models *scoped* and edits them with a separate
> `/scoped-models` command. Tau folds them into the Models dialog and calls them
> *starred*; there is no `/scoped-models`. Tau's own `scoped_models` key in
> `~/.tau/providers.json` keeps Pi's word, as do the `toggle_scoped_model` and
> `cycle_scoped_model` session calls. Pi stores its list as `enabledModels` in
> its `settings.json`, so nothing is shared between the two.

### Selections and themes

- Model and thinking selections update the status display immediately. Tau records
  only the final selections when you send the next message, before that message
  enters session history. It then remembers the selected model and any explicitly
  chosen thinking level for that provider/model pair. Unsent selections disappear
  when you restart and leave saved defaults unchanged; automatic thinking
  coercion during model preview is not remembered. If the selected model cannot
  be prepared, Tau reports an error instead of sending with the old model.
- **`/theme`** switches between `tau-dark`, `tau-light`, `high-contrast`, and
  any custom themes you have installed. Each theme uses one shared selection
  palette for prompt autocomplete and modal lists such as `/resume`. In
  `tau-dark`, the aqua selection color is also the global accent used for
  headings, prompt activity, and other emphasized UI. `tau-light` uses a deep
  teal accent for headings and list markers against its white background. See
  [Themes](/guides/themes/).

## The sidebar

On wide-enough terminals Tau shows the session name prominently without a
redundant section label, followed by active-branch
turn and tool-call totals, provider-reported token usage, average effective
output speed and TTFT, latest-request and session prompt-cache hit rates, estimated cost,
automatic-compaction threshold,
and loaded tools, skills, prompt templates, extensions, and context files such as
`AGENTS.md`. Tool and extension names use compact comma-separated lists limited
to three rendered lines. Skills and prompt templates are grouped under their
resource origins (for example, `./.tau/skills`, `~/.agents/skills`, or
`./.tau/prompts`). These two sections start collapsed and show their loaded-item
counts in the headings. The skills heading also shows the estimated token cost of
the loaded skill index in the system prompt; full skill instructions enter context
only when that skill is invoked. Click either heading (or focus it and press
**Enter**) to expand or collapse that section independently, so both lists can
remain open when needed. Every loaded skill or prompt is shown while its section
is expanded. The **Context** section lists project instructions and existing
files passed through `--append-system-prompt`; literal append arguments do not
create rows. Click a skill, prompt template, or context-file row to replace the
transcript with a main-area editor. Use the **arrow keys** to move the editing
cursor. **Ctrl+S** writes the edited contents to disk and reports success or
failure without closing the editor. Tau refuses to overwrite a file changed on
disk after it was opened, and blocks switching to another sidebar file while
the current editor has unsaved changes. Save or close that file first.
**Escape** closes the editor and restores the transcript. If there are unsaved
changes, Tau first asks whether to save them: **Save** writes the file and
closes, **Don't Save** closes without writing, and **Cancel** (or Escape)
goes back to editing. Run **`/reload`** after saving when you want the active
session to use a changed discovered resource. Files supplied through
`--append-system-prompt` are read only at startup, so restart Tau after editing
one to update the effective prompt.
Skill rows open only that skill's
main `SKILL.md`; supporting files in the skill directory are not exposed in the
sidebar yet. Editable rows highlight and underline on hover. Model-visible skills
use a solid bullet (`•`), while user-only skills with
`disable-model-invocation: true` use a hollow bullet (`◦`). If
the sidebar content is
taller than the available space, scroll it to see the remaining resource groups;
the Tau version mark stays pinned at the bottom. Project instruction files in
**Context** use a bullet list with one path per line, limited to five entries;
all explicit CLI append files follow those rows. When Tau loads a
`SYSTEM.md` replacement or `APPEND_SYSTEM.md` addition from a user or project
`.tau` directory, a separate **system prompt** section lists each active file.
Tau omits that section when no system-prompt files are active. Truncated sections
end with `...(X more)` showing how many entries are hidden. Project resource paths
are relative to the working directory; resources loaded from the home directory
start with `~/`, while other resources loaded from outside the project use their
full path.

The wider, borderless sidebar uses the prompt field's background color, bright
section headings, quieter gray values, and keeps Tau's versioned `τ = 2π` mark
pinned to its bottom edge. Tau does not render separate
top-header or shortcut-footer rows. Named sessions remain visible in the sidebar
and terminal tab title; `/hotkeys` lists shortcuts when needed. The sidebar hides
automatically when the terminal is small, while the tab title continues to
identify the session.

`avg TPS` divides provider-reported output tokens by the accumulated time Tau
spends awaiting provider stream events. That includes provider queueing, network
waits, prefill, and time to first output, but excludes Tau's rendering and
persistence work between stream pulls. TPS is token-weighted across timed
responses rather than an average of per-response rates. `avg TTFT` is the
arithmetic mean of provider-wait time through Tau's first text, thinking, or
tool-call output event. Timing is persisted on new assistant messages. Older
history still counts toward cumulative token usage and cost but is omitted from
both performance metrics.

Cumulative usage and cost cover the active branch, including history replaced by
compaction and the model requests used to generate compaction or branch summaries.
Heuristic summary fallbacks have no provider usage and add nothing. Input usage
counts tokens processed on every provider request, so it can be much larger than
the context used by the next request. Cost is an estimate based on provider-reported usage and configured
catalog rates; the sidebar shows `$N/A` when Tau lacks complete pricing data.

The cache line separates the latest model request from the cumulative session.
Both rates are the share of prompt tokens the provider served from its cache
instead of processing again. The latest rate makes a cache miss immediately visible and,
after tool use, describes the most recent model continuation. The session rate
includes every request on the active branch, including the initial cold request.
A low latest rate usually means something early in the request changed, such as
a reloaded tool list or thinking level, or that a pause outlived the provider's
cache.
Tau hides both figures for providers that do not report cache usage.

The compact status block below the prompt shows the working directory and Git
branch on its first line, then `provider:model (thinking)` on the second with
`used/limit` right-aligned, where `used/limit` is provider-anchored active context. When
no valid provider usage exists yet, such as immediately after compaction, it shows
`?/limit` until a fresh response reports usage. Unlike cumulative usage, this
active count describes the system prompt, tools,
and active messages Tau expects to send on the next request. It can decrease
after compaction while cumulative usage continues to increase. The
working-directory name and model are emphasized while the parent path, Git
branch, and provider use the quieter metadata color.

Tau asks Git for the branch in the background, in the session's workspace, and
asks again every five seconds. The line shows `--` until the first answer
arrives, outside a repository, and on a detached `HEAD`. A branch you switch in
another terminal shows within about five seconds, even while Tau is idle.

The sidebar starts hidden. Use `/sidebar`, or press `Ctrl+B`, to show or hide it
during a session. This is temporary: it preserves a configured left/right
position, does not change `tui.json`, and is forgotten when Tau restarts. To
show it at startup, set `sidebar_visible` to `true` in `~/.tau/tui.json`. It
appears on the **right** by default, and can be moved to the **left** or turned
**off** entirely with `sidebar_position` — see
[Configuration](/reference/configuration/#tui-settings). A configured `off`
sidebar can be shown temporarily on the default right side.

## Herdr compatibility

In the prompt editor, Option/Alt+Left and Right move by word, including inside
Herdr, whether forwarded as Alt arrows or Kitty Alt+b/Alt+f. Alt+b/Alt+f also
move by word. Add Shift to arrows to select by word. No macOS Ctrl-arrow shortcut changes are
needed. Existing Ctrl-arrow and terminal Esc+b/Esc+f navigation still work.

When Tau detects that its TUI is running inside Herdr, it defaults Textual to
cell-coordinate mouse input and standard terminal resize signals. This avoids a
Herdr 0.9.0 interoperability bug that can collapse clicks, hover, selection, and
scrolling into the top-left corner of the pane. Other terminals keep Textual's
normal in-band resize and pixel-mouse behavior. An explicitly configured
`TEXTUAL_SMOOTH_SCROLL` environment variable takes precedence over Tau's
compatibility default.

## Next

- [Sessions](/guides/sessions/) — resume, branch, rename, export.
- [Providers & models](/guides/providers-and-models/) — switch and add models.
- [Managing context](/guides/context/) — compaction and thinking modes.

## Attaching to a session that runs elsewhere

`tau serve` keeps one session in a process of its own, behind a Unix socket.
`tau attach --socket PATH` opens this same TUI on it. Prompts, tools and
extensions run in the server, so the TUI can be closed and opened again, or
opened a second time in another terminal, while a turn goes on. See [attaching
the TUI](/reference/rpc/#attaching-the-tui) for what an attached TUI shows and
what it leaves out.
