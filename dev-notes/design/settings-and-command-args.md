# Declared command arguments and one settings screen

Status: built.

In the TUI it is hard to tell which values a slash command takes. Each command's
usage is a string written by hand, apart from the code that parses its
arguments, and some handlers carry a second copy of it in an error message.
Argument completion is written out for six commands (`/model`, `/scoped-models`,
`/login`, `/logout`, `/resume`, `/theme`); typing `/keepalive ` or
`/autocompact ` offers nothing. The usage is not shown in the completion list,
which gives each command's description only.

The settings themselves are spread over separate screens: a model picker, a
scoped-model picker, a theme picker, an extensions screen, the local backend
screens and the login screens, each opened by its own command.

This note does two things:

1. Each command declares its arguments. Usage, parsing, errors and completion
   are all derived from the one declaration.
2. One settings screen lists every setting, and the screens that need more room
   open from it.

## Command arguments

### The declaration

`SlashCommand` gets an optional `args: CommandArgs`. A command without one keeps
today's behaviour: its handler gets the raw text, and its `usage` string is
shown as written. That is what extension commands do until they opt in.

    @dataclass(frozen=True, slots=True)
    class CommandParam:
        name: str                      # shown in usage when no title applies
        schema: Mapping[str, JSONValue] = {"type": "string"}
        required: bool = False
        rest: bool = False             # takes the rest of the line, as text
        many: bool = False             # takes every word left, as a list
        choices: str | None = None     # a named list the frontend fills in
        description: str = ""

    @dataclass(frozen=True, slots=True)
    class CommandArgs:
        params: tuple[CommandParam, ...] = ()
        options: tuple[CommandParam, ...] = ()   # --name value
        subcommands: Mapping[str, CommandArgs] = field(default_factory=dict)

`CommandArgs()` with nothing in it means "no arguments": the parser refuses any,
so `/tree extra` gets the usage line without each handler checking for it.

`/extensions` takes repeated groups (`on a b off c`), which the TUI's extensions
screen sends. It declares `on` and `off` as subcommands that each take a list of
names, and the handler reads a later `on` or `off` in that list as switching
state again. Its usage reads `/extensions on <name...>` and
`/extensions off <name...>`.

Two forms stayed outside the declaration and were parsed before it:
`/skill:<name>`, and `/scoped models` as another way to write `/scoped-models`.
The Models dialog (`dialog-consistency.md`) has since removed both scoped-models
forms, so only `/skill:<name>` remains.

### JSON Schema as the type language

Each parameter's value is described by a JSON Schema, in the subset
`tau_agent/tool_arguments.py` checks for tool calls. One checker then serves
both, the errors read alike (*"must be one of on, off, got 'maybe'"*), and the
declaration is plain data, so it crosses the wire with the rest of the command
registry (`CommandInfo` in `session_wire.py`). A frontend in another process can
parse, check and complete without calling the session.

The checker gains three keywords, for the commands that need them:

- `anyOf`, for a value of more than one kind: `/autocompact` takes a token
  count, a percentage or `off`.
- `minimum`, for counts that must be positive.
- `pattern`, for a percentage written as `80%`.

No built-in tool declares these keywords today, so tool calls are checked as
before. An extension tool that does declare them now has them enforced: a call
that breaks one gets the same "send it again with this fixed" error as any
other.

The schema states the form a value takes. Checks that need the session, such as
a threshold no larger than the context window, stay in the handler, which calls
the same parse function RPC and the command line use
(`parse_auto_compaction_threshold`, `parse_reasoning_guard`). The slash command
is the narrower of the two grammars: `/keepalive` takes `on` or `off`, while the
environment variable also takes `yes`, `true` and `1`.

The annotation keyword `title` names an alternative in the usage line:
`{"type": "integer", "minimum": 1, "title": "tokens"}` shows as `tokens`. An
`enum` shows its values. So `/autocompact` declares

    {"anyOf": [
        {"type": "integer", "minimum": 1, "title": "tokens"},
        {"type": "string", "pattern": "^[0-9]+%$", "title": "percent%"},
        {"enum": ["off"]}]}

and its usage line reads `/autocompact [tokens|percent%|off]`.

### From words to values

A person types words, not JSON. The parser in `tau_coding/command_args.py` turns
each word into a JSON value by the parameter's schema, then runs the shared
checker:

- An `enum` value matches the word without regard to case.
- An `integer` or `number` schema reads the word as one when it is written in
  ASCII digits (`12`, `-3`, `1.5`); `+5`, `4_000` and other digits stay words,
  so the slash grammar is no wider than the handler's own.
- Anything else is the word as a string.

Within `anyOf`, the branches are tried in order and the first one the checker
accepts wins. When none does, a word that read as a number is checked as one, so
`/autocompact 0` says the count must be at least 1. A `rest` parameter takes the
remaining text unsplit (`/compact`'s instructions, `/name`'s new name). An
option takes `--format html` or `--format=html`; where a command has options,
any word starting with `-` is read as one. A word that matches a subcommand
selects it, and the subcommand's own declaration parses the rest:
`/autocompact timed on`.

The handler gets the parsed values in `CommandContext.values`, keyed by
parameter name, with the subcommand under `CommandContext.subcommand`. It no
longer splits `args` itself. A word that does not parse never reaches the
handler: the registry answers with the problem and the usage lines, for example

    Expected tokens, percent% or off, not 'lots'.
    Usage: /autocompact [tokens|percent%|off]
           /autocompact timed [on|off]

Values a handler checks against the session, such as whether a model is in the
catalog, are still checked by the handler.

### Named choice lists

Some values are only known at the time: model names, providers, themes, session
IDs, extension names. A function cannot cross the wire, so a parameter names its
list (`choices="models"`), and whoever completes fills it in from what it knows.
In the TUI that is a mapping from list name to a function returning the values,
each with an optional description, so a list such as the sessions is built only
when someone completes it, keeps its order, and shows what each value is. The
TUI passes most of these lists to `build_completion_state` already; extension
names are new.

A named list is used for completion only. Whether a value is valid stays the
handler's call, since the frontend's list can be out of date.

### What is derived

- **Usage lines**, one per subcommand, replacing the hand-written `usage`. The
  `usage` field stays, derived (lines joined by newlines), for the code that
  reads it. Both ends of the wire run the same source, so there are no older
  peers to keep working.
- **Errors** that name the valid values.
- **Completion** of the word under the cursor, whichever parameter it falls in:
  the subcommands and the first parameter's choices, then each later
  parameter's. This needs a tokenizer that finds the parameter at the cursor;
  today's code completes the first argument only. The enum values of a parameter
  are offered with the parameter's description.
- **A hint** when nothing can be completed (a number, free text): the usage of
  the parameter under the cursor, such as `tokens|percent%|off`. It is not a
  completion item, since any item puts the prompt in completion mode and takes
  Up and Down; it is its own field of the completion state, shown in the
  completion area.
- **The command list** shows each command's usage line, not just its name.

Two details of today's completion change with it. The caret guard closes a
completion whose word is empty, so `/theme ` (with the space) offers nothing
even now; it has to allow an empty word right after the command. And Enter
accepts a selected completion that changes the text, which with the guard fixed
would turn `/keepalive ` and Enter into `/keepalive on`. While the word under
the cursor is empty, Enter submits and Tab accepts, until a value is chosen with
Up or Down; then Enter accepts it. A value typed in another case (`ON`) is
submitted as it is.

The six special cases in `_command_argument_completions` go away.

## The settings screen

### Layout

One scrolling list, in sections. Each row has the setting's name on the left,
its value on the right, and a line or two of explanation underneath:

    Context
      Auto-compact                                    150000 tokens (75%)
        Compact the conversation when it reaches this size.
      Timed compaction                                               off
        Compact before an idle session's prompt cache lapses, if the
        context is already near the threshold.

Up and Down move between rows; section headings are skipped. A click on a value
changes it. Enter only edits a typed value or opens a screen:

- **A switch** (`on` or `off`) changes with Space.
- **A choice** (thinking level) changes with Left and Right, which move either
  way through its values.
- **A value typed in** (auto-compact threshold, reasoning guard): Enter turns
  the value into an input. Enter applies it and Escape abandons it. A value that
  does not parse leaves the setting as it was, and the problem shows in red
  under the row.
- **A screen** opens the screen that setting needs, on top of the list. When it
  closes, the list shows the new value. These are the settings that need more
  than one value: the model, the starred models Ctrl+P cycles, the extensions,
  the local backends, and adding a provider or an API endpoint.

Escape closes the list.

### What each row does

The rows are declared in the screen, each with its kind, how it reads its value
from the session snapshot, and how it writes:

- Auto-compact threshold, typed: `set_auto_compact_token_threshold`, or
  `set_auto_compaction_enabled(False)` for `off`.
- Timed compaction, a switch: `set_timed_compaction`.
- Keepalive, a switch: `set_cache_keepalive`.
- Reasoning guard, typed (`on`, `off` or a budget): `set_reasoning_guard`.
- Thinking level, a choice: `set_thinking_level`.
- Theme, a screen: the theme picker, which handles many custom themes better
  than cycling, and sets the theme in the TUI's own process, where custom themes
  are registered.
- Model, starred models, extensions, local backends, adding a provider: the
  screens their commands open today, opened by the TUI's own methods. The
  starred-models row (once `Ctrl+P rotation`) opens the Models dialog showing
  only starred models.

A typed row parses its text with the same parse function its command uses, and
its input opens on the value in force (the reasoning guard's budget, not just
`on`), so Enter on unchanged text changes nothing. The writes go through the
`SessionClient` setters, which already cross the wire for an attached TUI and
are what RPC calls; a refusal arrives as an exception, and its message shows in
red under the row until the highlight moves on. A row the session cannot change
(thinking level, where the session has no thinking controls or the model no
levels) is greyed, with its reason shown under it from the start. Timed
compaction that is on while auto-compact is off says that it does nothing.

The rows do not run slash commands. A command's result is handled inline in the
prompt's submit path, together with restoring the prompt text and routing the
message, so running one from the list would need that path pulled apart first,
and a refusal would come back as a message no row can tell from a status.

### Delete returns a setting to its default

Tau has no layered settings to read a default from, only one value per setting.
So the session keeps the configuration it started with and the settings changed
since (`changed_settings`), and `clear_setting(key)` puts a setting back as it
started: from a launch flag or an environment variable, the catalog's idle-cache
settings, or the built-in default. That covers auto-compact, timed compaction,
keepalive and the reasoning guard, and crosses the wire like the setters. For
the thinking level the snapshot carries `default_thinking_level`, the level the
model starts at (its saved default, else the session's starting level, else the
provider's), and Delete sets it. The theme has no Delete: it is the TUI's own,
outside the session.

A row at its default, unchanged in this session, shows its value dimmed and
followed by `· default`. The marker is a label whose text changes rather than
one shown and hidden, and the help line names `Delete clears` short enough to
stay on one line, so moving the highlight lays nothing out again. Delete on a
row at its default does nothing; inside an edit, Delete and Backspace edit the
text. Backspace clears as well, since a Mac's Delete key sends it.

### Commands open the list

`/settings` opens the list at the top. A setting's command given no arguments,
such as `/keepalive`, `/autocompact`, `/autocompact timed` or
`/reasoning-guard`, opens it at that setting's row in the TUI. The command's
status message shows above the rows, in place of the output window it would
otherwise open, and goes into the transcript too. The message carries what no
row can (the idle plan, for one), and is still there when the list closes. The
TUI keeps the table from command name to row, so `commands.py` names no rows,
and other frontends see no change.

Commands that open a task screen keep doing so: `/model`, `/extensions`,
`/login`, `/logout`, `/local` and `/theme` open their screens directly (as
`/scoped-models` did until the Models dialog replaced it), since that is what
someone typing them wants. The screens stay: they are what the rows open.

### Where it lives

The screen and its row list live in `tau_coding/tui/settings_screen.py`. The
argument declarations live in `tau_coding/command_args.py`, with no Textual
import. `tau_agent` gains only the three checker keywords and a check of one
value (`value_problems`).

## Not in this change

- **Other settings.** The TUI's own preferences that have no command
  (notifications, copying the selection, the sidebar position) stay in the
  config file. Each could get a command, and with it a row.
- **Where a value comes from.** Keepalive and timed compaction resolve from the
  session, the command line, the catalog or a default. The row could say which;
  that needs the snapshot to carry the source.
- **RPC and the CLI.** They still declare their own settings. The RPC commands
  could check their fields with the same schemas later.
- **Extension commands** keep their `usage` string. `register_command` could
  take a `CommandArgs` later.

## Phases

1. The checker keywords, `command_args.py`, and the declaration on every
   built-in command; handlers read parsed values. The declaration crosses the
   wire.
2. Completion and hints from the declaration, the caret guard and Enter rule,
   and usage in the command list.
3. The settings screen, `/settings`, and bare commands opening their row.
4. The website docs.

## How it maps to Pi

Pi's slash commands carry a description and complete their arguments with a
function each command supplies. Tau keeps the description and replaces the
function with a declaration, because Tau's command registry crosses a wire to
frontends in other processes, and a declaration can. The settings screen is a
frontend concern; the reusable agent brain does not change, apart from the
checker it shares with tool calls.
