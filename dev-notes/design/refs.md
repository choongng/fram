# Refs: naming material instead of copying it

Status: the library (`tau_agent/refs.py`) and the file tools' optional listing
(`tau_exec/file_refs.py`) are built. Nothing in `CodingSession` or the TUI keeps
a ref table yet, and the file tools list nothing unless asked: a frontend or an
extension that wants refs wires them up.

## The problem

A model is often asked to move material from where it saw it to somewhere else:
a link from a search hit into a chat post, a file it read into a reply, a test's
output into a task it hands on. Today it copies the text out. Take a chat bot
that is shown a long document and asked to quote a part of it back: it retypes
the part. That costs output tokens, the slowest part of a local model's turn; it
crowds the context, since the copy sits in the transcript beside the original;
and a copy can be wrong in ways that look right, a link with one character
changed.

Some tools already avoid this by taking a handle to something shown earlier and
adding the details in code. Refs make that one mechanism, for any material and
any tool.

Refs are not the `history` tool's `refs` argument. That one names entries of the
session file (`#12`) for `history` to read back to the model. A ref here names a
piece of material a tool showed, for another tool to be handed, and the model
never sees its text again.

## The shape

A **ref** is the id a tool already shows for a piece of material: `news#12`, a
paragraph of a document; `s41`, a thread in a forum; `src/app.py`, a file.
Nothing new is printed and nothing is composed: the model copies an id it was
shown.

A tool that shows material also lists it, in its result's `details`, under
`refs`: each piece's id, and what it is, its title, text and link, as it was
shown (its text may be the whole of what was shown, cut). A file is listed with
its absolute `path` too. The session keeps these in its **ref table** as its
tool results come in, under the source it names for the tool that showed them. A
tool does not say its own source, so it cannot list items as another's. A ref is
a snapshot of what this session was shown, and nothing else.

A tool takes refs in one argument, `attach`, a list of ids, and only when the
session wraps it to: `with_refs(tool, table)`. Before the tool runs, each id is
looked up in the table, and the tool gets, in place of each, the item
(`RefItem.from_json` reads it back):

```json
{"ref": "news#12", "source": "news", "title": "A post about tools", "text": "...", "link": "https://...", "code": false, "cut": false, "path": ""}
```

What the tool does with it is the tool's own business. A chat post might add
each link, or quote the text of one that has none, or put a file's text in a
code block. The wrapper adds a line to the tool's result naming what went, with
its link or a note that it was cut, and puts the items' refs and sizes in the
result's `details` under `attached`, so the transcript records what left.

## Layers

- `tau_agent/refs.py`, the mechanism, which knows no source or sink:
  - `RefItem(ref, source, title, text, link, code, cut, path)`, frozen: `code`
    for a file's text, shown as it is; `cut` if the text was cut to fit; `path`
    a file's absolute path.
  - `RefTable`: `record(source, details)` takes a result's `details.refs` as
    `source`'s, or nothing if `source` is None or the result is an error;
    `resolve(ids)` gives the items or one error; `rebuild(messages, source)`
    fills it from a transcript's tool results through `record`, with `source`
    naming each tool's source as it did live, so refs work after a restart
    without being stored apart.
  - `with_refs(tool, table, accept=None) -> AgentTool`: a tool whose `attach`
    argument is resolved before its own `execute` runs, and whose
    `prepare_arguments` first coerces the argument's shape. It raises at build
    time if the tool's schema has no `attach` array. `accept(item, arguments)`
    may refuse an item, given the call's arguments: by source, or by where the
    call would send it.
  - `listing(tool, table, source) -> AgentTool`: a tool whose results' refs go
    into `table` as they come, for a session that keeps no other watch on its
    tool results. It raises if `source` is not a valid id.
  - `ATTACH_SCHEMA`: the schema of an `attach` argument, for a tool that wants
    to declare one.
- `tau_exec/file_refs.py`: when the tools are created or registered with
  `lists_refs=True`, `read`, `write` and `edit` list the file they touched by
  its path relative to the workspace root and its absolute path. `read` lists
  the lines it showed (titled `a.py (lines 10-40)` when it showed only some);
  `write` and `edit` list the file as it now is. Without `lists_refs` they list
  nothing and do no extra work. `tau_exec` does not import `tau_agent`, so the
  shape is written out there, and a test checks it against `ref_details`. A file
  outside the workspace root, one that is not UTF-8, or one that holds only
  blanks is not listed. `edit` reads the file back after the edit to list it; if
  that read fails, or the call was cancelled, the edit is still reported as
  made, unlisted, so the model does not make it again. A `read` whose workspace
  cannot say its root shows the file, unlisted.
- The application: which tools are sources and under what name, which tools take
  `attach`, and where each session's table is fed (from every tool result of
  that session, and from its transcript when it is loaded). None of that is in
  Tau's own CLI or TUI yet.

Nothing is added to `ToolSpec` or the wire protocol, and the loop does not
change: `details` already travels, and a wrapped tool is an `AgentTool` like any
other. The inner tool gets objects where the schema says strings; nothing
downstream validates arguments again, which the wrapper's docstring says.

## Rules

These keep it simple and safe, for small models above all.

1. **Copied, not composed.** A ref is an id a tool already shows, used as shown.
   There is no `source:` prefix to add, except to pick between two sources that
   showed the same id, and then the error lists the full forms to copy
   (`news:notes#3`, `blog:notes#3`). A file may also be named by `./path` or by
   its absolute path, which must be the very path it was listed with: a path
   elsewhere that ends the same way names nothing.
2. **One place to put them.** Only the `attach` argument of a tool the session
   chose to wrap. There is no template syntax inside text: code is full of
   braces, a mistyped template would go out unexpanded, and text could be filled
   into a command. Refs never fill a command, a path, a URL to fetch, or a
   prompt's instructions.
3. **Only what this session saw.** A ref resolves only if a tool result of this
   session listed it. An id planted by someone else's text, a message asking to
   attach `.env`, resolves to nothing. A ref widens nothing that copying by hand
   would not; an application that lets several audiences share a session, or
   lets a tool speak to a wider audience than the one that asked, must decide
   which tools may attach and narrow them with `accept`.
4. **What was seen is what goes.** The item is the snapshot the session was
   shown, not the source as it is now, so a feed rewriting its content, or a
   file edited since, cannot change what is attached.
5. **All or nothing, and said plainly.** If any ref does not resolve, the call
   does not run. The error is one line: the bad ref, and the refs the session
   has seen lately that this tool would take, to copy. Nothing is half sent.
6. **Forgiving to read, strict to keep.** An id or a source is an ASCII letter
   or digit, then letters, digits and `_.#@/+-`, at most 80 characters, not
   ending in `.`: no brackets, quotes, commas, colons or spaces, and nothing
   invisible. A tool's item whose id is not one is not kept. A file's ref, its
   path, need only be printable, unpadded and at most 1024 characters, so
   `__init__.py`, `my file.py` and `café.py` are kept: an `attach` entry is
   first matched whole against the table, and only picked apart if nothing is
   that ref. So `attach` can be read forgivingly: a list, a lone string, a list
   written as a string, ids run together with commas, semicolons or spaces,
   numbers, `{"ref": ...}` objects (only the id is read); backticks, quotes,
   asterisks and brackets around an id, and a period after it, are dropped. An
   error offers a ref with a space or comma in backticks, so it reads back
   whole. An id is matched exactly, never by guessing at case; where two sources
   showed it and only one of them could be attached by this tool, that one is
   meant. Titles and text lose control characters; a link is kept only if it is
   a plain ASCII `http` or `https` link, with no user part, at most 2000
   characters.
7. **Small.** At most 5 refs a call; an item's text cut to 2000 characters, at a
   line end where it can be, and marked `cut`. A tool may list 2001, one more
   than is kept, so the table can tell the text was cut; the file tools do. The
   table keeps the last 500 items.
8. **Quoted, never obeyed.** Item text, titles and links may come from other
   people and may be written to steer a model. Every sink should treat them as
   material: quote text rather than splice it into instructions, put a file's
   text in a code block, and use a link only if it is `http` or `https`.

## Timing and transcripts

An id is looked up when the wrapped tool runs. Tau's loop runs an assistant
message's tool calls one after another, so with `listing`, which records a
result before it is returned, a read and an attach of what it read in the same
message work. A table fed some other way, from events after the batch, or a
harness that runs a batch's calls in parallel, can see the attach before the
read's result is recorded; the attach is then refused, the refusal says to read
first, and the next turn's attach works. `AgentTool.execution_mode` is carried
by the wrapper but not consulted by Tau's loop.

`rebuild` takes the messages of the branch the session is on, as it will go on
from them. A compaction takes old tool results out of those messages, so what
they listed is not kept after a reload, though a table kept live since before
the compaction still holds it. A branch switch should rebuild the table from the
new branch.

## How it maps to Pi

Pi has no refs. Its tools take and return text, and its results carry `details`;
this keeps both, and adds a step before a tool runs, in a wrapper, like Tau's
`prepare_arguments`, so the loop stays Pi's.

## How to use it

A session that wants refs:

```python
from tau_agent.refs import ATTACH_SCHEMA, RefTable, listing, with_refs
from tau_coding import create_read_tool

table = RefTable()
read = listing(create_read_tool(cwd=root, lists_refs=True), table, "files")
post = with_refs(post_tool, table)  # post_tool declares `attach: ATTACH_SCHEMA`
table.rebuild(session_messages, {"read": "files"}.get)  # after a restart
```

A tool that shows material adds `ref_details([...])` to its result's `details`.

Tests: `tests/test_refs.py` covers recording, rebuilding, the shape coercion,
the caps, ambiguity, file paths, all or nothing and the errors;
`tests/test_file_refs.py` covers what `read`, `write` and `edit` list, with and
without `lists_refs`.

## Later

Once refs are in use and there is something to measure: a delegated task taking
`attach`, refusing a post of a ref already posted in a place, a guard against a
run making the same call with the same refs again and again, and refs in `write`
or `edit` content.
