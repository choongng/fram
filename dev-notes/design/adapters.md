# Adapters: connecting an agent to outside resources

Status: **design, v1 being built** on the `adapters` branch, written 2026-11-29.
Private to Fram for now.

This note designs **adapters**: plugins that connect Fram to a resource outside
the workspace, such as a chat, a feed, a mailbox, a folder or a board. Each
adapter fronts many **scopes**: a thread, a card, a receipt. An agent session
reaches a scope only through tools the adapter minted for it. The note
generalises the [comms](comms.md) design from chat to any resource, and keeps
its central rule: the people on the other side see only what a tool sends, never
the loop's own messages.

The guiding constraint is to keep v1 small. Machinery is added when a concrete
bot shows it is needed. Section 12 lists what was deliberately left out.

## 1. What it is for

Four bots shape the design:

- a Discord bot with personalised banter, its own memory, and reposts of curated
  RSS items;
- a GitHub bot that reviews new issues and pull requests, keeps private notes,
  and recommends triage to maintainers;
- an email bot that does easy tasks, such as putting school events written in
  prose into the family calendar;
- a drop-folder bot that turns receipts on a Mac's desktop into entries in a
  text ledger.

v1 builds two examples in this repository, in plain Python on the standard
library and Fram (section 10): a kanban board, and the receipts bot. A fake chat
in the tests covers the multi-user half (section 11).

## 2. Terms

| Term | Meaning |
| --- | --- |
| adapter | code that holds a connection to a resource, reports its events, and mints scopes |
| scope | one unit of the resource: a thread, a card, a receipt; named by a `ScopeRef` the adapter chose |
| scope host | the tools one scope offers, and nothing else; minted only by the adapter |
| policy | code by the plugin's author, run by the host: routes events, holds prompts and tool sets |
| host | the loop-side runner: reads events, keeps scope state, runs scope sessions |
| disposition | the host-stored state of a scope: `new`, `engaged`, `declined`, `closed` |
| principal | a person, known across adapters through the correlation table |
| audience | who can see what a session writes: one principal, a channel's members |

A plugin has two halves, as an extension has `setup` and `setup_executor`: the
adapter, which belongs in the executor, and the policy, which runs in the host.

## 3. Placement

Adapters live in a **registry**, `tau_exec.adapters.AdapterRegistry`, that lasts
as long as its process. They are not extension tools. Extensions'
`setup_executor` runs once per session load (an `ExtensionGeneration`), and an
adapter there would be duplicated per session and would lose its connections and
cursors on reload.

- The registry is filled from user or installed configuration, never from a
  project. Project code runs in the executor too (D10), and a project must not
  be able to load an adapter that holds credentials.
- An adapter declares whether it holds credentials (`credentialed = True`). The
  registry is constructed with `allow_credentialed`, and refuses a credentialed
  adapter when that is false. A registry beside a workspace is built with it
  false, so a platform token is never in a process that runs the model's
  commands.
- File adapters, such as kanban and receipts, hold no credentials and may sit
  beside the workspace. Discord, GitHub and IMAP adapters go in a second
  `tau-exec` with no workspace.

**In v1 the adapters and the host run in one process**, and the host calls
adapters directly. Serving the registry over `tau-exec --socket` comes after v1
(section 13). It follows `comms.md` phases 1 to 3:

- the routing table (D24);
- `ToolHost`, split out of `Executor` (`comms.md` section 6.2);
- cursor-based event subscriptions (`comms.md` section 6.4).

The interfaces below are shaped for that move. A scope host offers tool specs
and calls, like a `ToolHost`, rather than a per-adapter interface, because the
wire refuses interface names it does not know (D23).

## 4. The adapter interface

```python
@dataclass(frozen=True)
class ScopeRef:
    adapter: str
    key: str                       # chosen by the adapter: a card id, a file hash

@dataclass(frozen=True)
class Sender:                      # no adapter: it is the event's adapter's
    user: str                      # the identity the adapter authenticated
    display: str

@dataclass(frozen=True)
class InboundEvent:
    scope: ScopeRef
    kind: str                      # "card_todo", "message", "mention", ...
    text: str                      # untrusted content, for the envelope
    sender: Sender | None
    details: Mapping[str, JSONValue]
    title: str                     # a name for the scope, for people

@dataclass(frozen=True)
class Grant:
    read: Reach                    # "scope" | "container" | "requester" | "all"

class Adapter(Protocol):
    name: str
    credentialed: bool
    async def poll(self, cursor: str | None) -> tuple[Sequence[InboundEvent], str | None]: ...
    async def open_scope(self, ref: ScopeRef, grant: Grant) -> ScopeHost: ...

class ScopeHost(Protocol):
    ref: ScopeRef
    audience: Audience             # computed by the adapter
    read: Reach                    # what the adapter actually granted
    def tool_specs(self) -> Sequence[ToolSpec]: ...
    async def call_tool(self, name: str, arguments: Mapping[str, object],
                        ctx: ScopeCallContext) -> ToolOutcome: ...
    async def close(self) -> None: ...
```

- `poll` returns what happened after a cursor, and the next cursor. The cursor
  is opaque to the host, which saves it once the events are recorded. An adapter
  may report state rather than changes (every card in `todo`, every unposted
  receipt), so an event can come again. Policies must therefore be idempotent.
- `open_scope` is the only way to get a scope host. The host asks for a grant;
  the adapter checks it and may narrow it, or refuse with `ScopeRefused`. For
  example, it opens only refs it can still act on (the kanban adapter, only a
  card in `doing`), and grants `requester` reach only as far as the platform's
  membership data lets it check. The model never supplies a grant.
- The scope host reports its `audience` and its effective `read` reach. The host
  compares those (section 8); it never computes membership itself.
- `ToolSpec` and `ToolOutcome` are `tau_exec.executor`'s types.
  `ScopeCallContext` carries the tool call id, the `ModelHints` (so a tool can
  return an image only to a model that accepts one) and a `CancelSignal`. It has
  no workspace: a scope host has none.
- A scope's binding lives in the scope host, not in any tool's schema, so no
  argument can name another scope. A tool that takes a reference to an item,
  such as a message to react to, checks that the item belongs to the scope.

## 5. Scopes as capabilities, and what v1 enforces

The "opaque scope tag" of the request is the scope host itself: an object the
adapter created, held by the host, and given to one session as tools. The
request's "sub-agent with scoped access" is that scope session. The host builds
it with tools bound straight to the scope host, so its traffic never passes
through another agent.

- The model never sees a ref or a scope host. An envelope names a scope for the
  reader's benefit only; no tool takes one.
- A session holds only the tools the host gave it. Narrowing is the adapter's
  work, in the grant; nothing on the loop side widens it.
- Once adapters are served over the wire, a scope host becomes a capability
  (wire protocol section 4), which cannot be forged or named from text. A
  capability received on one connection is usable only on that connection; there
  is no three-party handoff (disaggregation section 7.5).

**What v1 enforces.** With adapters and host in one process, the boundary is
which Python objects a session's tools can reach, and that is all. So:

- A scope session gets the tools of its scope host and the host's own decision
  and memory tools (sections 6 and 9), and nothing else: no `bash`, no `read`,
  no extension tools. Otherwise a session could read other scopes' state under
  the Tau home, or call the kanban server directly.
- The host and the adapters are trusted code. What v1 defends against is model
  output and hostile inbound content, not a hostile process.
- Separation between scopes holds because each session's tools close over one
  scope host and one memory store, which tests check (section 11).

## 6. Routing and dispositions

The host, not a model, routes each event. No privileged session reads an
untrusted item before it has been split into its scope.

```python
class Policy(Protocol):
    def route(self, event: InboundEvent, scope: ScopeState) -> Route: ...
    def plan(self, scope: ScopeState, mode: WakeMode) -> SessionPlan: ...

# Route = Record() | Wake(mode) | Drop()
```

- **Record** appends the event to the scope's backlog and wakes no one.
- **Wake(mode)** runs the scope's session with the backlog and this event.
  `mode` is `triage` or `engaged`.
- **Drop** ignores the event.

A `SessionPlan` says what the run gets: the system prompt, the model, the
`Grant` to ask for, which decision tools to offer, whether to mount memory, and
the turn limit. The prompts and tool sets carry the plugin author's judgement;
`route` carries the rules that must not depend on a model.

Each scope has a **disposition**, stored by the host:

```text
new ──▶ engaged ──▶ closed
 │         ▲           │
 ▼         │           │
declined ──┘◀──────────┘   (back to triage when the policy says so)
```

The session changes it with decision tools that act on its own scope only:
`engage()`, `decline(reason)` and `close()`. They are host tools, because the
disposition is host state. A triage run that ends without a decision leaves the
scope `declined`.

For a chat:

| Event | Disposition | Route |
| --- | --- | --- |
| a new thread | new | `Wake(triage)` |
| a message in the thread | engaged | `Wake(engaged)` |
| a message in the thread | declined or closed | `Record` |
| a mention of the bot | declined or closed | `Wake(triage)`, with the backlog |

The mention rule is code, so a model cannot decline or close its way out of
being asked again. For a kanban board the policy is all code: a card in `todo`
is claimed and woken `engaged`, so each card gets its own session.

**One session per scope.** Each scope keeps one transcript across wakes. The
wake mode changes the prompt and the tools of that run. A run is per wake: load
the transcript, open the scope host, run, save, close the scope host. The host
keeps at most one run per scope, in a map from scope to run. An event that
arrives during a run is routed first; if it wakes the scope, it is steered into
the run (`AgentHarness.steer_message`), and kept in the backlog until the run
has taken it in. A semaphore caps concurrent runs. A run is marked unfinished,
with its mode, as soon as it is started, so a crash before or during it wakes it
again at start in the same mode. A run that ends on a model or provider error
stays unfinished too.

A scope's session is a `CodingSession` from the host's `InstanceFactory`, made
with `discover_resources=False`: it loads none of the user's extensions, skills
or settings, and has the tools the host gives it and no others. The session
keeps the transcript (a `JsonlSessionStorage` in the scope's directory) and
compacts it when it outgrows the model's window, so a scope can run for as long
as its events come. (An earlier version ran a plain `AgentHarness`, kept the
transcript itself, and gave each run only the last 20 wakes; the launch-config
design, `dev-notes/design/launch-config.md`, replaced it.)

Scope state is host state, under the Tau home (`TauPaths().home`), which the
host is given:

```text
<tau home>/adapters/
  principals.toml            # the correlation table (section 9)
  memory/<audience id>.md    # memory stores (section 8)
  <adapter>/
    cursor.json              # the adapter's last cursor
    <scope id>/
      scope.json             # the ref, the disposition, whether a run finished
      backlog.jsonl          # events recorded since the last wake
      messages.jsonl         # the scope session's transcript
```

The scope id is a hash of the ref, which keeps platform identifiers out of file
names. When the host starts, it wakes again any scope whose last run did not
finish.

Inbound content enters a session as an escaped envelope, a `CustomMessage` with
`custom_type="adapter_event"`, as `comms.md` section 8.1 describes. The envelope
is a hint to the model; the boundary is the tool set.

The owner's own **operator** session keeps its place in `comms.md`, but is not
part of v1. When it comes, it acts on owner events and on work it chooses, such
as an RSS sweep, and wakes scopes through the same path. Scoped sessions reach
it only through a capped, structured escalation marked untrusted (`comms.md`
section 7.5).

## 7. Reading reach

Agents often need to read beyond their own scope: to look at the rest of a
channel before joining a thread, or to answer "what did I miss this week?".
Reading is part of the `Grant`:

| Reach | Covers | Example |
| --- | --- | --- |
| `scope` | the scope itself | an engaged thread |
| `container` | what holds the scope, such as its channel | a triage run reading the channel |
| `requester` | what the bot and the requester can both see | "summarise what I missed", in a direct message |
| `all` | everything the bot can see | the owner's operator |

Reach comes from the policy, for a functional need, or from the requester's
principal and roles (section 9). The adapter decides what each reach means on
its platform. A platform without membership data, such as email, grants nothing
beyond `scope`.

What browsing returns is other people's text, so it comes back as escaped tool
output, and reading never brings write tools with it.

## 8. The audience rule and memory

The host checks one rule before it starts a run:

> A session may read reach R and write to audience W only if everyone in W can
> already see R.

`Audience` is the adapter's answer to "who sees what this scope's tools write",
in its own users' ids, or as a group it cannot list:

```python
@dataclass(frozen=True)
class Audience:
    key: str                       # stable, e.g. "dm:U012ABC", "channel:C042"
    members: frozenset[str] | None # this adapter's user ids; None: unlisted
```

An adapter never sees a principal id. The host pairs each member with the
adapter's name and maps it through the correlation table (section 9). An
audience with a member the table does not know, or knows twice, is not known.

In v1 the host applies the rule in the cases it can decide, and refuses the run
otherwise:

- reach `scope` or `container` is always allowed, since the audience is the
  scope's own;
- reach `requester` is allowed only when the audience is exactly one known
  principal, the person the scope is private to, such as a direct message;
- reach `all` is allowed only when the audience is exactly the owner.

A thread whose membership grows keeps what it read earlier in its transcript. v1
accepts that.

**Memory.** A memory store is a Markdown file per audience,
`memory/<hash of audience key>.md`, offered through two host tools, `recall()`
and `remember(text)`, capped in size. A session is given only the store of its
own audience. So Alice's private memory exists only in sessions whose audience
is Alice, and a shared channel's sessions use the channel's store. That is what
keeps private data out of shared channels in code, not in prompts.

## 9. Principals and the correlation table

A principal is a person known across adapters. v1 has one source of links, a
table the owner maintains by hand at `<tau home>/adapters/principals.toml`:

```toml
[[principal]]
id = "alice"
roles = ["admin"]
links = [
  { adapter = "slack", user = "U012ABC" },
  { adapter = "github", user = "alice-gh" },
]
```

- The host reads it; no adapter does. An adapter knows only its own users' ids,
  in `Sender` and `Audience`, and the host pairs each with the adapter's name,
  so the same id on two adapters is two identities. The table is the only thing
  that says two identities are one person. Text in a message is never used for
  identity.
- Every link in it is trusted, because only the owner writes it. Nothing else
  creates links, so a profile field claiming an identity does nothing.
- A platform identity listed under two principals is refused, and reported.
- The host rereads the table at every wake, so editing it revokes a link.
- Roles are a list per principal: `owner`, `admin`, `member`. The host gives one
  role meaning: `owner` is the only principal that can receive `all` reach.
  Policies are not shown roles yet (see below).
- Ids must stay stable and must not be ones a user controls. A link names a
  platform's id for the user (a Discord or Slack user id), never a display name
  or handle the user may change. A principal's id names what is theirs (memory,
  a workspace), so renaming one orphans those.
- Unknown keys in a `[[principal]]` are refused, so a misspelt grant is an
  error, not silently no grant. Its grant is `workspace`, a local directory.

**A scope is planned as itself.** A policy plans a wake from the scope alone,
never from who spoke in it last. A shared thread belongs to its channel: its
tools, reach and memory are the channel's, whoever's messages a run carries, so
a message steered into a running wake cannot change what the wake may do. A
person's own reach comes only from a scope whose audience is that person.

A request in a shared thread to act for its sender ("@bot draft a fix for this
in my workspace") is handed off: the thread's run names the message, the host
finds its sender through the table, and the work runs in that person's own scope
once they confirm it there (`adapters-handoff.md`). Such a scope may work in a
workspace the owner lists for them (`adapters-workspace.md`).

This revises `comms.md` sections 2 and 5, which had one owner and two tiers. The
owner is now the principal with the `owner` role, and other principals can hold
roles that widen their reach.

## 10. The examples

Both live under `examples/adapters/`, one package each, using only the standard
library and Fram. Each had a `run.py` that built a host for a real model, and
tests under `tests/` run them with fake providers. They are now launch configs
that `fram --conf` runs (`dev-notes/design/launch-config.md`).

### 10.1 A kanban board

The board is [euisuh/kanban](https://github.com/euisuh/kanban): one
`board.json`, five columns (`backlog`, `todo`, `doing`, `review`, `done`), and a
small standard-library web server that is the board's only writer.

- The adapter talks to that server's HTTP API (`GET /api/board`,
  `POST /api/cards`, `PATCH /api/cards/<id>`) with `urllib`. Writing the file
  directly would race the server, which locks it only within its own process.
  Tests use a small fake of that API.
- Each poll reports every card in `todo`, and every card in `doing` whose
  `updatedAt` changed since the bot last wrote it.
- The adapter claims each `todo` card in its poll by moving it to `doing`, which
  also stops it being reported again. The policy cannot: it is code with no
  access to the board. The policy wakes every event's scope `engaged`, so a
  human edit to a card in `doing` wakes it again with the new text. A crash
  after the move and before the host records the event is covered by the cursor:
  the next poll finds the card in `doing` with a stamp it has not seen, and
  reports it as `edited`. A crash once the run is started is covered by waking
  unfinished runs at start (section 6).
- A card's scope host offers `read_card`, `update_notes`, `move` (to `review` or
  `backlog`, never `done`) and `add_card`, which creates a card in `backlog`
  whose notes name the parent card. A run that ends with its card still in
  `doing` puts it back in `backlog` with a note, unless the run was cut short by
  shutdown, so a card the robot gave up on does not look worked on.
- The board is owner-tier input: whoever can edit it can instruct the bot. Its
  audience is the owner.
- Fram serves the board itself from a vendored, unchanged copy of euisuh/kanban
  (`src/tau_coding/adapters/kanban/vendor/`), so the robot's board is upstream's
  page, not a lookalike. `server.py` only runs it the robot's way: one board, no
  login, 127.0.0.1 only, writes only as JSON at the board's own address.
- euisuh/kanban stamps `updatedAt` in whole seconds, so a person's edit can
  carry the same stamp as the robot's write just before it. The cursor keeps a
  digest of each card's content beside its stamp, and a card with a stamp it has
  seen but content it has not is an edit.

### 10.2 Receipts to a ledger

- `receipt_bot/ledger.py` is a minimal one-file ledger: a subset of the Ledger
  and hledger plain-text format (a dated description line, indented postings, at
  most one posting with its amount left out, `;` comments, one commodity per
  transaction, `Decimal` amounts), with `check`, `balances`, `register` and
  `append`. A file it writes opens in hledger. `append` writes only a
  transaction that parses back unchanged.
- The adapter watches one folder and is given the ledger's path and a list of
  allowed accounts. Each poll reports every image (`.jpg`, `.jpeg`, `.png`,
  `.webp`) whose size has not changed since the last poll and whose hash is not
  yet in the ledger, once. PDFs and HEIC wait, because Fram cannot turn them
  into images today.
- A receipt's scope host offers `read_receipt` (the image, for a model that
  accepts images), `write_metadata` and `post_transaction`.
- `write_metadata` writes `<receipt>.toml` beside it (`lunch.jpg.toml` for
  `lunch.jpg`): merchant, date, total, currency, category, notes. The standard
  library reads TOML but does not write it, so the example has a small writer
  for this flat table, with escaping.
- `post_transaction` builds the transaction with the ledger module, which
  refuses newlines and stray `;` in any field, checks that it balances and that
  its accounts are allowed, and appends it with a `; receipt: <sha256>` comment.
  The ledger is the record of what is done. A run cut by a crash, or ended by a
  model error, between the metadata and the posting runs again when the host
  starts. The adapter finds posted receipts by scanning for `; receipt:` lines,
  so a line outside the subset in the owner's ledger does not stop its polls.
- The currency is a three-letter code or one of `$ € £ ¥`, and a description may
  not start with `*`, `!` or `(`, which Ledger reads as a status or a code.

## 11. The fake chat

A test fixture, not an example: an in-memory chat adapter with two users, a
shared channel, threads and direct messages, and a correlation table. Tests on
it show:

- triage on a new thread, recording while declined, and re-triage on a mention;
- a session in the shared channel has the channel's memory and not a user's
  private memory, and its `requester` reach is refused;
- a direct-message session gets `requester` reach, its audience being one
  principal;
- an identity in two principals is refused;
- events steered into a running wake.

## 12. Deferred

Each waits for a bot that needs it:

- serving adapters over the wire, and credentialed executors (section 13);
- the operator session, and operator-started scoped sub-agents;
- sealed tokens for scopes that outlive a connection; the host's `scope.json`
  suffices while the host is the only holder;
- separate triage and engaged sessions;
- compaction of scope transcripts;
- link providers as code, assurance levels, directory sync, linking by proof of
  control;
- per-resource grants beyond roles;
- revoking a scope during a run;
- uploads, budgets per scope, retention of private memory;
- a `fram` command to run a bot;
- real Discord, Slack, GitHub and IMAP adapters.

## 13. Phases

Each is a short series of atomic commits.

1. This note.
2. The ledger, with tests.
3. `tau_exec.adapters`: the adapter types and the registry with its credential
   rule.
4. The host, in `tau_coding.adapters`: scope store, dispositions, policy,
   transcripts, runs with `AgentHarness`, envelopes, decision tools.
5. Principals, memory and the audience rule.
6. The kanban example.
7. The receipts example.
8. The fake chat tests.

Then, outside v1: the routing table, `ToolHost`, and serving the registry over
`tau-exec --socket`; then the first real adapter.

## 14. How this maps to Pi's design

Pi has no adapter layer. The design keeps Pi's separation: `tau_agent` does not
change, and a scope's session is an `AgentHarness` with tools, like any other.
Adapters are resource-side code reached only through tools, and the host that
routes events is application code beside the CLI and the TUI.
