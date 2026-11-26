# The wire protocol, version 1

This is the protocol `tau_wire` speaks, written down as it was built in phase
P1, so that a second implementation, or a later change to this one, has a fixed
thing to agree with. It is frozen: a change to anything on this page is a new
layout version (the last byte of the preamble) or a new build version (the
`hello` call), and is recorded here.

Section 7 of [disaggregation.md](disaggregation.md) says why the protocol is
shaped this way. This page says only what is on the wire and what each side must
bound. Where the two disagree, this page describes the code, and the list "Where
P1 was built differently" in the design says how the difference came about.

The names in `code font` are those of `src/tau_wire/`. The tests named at the
end of each part are where the rule is held.

## 1. The link

A link is a reliable, ordered stream of bytes in each direction: a Unix socket,
a socket pair, or the in-process pair the tests use. The protocol asks nothing
else of it, and gives it no framing of its own.

Each side writes the preamble first, before it reads anything:

```text
54 41 55 57 49 52 45 01        "TAUWIRE", then the layout version, 1
```

A side that reads eight bytes that are not exactly these closes the link. The
layout version covers this page's sections 1 to 3: the preamble, the header and
the payload encoding.

## 2. Frames

After the preamble each side sends frames. A frame is a 24-byte header and then
its payload. All header fields are big-endian and unsigned.

```text
 0               8               16          20   21    22        24
 | capability_id | correlation_id|  length   |kind|flags| reserved| payload
 |      u64      |      u64      |    u32    | u8 | u8  |   u16   |
```

A receiver refuses a header, before it reads or allocates any of the payload,
when:

- `length` is over the frame bound (section 9);
- `kind` is not one of the ten below;
- `flags` or `reserved` is not zero;
- the kind is `ACK` or `RESUME` and either ID is not zero.

Refusing a header ends the connection.

| Kind | Name | `capability_id` | `correlation_id` | Payload |
| --- | --- | --- | --- | --- |
| 1 | `CALL` | the target, hosted by the receiver | a new call ID, never 0 | `[method, arguments]` |
| 2 | `RETURN` | as in the call | the call's ID | the result |
| 3 | `ERROR` | as in the call | the call's ID, or 0 | an error map |
| 4 | `ITEM` | a sink the receiver hosts | the item's number, from 0 | one item |
| 5 | `END` | the sink | the number of items sent | `null`, or an error map |
| 6 | `CANCEL` | the call's target | the call's ID | none: `length` is 0 |
| 7 | `RELEASE` | a capability the receiver hosts | 0 | the references given back, an integer |
| 8 | `CREDIT` | a sink the sender hosts | 0 | further credit in bytes, an integer above 0 |
| 9 | `ACK` | 0 | 0 | counted frames received, an integer |
| 10 | `RESUME` | 0 | 0 | `[token, received]` to ask, `received` to agree |

Kinds 1 to 8 are **counted**. Each side counts the counted frames it has
received since the connection began, whatever came of them, and that count is
the only sequence number there is. `ACK` and `RESUME` are about one link, are
not counted and are never sent again.

Held by `tests/test_wire_frames.py`.

## 3. Payloads

A payload is exactly one CBOR item (RFC 8949), with nothing after it. The
receiver checks its structure before it builds any value, and accepts this
subset only:

- unsigned and negative integers, byte strings, text strings, arrays, maps;
- the simple values `false`, `true` and `null`;
- floats of 16, 32 or 64 bits that are finite: no infinity and no NaN;
- strings, arrays and maps of definite length only;
- map keys that are text strings, with no key twice in one map;
- two tags and no others (section 4).

An item need not be in its shortest form.

The check enforces three bounds (`Limits`), and a payload that breaks one ends
the connection:

| Bound | Default | What it counts |
| --- | --- | --- |
| `max_nesting` | 64 | arrays, maps and tags inside one another |
| `max_collection` | 1,000,000 | entries in one array, or pairs in one map |
| `max_items` | 1,000,000 | items in one payload, of every kind, at every depth |

A collection that claims more entries than the bytes left in the payload could
hold is refused when its head is read.

The values a payload carries are shaped by the declared types of the method
being called (`tau_wire.schema`). Each declared type has one form:

| Declared type | On the wire |
| --- | --- |
| `None` | `null` |
| `bool` | `true` or `false`, and never an integer |
| `int` | an integer within `-2**63` to `2**64 - 1`, and never a boolean |
| `float` | a float. A sender turns an integer into one; a receiver refuses an integer |
| `str` | a text string |
| `bytes` | a byte string |
| `Literal[...]` of strings, integers or booleans | the value itself, which must equal one of those listed and be of its type |
| a `NewType` | as the type it is made from |
| a `NewType` with a declared form | as the form's type. `WsPath`, the only one, is a byte string: the path in UTF-8, with a byte that is not UTF-8 carried as itself |
| a dataclass | a map from field name to value, with every field present, defaulted or not, and no other key |
| `Sequence[T]`, `list[T]`, `tuple[T, ...]` | an array |
| `tuple[A, B]` | an array of exactly that length |
| `frozenset[T]` | an array with no member twice |
| `Mapping[str, T]`, `dict[str, T]` | a map |
| a union, `A \| B` | the form of one of its arms, with no tag to say which |
| `object`, `Any` | any plain data: `null`, booleans, integers in range, floats, text, bytes, and arrays and maps of these |
| an interface, a sink | a capability tag (section 4) |

A union is not tagged. The receiver tries its arms in the order they are written
in the declaration and takes the first that the value fits, so the arms of a
union on the wire must not overlap: `int | None`, two dataclasses with different
fields. The sender picks its arm the same way.

A receiver refuses a value that is not exactly of the declared type: the call is
answered with `bad_arguments`, and a reply of the wrong type fails the call on
the caller's side. CBOR text is UTF-8, so text that is not Unicode (a Python
string with a lone surrogate) cannot be sent: the sender raises `EncodeError`
and sends nothing.

Held by `tests/test_wire_payload.py` and `tests/test_wire_interface.py`.

## 4. Capabilities

A capability is an object one side hosts and the other may call. Each side keeps
a table from capability ID to object. An ID is 64 random bits, except 0, which
is the bootstrap capability each side hosts from the start and which is never
released.

A capability travels inside a payload as one of two tags:

| Tag | Content | Meaning |
| --- | --- | --- |
| `0x74617501` | `[id, interface]` | the sender hosts this, and grants one reference |
| `0x74617501` | `[id, "Sink", window]` | the same, for a sink, with its window in bytes |
| `0x74617502` | `id` | one of the receiver's own, which the sender holds |

`interface` is the interface's name, a text string. Each time a capability is
sent its entry gains a reference. The holder gives references back with
`RELEASE`, and the host closes the object when the last one goes. A side that
receives a capability it will not use, in a call it refuses, a reply nobody
waits for or an error's `data`, releases it at once. A `RELEASE` of more
references than were granted ends the connection.

A capability that arrives in an `ERROR` frame's `data` is released and not used:
an error carries data only.

A capability tag whose content is not one of the forms above, such as `[5, 7]`
or a text string, is a value that does not fit its declared type: the call is
answered with `bad_arguments`, the well-formed capabilities in it are released,
and an arm of a union after the one it failed is still tried.

Held by `tests/test_wire_exports.py`.

## 5. Calls

A `CALL` carries `[method, arguments]`: a text string and a map from parameter
name to value. Every parameter of the method is in the map, whether or not the
declaration gives it a default, and no other key is: a default belongs to the
caller's side, which fills it in before sending. A map with a parameter missing
or a key too many is answered with `bad_arguments`. Its correlation ID is chosen
by the caller, is never 0, and is not the ID of another of that side's calls
still in flight; a `CALL` that breaks either rule ends the connection. The two
directions number their calls separately. Calls run concurrently and their
replies come in any order.

Every call gets exactly one reply: a `RETURN` with the result, or an `ERROR`
with an error map:

```text
{"code": text, "message": text, "data": any}        "data" may be absent
```

A map with another key, or without a text `code` and `message`, ends the
connection. The codes are:

| Code | Meaning |
| --- | --- |
| `no_such_capability` | the ID is not in the receiver's table |
| `no_such_method` | the interface has no such method |
| `bad_arguments` | the payload or the arguments are not of the declared types |
| `denied` | the receiver will not do this for this caller |
| `not_found` | what was named does not exist |
| `overloaded` | too many calls are in flight |
| `version_mismatch` | `hello` only: the two sides are different builds |
| `resume_refused` | `RESUME` only: there is nothing to resume |
| `closed` | the object, or the connection, is over |
| `failed` | the method raised |
| `cancelled` | the call was cancelled |

An interface may map its own exceptions to a code and a `data` value, and back
(`interface(..., to_error=, from_error=)`). An exception that is not mapped is
sent as `failed` with `data` of `{"type": name}`. The message is the fixed text
`the call failed` unless the serving side was told not to redact
(`redact_errors=False`), when it is what the exception said. An error map too
large to send is replaced by its code and a fixed message.

An `ERROR` frame with correlation ID 0 answers no call. It is how a side says
the connection is over, with the code `closed`, so that a peer holding a grace
period does not wait it out.

Held by `tests/test_wire_connection.py` and `tests/test_wire_interface.py`.

## 6. Cancellation

A caller that no longer wants a reply sends `CANCEL` with the call's IDs and an
empty payload. The handler is cancelled. The call still gets its one reply: the
result if the handler had finished, and otherwise an `ERROR` with the code
`cancelled`. A `CANCEL` for a call that has replied already is ignored, since
the two frames may have crossed.

A caller with a deadline sends `CANCEL` when the deadline passes, waits
`cancel_grace` seconds for the reply, and then forgets the call. A reply that
arrives later is dropped, and the capabilities in it are released.

Held by `tests/test_wire_cancellation.py` and `tests/test_wire_faults.py`.

## 7. Streams

A stream is a sequence of items sent to a sink. The side that wants the items
hosts the sink and passes it as a capability with a window (section 4). The
window is above 0 and at most `2**31` bytes, or the call that carried the sink
is refused with `bad_arguments`.

The producer sends each item as an `ITEM` frame addressed to the sink, numbered
from 0 in the correlation ID, and ends with one `END` frame whose correlation ID
is the number of items sent. The `END` payload is `null`, or an error map if the
stream failed. That map is exactly `{"code": text, "message": text}`: unlike the
map of an `ERROR` frame it has no `data`, and an `END` with any other payload
ends the connection. `END` gives back the producer's reference to the sink.

Credit paces the producer:

- An item costs its payload length plus 24, the size of its header.
- The producer starts with credit equal to the window. It sends an item only
  when its credit is at least the item's cost, or at least the window if the
  item costs more than a window. Sending subtracts the cost.
- The consumer grants credit back with `CREDIT` as its own sink takes items.
- A consumer that receives an item the producer had no credit for, an item out
  of sequence, an item after `END`, or an `END` with the wrong count, ends the
  connection.

A producer is also held by its send buffer (section 9), whatever credit it was
granted.

If the consumer's own sink fails while the call that carried it is still in
flight, the consumer cancels that call and grants no more credit until the call
is over.

Held by `tests/test_wire_streams.py` and `tests/test_wire_faults.py`.

## 8. Starting and resuming a connection

### The handshake

The side that opened the link sends, as its first frame, a `CALL` of `hello` on
capability 0:

```text
["hello", {"offer": {"version": text, "max_frame": uint, "grace_seconds": uint,
                     "auth": bytes or null, "want": text}}]
```

The reply is a `RETURN`:

```text
{"version": text, "max_frame": uint, "grace_seconds": uint,
 "resume_token": bytes, "root": capability}
```

- `auth` is at most 4096 bytes, and is shown to the acceptor's check if it has
  one. A caller that fails it gets `denied`. This is checked first, so that only
  a caller let in learns the acceptor's version.
- `version` must equal the acceptor's own, byte for byte. Otherwise the reply is
  `version_mismatch`, with `data` of
  `{"version": its own, "offered": the caller's}`, and the acceptor closes the
  connection. `offered` is the first 80 characters of what the caller sent.
- `max_frame` offered is within 4096 to `2**31 - 1`. The reply's is the smaller
  of the two sides', and is the frame bound from then on.
- `grace_seconds` offered is within 0 to 86400. The reply's is the smaller of
  the offer and the acceptor's limit. Above 0, the connection is resumable.
- `want` names the root interface. A name the acceptor does not serve gets
  `not_found`.
- `resume_token` is 32 random bytes. `root` is a capability for the interface
  asked for.

The protocol compares `version` and gives it no other meaning. The two ends that
`tau_exec` sets up (`serve_executor`, `connect_executor`) use
`source_version("tau_wire", "tau_exec")`, so that they agree only when they are
the same build: the text `src-` and the first 32 hexadecimal digits of a SHA-256
taken over, for each package in name order and each of its `.py` files in path
order, the bytes of `package/relative/path` and a zero byte, and then the
SHA-256 of the file. An implementation in another language cannot produce that
value and does not need to: both ends of a deployment are given the same string.

The acceptor ends the connection if the first frame is anything but this call or
a `RESUME`, if a second `hello` arrives, or if no first frame has arrived whole
within `handshake_seconds` of the link being accepted. The caller gives up if no
reply has arrived within its own `handshake_seconds`.

Until the handshake is done the acceptor takes frames of at most 64 KiB, and a
larger one ends the connection before its payload is read. Once the first frame
has arrived it reads nothing more until it has answered `hello`. A peer that has
not been let in can therefore make it decode one small frame and no more.

### Acknowledgement and resumption

A side of a resumable connection keeps every counted frame it sent until the
peer acknowledges it. `ACK` carries the number of counted frames the sender has
received. It is sent within a second of a frame arriving, or sooner once 64 KiB
has arrived unacknowledged. A count may not take in a frame the receiver has not
finished writing, and an `ACK` that does ends the connection. A connection that
is not resumable sends no `ACK` and keeps nothing, and one that receives an
`ACK` ends.

When the link is lost, the side that opened the connection opens a new link,
writes the preamble and then, where `hello` would be, a `RESUME` with
`[token, received]`. The acceptor answers with a `RESUME` carrying its own
count, or with an `ERROR` frame with the code `resume_refused` and then closes
the link. Each side drops the frames the other has counted and sends the rest
again, in order. Frames continue from there as if nothing had happened.

- A token is compared in constant time. An unknown token is refused.
- A count the peer cannot have, more than was sent or fewer than was already
  acknowledged, is refused.
- The acceptor's side can be resumed only once the peer has acknowledged the
  welcome, with a count that takes it in, which shows the token arrived. A link
  lost before that ends the connection.
- A link is taken as lost when a read or a write fails, or when sent frames stay
  unacknowledged for 15 seconds.
- The connection ends when no link has resumed within its grace period.

Held by `tests/test_wire_bootstrap.py`, `tests/test_wire_resumption.py` and
`tests/test_wire_faults.py`.

## 9. Bounds

Every figure a peer could push on is bounded. The defaults are those of
`Connection` and `Acceptor`; each is a constructor option.

| Bound | Default | When it is reached |
| --- | --- | --- |
| frame payload (`max_frame`) | 16 MiB | the connection ends, before the payload is read |
| frame payload, before the handshake is done | 64 KiB | the connection ends, before the payload is read |
| payload nesting, collection, items | 64; 1,000,000; 1,000,000 | the connection ends |
| exports (`max_exports`) | 65536 | the message that would add one is not sent |
| calls in, in flight (`max_inbound_calls`) | 1024 | the call is refused, `overloaded` |
| calls out, in flight (`max_outbound_calls`) | 65536 | the call fails locally, `overloaded` |
| stream window (`stream_window`) | 256 KiB, at most `2**31` | the producer waits; an overrun ends the connection |
| send buffer (`send_buffer`) | 64 MiB | a call, a result and an item wait for room |
| send buffer, hard | twice the bound and a frame | the connection ends |
| time for `hello` (`handshake_seconds`) | 30 s | the connection ends, or `connect` raises |
| time to write a refused resume | 1 s | the link is closed |
| unacknowledged frames | 15 s | the link is taken as lost |
| one attempt to resume | 30 s | another link is tried |
| grace period (`grace_seconds`) | 0 asked by `connect`; an acceptor grants at most 60 s (`grace_limit`); never over 24 h | the connection ends |
| reply after `CANCEL` (`cancel_grace`) | 2 s | the caller forgets the call |
| handlers and targets at the end (`close_grace`) | 5 s | they are left behind, with a warning |
| the search for a new link, at the end (`close_grace`) | 5 s | it is left behind, with a warning |

The send buffer holds what is unwritten and, on a resumable connection, what is
unacknowledged. The small frames, a refusal, `CANCEL`, `RELEASE`, `CREDIT` and
`END`, do not wait for room, which is why there is a hard bound as well: a peer
that sends calls and reads no answers reaches it.

What these bounds do not hold is time. A payload is checked item by item in
Python before it is decoded, which takes the event loop a few tenths of a second
for each megabyte of the smallest items, so a peer that is let in and sends
frames at the bound can keep the loop busy for seconds at a time. A peer that
has not been let in can send one frame of 64 KiB. Who is let in is the limit
here.

## 10. What the fault tests hold

`tests/test_wire_faults.py` drives one side by hand, a frame at a time, as a
peer that breaks these rules. Each test fails if the bound it names is removed.

| Fault | Bound that holds |
| --- | --- |
| a producer sends items without credit | the consumer's credit check (section 7) |
| a consumer grants no credit | the producer waits for credit (section 7) |
| a consumer reads nothing, with a vast window or credit it never earned | the send buffer (section 9) |
| a peer reads nothing and sends calls that are refused | the hard bound on the send buffer (section 9) |
| a sink is passed with a window over `2**31` | the window check (section 7) |
| a capability tag is malformed | `bad_arguments`, and the rest is released (section 4) |
| a call is never answered, with a deadline | `CANCEL`, then `cancel_grace`, then the call is forgotten (section 6) |
| calls are never answered, with no deadline | `max_outbound_calls`; all end with the link |
| the peer never answers `hello` | the caller's `handshake_seconds` |
| the peer stops part way through its `hello` | the acceptor's `handshake_seconds` |
| the peer asks to resume and reads nothing | the second allowed for the refusal |
| the caller closes anywhere in its `hello`, or before it acknowledges its welcome | nothing is kept for a token nobody is known to hold |
| a peer acknowledges a frame still being written, or acknowledges at all on a connection that is not resumable | the check of an `ACK` (section 8) |
| the acceptor closes anywhere in its welcome | the caller is resumable only once welcomed |

## 11. The interfaces of version 1

These are the interfaces `tau_exec` declares on this protocol
(`tau_exec.remote`, `tau_exec.remote_executor`). The name in the heading is the
one that travels in a capability tag and in `want`. A method not listed is
answered with `no_such_method`, whatever the object behind it has. The
dataclasses named are those of `tau_exec.workspace` and `tau_exec.executor`, and
travel as section 3 says; their fields are part of what `version` stands for.

`Bootstrap`, capability 0 of the accepting side:

| Method | Arguments | Result |
| --- | --- | --- |
| `hello` | `offer: Hello` | `Welcome` |

`Workspace`:

| Method | Arguments | Result |
| --- | --- | --- |
| `info` | none | `WorkspaceInfo` |
| `stat` | `path: WsPath` | `FileStat \| None` |
| `read_file` | `path: WsPath`, `offset: int`, `limit: int \| None` | `FileChunk` |
| `read_files` | `paths: Sequence[WsPath]`, `max_bytes_each: int` | `Sequence[FileChunk \| None]` |
| `write_file` | `path: WsPath`, `data: bytes`, `create_parents: bool` | `FileStat` |
| `replace_file` | `path: WsPath`, `data: bytes`, `expected: bytes` | `FileStat` |
| `remove_file` | `path: WsPath`, `missing_ok: bool` | `null` |
| `edit_file` | `path: WsPath`, `edits: Sequence[TextEdit]` | `EditResult` |
| `list_dir` | `path: WsPath` | `Sequence[FileStat]` |
| `glob` | `pattern: str`, `root: WsPath \| None`, `limit: int` | `Sequence[WsPath]` |
| `which` | `names: Sequence[str]` | `Mapping[str, WsPath \| None]` |
| `exec` | `spec: ExecSpec`, `output: Sink[bytes]` | a `Process` |
| `fork` | `kind: "worktree" \| "sandbox"`, `label: str` | a `Workspace` that is a fork |
| `start_job` | `spec: JobSpec` | a `Job` |
| `reclaim_job` | `token: bytes` | a `Job` |
| `list_jobs` | `limit: int` | `Sequence[JobInfo]` |
| `sweep_jobs` | `older_than: float` | `int` |
| `watch_jobs` | `events: Sink[JobInfo]` | a `Process` |
| `aclose` | none | `null` |

A fork is a `Workspace` by name, so that it can be passed wherever a workspace
is. It answers two methods more, which a workspace that is not a fork answers
with `no_such_method`:

| Method | Arguments | Result |
| --- | --- | --- |
| `conclude` | `description: str` | `ForkResult` |
| `discard` | none | `null` |

`Process`:

| Method | Arguments | Result |
| --- | --- | --- |
| `wait` | none | `ExecStatus` |
| `kill` | `how: "term" \| "kill"` | `null` |

`Job`:

| Method | Arguments | Result |
| --- | --- | --- |
| `info` | none | `JobInfo` |
| `tail` | `start: int \| None`, `max_bytes: int` | `FileChunk` |
| `wait` | `timeout: float \| None` | `JobInfo \| None` |
| `kill` | `how: "term" \| "kill"` | `bool` |
| `persist` | none | `bytes` |

The token `persist` returns is the served workspace's own token with 16 bytes of
HMAC-SHA256 in front, keyed by a secret of the serving process. `reclaim_job`
takes only such a token, and only for a job whose `JobInfo` says `persisted`;
anything else, a job's id included, is `JobNotFoundError`. The bytes mean
nothing to the caller, and the key lasts as long as the serving process. A job
started through a `Workspace` and not persisted is ended when that capability is
closed or released, or its connection ends, unless the workspace was lent: a
lent workspace's jobs are the lender's.

`Executor`:

| Method | Arguments | Result |
| --- | --- | --- |
| `workspace` | none | a `Workspace` |
| `tool_specs` | none | `Sequence[ToolSpec]` |
| `prepare_arguments` | `tool: str`, `arguments: Mapping[str, object]` | `Mapping[str, object]` |
| `call_tool` | `tool: str`, `arguments: Mapping[str, object]`, `workspace: Workspace \| None`, `tool_call_id: str`, `hints: ModelHints`, `updates: Sink[ToolOutcome] \| None`, `overflow: Sink[bytes]` | `ToolOutcome \| StreamedOutcome` |

`Sink` has no methods: a sink is fed with `ITEM` and `END` frames (section 7).

These interfaces map the exceptions listed in `TRAVELLING_ERRORS` to an error
whose `data` names the type in `type`, and for an `OSError` gives its `errno`,
`strerror` and file name, so that the caller raises the same exception. The code
is `not_found` for `FileNotFoundError` and `JobNotFoundError`, `denied` for
`PermissionError`, `bad_arguments` for `ValueError` and `ToolInputError`, and
`failed` for the rest. The message of such an error is the exception's own text
and is not redacted. A caller shows the `type` of a `failed` error it has no
mapping for only if it is at most 200 characters and looks like a type's name.

Held by `tests/test_exec_workspace_conformance.py`,
`tests/test_exec_remote_workspace.py` and `tests/test_exec_remote_executor.py`.

### The session's interfaces

`tau_coding.session_wire` declares two interfaces more, for a frontend that
holds a session in another process. They are served by `tau serve` on its second
socket, and the `version` both ends must share there is a hash of the sources of
`tau_agent`, `tau_ai`, `tau_coding`, `tau_exec` and `tau_wire`
(`session_wire_version`): a frontend attaches with the build that serves.

`Json` in the tables is `bytes` that hold the UTF-8 JSON text of the value the
method's Python counterpart in `SessionClient` takes or answers. The session's
messages, events and records already have a JSON form, which the session file
and the JSONL protocol use, and they travel in it instead of being declared a
second time as section 3 types. A reply must fit a frame. What may not fit goes
to a `Sink[Chunk]` in pieces of at most 1 MiB: a `Chunk` is `kind: str`,
`data: bytes` and `last: bool`, and the pieces of one value up to the one with
`last` set are joined before they are parsed. The kinds are `state` (a
`SessionSnapshot`), `transcript` (the messages), `event` (one event of a run)
and `entries` (the session's entries).

`Session`, the root the accepting side offers under that name:

| Method | Arguments | Result |
| --- | --- | --- |
| `attach` | `events: Sink[Chunk]` | `int` |
| `detach` | `subscription: int` | `null` |
| `attach_frontend` | `frontend: Frontend \| None` | `null` |
| `emit_pending_session_start` | none | `null` |
| `prompt` | `content: str`, `events: Sink[Chunk]`, `streaming_behavior: str \| None`, `source: str`, `custom_type: str \| None`, `details: Json \| None`, `prepared: bool` | `null` |
| `queue_prompt` | `content: str`, `streaming_behavior: str`, `source: str`, `prepared: bool` | `Json` |
| `queue_follow_up_message` | `content: str`, `custom_type: str \| None`, `details: Json \| None` | `null` |
| `pop_latest_follow_up_message` | none | `str \| None` |
| `pop_latest_steering_message` | none | `str \| None` |
| `cancel` | none | `null` |
| `abandon_settle_hooks` | none | `null` |
| `will_auto_retry` | `message: Json` | `bool` |
| `run_terminal_command` | `command: str`, `add_to_context: bool` | `Json` |
| `handle_command` | `text: str` | `Json` |
| `reload` | none | `Json` |
| `read_resource_file` | `path: str` | `bytes` |
| `save_resource_file` | `path: str`, `data: bytes`, `expected: bytes` | `null` |
| `read_theme_files` | none | `Json` |
| `compact` | `instructions: str \| None` | `str` |
| `compact_detailed` | `instructions: str \| None` | `Json` |
| `set_auto_compaction_enabled` | `enabled: bool` | `null` |
| `set_auto_compact_token_threshold` | `threshold: int` | `null` |
| `set_reasoning_guard` | `enabled: bool`, `chars: int \| None` | `null` |
| `export` | `destination: str \| None`, `format: str \| None` | `str` |
| `set_session_name` | `name: str` | `str` |
| `select_model` | `choice: ModelChoice`, `commit: bool` | `null` |
| `describe_models` | `choices: Sequence[ModelChoice]` | `Json` |
| `set_provider` | `provider_name: str`, `persist_default: bool` | `null` |
| `reload_provider_settings` | none | `null` |
| `refresh_model_catalogs` | none | `null` |
| `toggle_scoped_model` | `choice: ModelChoice` | `Sequence[ModelChoice]` |
| `cycle_scoped_model` | `reverse: bool` | `null` |
| `set_thinking_level` | `level: str`, `commit: bool` | `null` |
| `cycle_thinking_level` | `commit: bool` | `null` |
| `new_session` | none | `str` |
| `resume` | `session_id: str` | `str` |
| `find_session` | `reference: str` | `str` |
| `tree_choices` | none | `Json` |
| `session_entries` | `entries: Sink[Chunk]` | `null` |
| `set_label` | `target_id: str`, `label: str \| None` | `float` |
| `branch_to_entry` | `entry_id: str`, `summarize: bool`, `custom_instructions: str \| None`, `replace_instructions: bool` | `Json` |
| `list_sessions` | `scope: str` | `Json` |
| `archive_session` | `session_id: str` | `bool` |
| `unarchive_session` | `session_id: str` | `bool` |
| `archive_project` | `cwd: str` | `bool` |
| `unarchive_project` | `cwd: str` | `bool` |

- `attach` answers a number for `detach`. The first items put to `events` are
  one `state` and one `transcript`, which together are the attachment. After
  them, each `state` is a change of the snapshot and each `transcript` replaces
  the messages.
- `prompt` answers when the run is over, and the run's events are `event` items
  put to `events` before that.
- `cancel` and `abandon_settle_hooks` are calls like the rest. The client does
  not wait for their answers.
- In a snapshot a tool is its name, label, description and schemas, and a
  command is its name, description and usage. Neither can be run by the
  frontend: a tool runs in the session's process, and a command is carried out
  by `handle_command`.
- There is no `aclose`. A frontend leaves by ending its connection, which
  detaches what it attached. The session is closed by the process that serves
  it.
- A frontend that does not read its `state` items is detached once 64 of them
  wait for it, with an error on the sink.

`Frontend`, which a client passes to `attach_frontend`:

| Method | Arguments | Result |
| --- | --- | --- |
| `notify` | `message: str`, `level: str` | `null` |
| `select` | `title: str`, `options: Sequence[str]`, `timeout: float \| None` | `str \| None` |
| `confirm` | `title: str`, `message: str`, `timeout: float \| None` | `bool` |
| `input` | `title: str`, `placeholder: str`, `timeout: float \| None` | `str \| None` |
| `editor` | `title: str`, `prefill: str`, `timeout: float \| None` | `str \| None` |
| `set_status` | `key: str`, `text: str \| None` | `null` |
| `set_widget` | `key: str`, `lines: Sequence[str] \| None`, `placement: str` | `null` |
| `set_title` | `title: str` | `null` |
| `set_editor_text` | `text: str` | `null` |

Both map the exceptions of `TRAVELLING_ERRORS` as the interfaces above do, and
besides them `RuntimeError`, `TypeError`, `KeyError`, `LookupError`,
`NotImplementedError`, `TimeoutError` and `AttributeError`. Any other is raised
at the caller as `RemoteSessionError`, which carries the name of the type.

Held by `tests/test_session_wire.py`, `tests/test_serve_wire.py` and
`tests/test_tui_remote_client.py`.

