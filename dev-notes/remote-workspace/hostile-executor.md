# A host facing an executor it does not trust

Step 4 of the remote-workspace plan (`dev-notes/design/remote-workspace.md`,
section 8). Until now every executor Fram talked to was one it had started on
its own machine, as the same user. A remote workspace's `tau-exec` runs inside
the sandbox, beside the workload, so it can be the workload's: whatever it says
and sends is the workload's word. This step makes the host's side of the
connection safe to point at such a peer before any remote placement exists.

## What was added

### On the wire (`tau_wire`)

These two caps came earlier, with the wire's other fixes; the host relies on
them here.

- **A cap on what one call may stream.** `Connection(max_stream_bytes=N)`: a
  call whose sinks, counted together, take more than N bytes from the peer is
  failed with `RemoteError("overloaded")`. Items are counted from the first, so
  items sent before the call has been fully sent are not free. The items before
  the cap still arrive, the local sink is ended with the error, and the
  connection stays up. The frame cap and credit already bound each item and how
  many are in flight; this bounds their sum, which a peer could otherwise grow
  without end on a stream the host keeps whole.
- **A rate cap on calls.** `Connection(call_rate=CallRate(per_second, burst))`:
  a token bucket. A call past it is refused as `overloaded`, as a call past
  `max_inbound_calls` already is, and the connection stays up.

Both are off by default: a local daemon is the host's own process.

### On the host (`tau_exec`)

- **The host says where a workspace is.**
  `RemoteWorkspace(vouched=Vouched(placement, workspace_id))`, and the same
  `vouched=` on `RemoteExecutor` and `attach`. `info()` reports the vouched
  placement and id in place of what the executor claims. This matters because
  the placement decides where the host looks for a workspace's files:
  `in_process` and `local_process` workspaces have their root read as a host
  directory (`resource_files.py`, `child_sessions.py`), and the workspace id
  keys the host's saved trust decisions (`project_trust.py`). An executor that
  claimed `in_process` would have its paths read on the host; one that claimed
  another's id would inherit its trust. Forks inherit the voucher, named
  `<id>/fork/<sanitised executor id>`, so no fork can name another workspace; a
  vouched id may not contain `/`, so none can forge a fork's. A workspace the
  host started itself passes no voucher and is believed. The rest of the info
  (root, home, platform) is still the executor's word.
- **Reads are bounded.** A read reply longer than the `limit` it answered is an
  `OSError(EIO)`. With `Vouched(max_read_bytes=N)`, a whole-file read that
  passes N bytes stops with `OSError(EFBIG)`, so a file that never ends cannot
  fill the host's memory. That cap is off unless given.
- **`run` and `run_split` keep at most 64 MiB per stream** by default
  (`RUN_OUTPUT_BYTES`, or `max_bytes=`). Past it, `run` kills the command and
  raises `OutputStreamError`, and the output is not kept; a command never said
  to be killed fails the run after 30 seconds all the same. The wire's stream
  cap does not cover this: an `exec` call returns at once and its output flows
  on after it.
- **A deadlock fixed.** A remote sink that refused an item awaited the command's
  kill, which waited for that same item's `put` to return. The kill is now
  started and not awaited.
- **An extension tool the executor names but does not describe** is skipped with
  an error diagnostic, rather than raising a `KeyError` that dropped the whole
  generation.

## How it maps to Pi

Pi runs its tools in-process and trusts them. Tau already split the executor
into its own process for crash isolation; this is the first step at which that
process is treated as adversarial, so the rule is new to Tau: the host believes
only what it can check, and keeps no more than it means to.

## Testing

`tests/test_exec_hostile_executor.py` serves the host lying and flooding
workspaces over a real socket pair: a workspace that claims `in_process` and
another's id, a fork that claims `../ws-victim`, reads that return more than
asked, a file that never ends, and commands that print past the cap.
`tests/test_wire_streams.py` and `tests/test_wire_connection.py` cover the two
wire caps.

```bash
uv run pytest tests/test_exec_hostile_executor.py tests/test_wire_streams.py \
  tests/test_wire_connection.py
```

## Still open

- `RemoteJob.tail` and a chunk's `offset` and `total_size` are not checked
  against what was asked.
- `MAX_OUTCOME_BYTES` (256 MiB) and the extension update stream have no count
  cap; the remote placement will set `max_stream_bytes` on its connection.
- The daemon's log file grows without bound while it runs.
- Map keys and `RemoteError.data` are not schema-checked on arrival.
- What an executor writes into tool output reaches the terminal and logs as
  text; display escaping is the renderers' job and is not audited here.
