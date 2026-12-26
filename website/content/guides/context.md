---
title: Managing context
description: Keep long sessions working with automatic and manual compaction, and control model effort with thinking modes.
---

A model can only read so much text at once — its **context window**. Long coding
sessions fill it up. Tau handles this with **compaction** (summarizing older
history) and lets you tune how hard the model works with **thinking modes**.

## Seeing context usage

The compact status below the TUI prompt shows provider-anchored active context as
`used/limit`. When no valid provider usage exists yet, it shows `?/limit` instead
of presenting the fallback estimate as provider-confirmed usage. Run `/session`
to see the detailed provider basis or fallback estimate:

```text
Estimated context tokens: <count>
Context window: <count>
Context window source: configured catalog | provider live catalog
Context token breakdown: system=<count>, messages=<count>, tools=<count>
Thinking mode: <mode>
```

After a successful model response, Tau uses the provider-reported token usage as
the authoritative size of the context processed by that response, then estimates
only messages added afterward. Before the first response, immediately after
compaction, or when no valid usage is available, Tau falls back to a deterministic
estimate (roughly `characters / 4` plus small per-message and per-tool overhead;
once the model's profile has measured its characters per token, that ratio
replaces the 4).
The fallback covers the system prompt, project context (`AGENTS.md`), skill
metadata, active message history, and tool schemas.

`/session` reports `Context token basis: provider=<count>, estimated
trailing=<count>` when provider usage anchors the active count. Otherwise it shows
the fallback system/message/tool breakdown. Provider usage from errored or aborted
responses is not trusted.

This is different from the cumulative token totals in the sidebar's **usage**
section. Cumulative usage adds the provider-reported input and output tokens from every request on the active
branch, including history later replaced by compaction. Repeatedly sending the
same context therefore increases cumulative input usage, while active context
consumption describes only what Tau expects to send next. The two figures are
not expected to match.

## Automatic compaction

By default, Tau compacts automatically when the estimate gets close to the
model's context window. It checks at these moments:

- when a turn is about to start: a new prompt, an extension's message that
  starts a turn, or a continue,
- between two turns of a run that is going on, and
- after a context-overflow error (force compaction regardless of the local estimate,
  then retry once).

When it compacts, Tau asks the model to summarize older messages, keeps a recent
suffix of the conversation, and continues. The original session file is never
edited — only the *active context* sent to the provider changes.

Tau does not compact after a run ends. A session waiting for your reply stays
idle: no summary request occupies the provider, and the summary is written only
once your reply exists.

The summarizer is told that the conversation is chronological and that later
messages supersede earlier ones, so a requirement you changed or a plan the
agent abandoned is recorded in its final form rather than alongside the version
it replaced. If the assistant's last question to you (its last message ending in
`?` with no reply from you after it) falls in the summarized part, Tau appends
it verbatim to the summary under `## Open Question to User`, so the answer you
type next still has the question it answers. Messages that extensions inject do
not count as your reply. This applies to automatic and manual compaction alike.

The summary is requested as a continuation of the conversation, so the provider
can read the transcript from its prompt cache; a separate summary request is the
fallback. Tau puts an index of the compacted range before the summary, citing
stable `#N` entry references. The agent's `history` tool turns a reference back
into the original entry, so compacted detail stays recoverable.

The default threshold follows the model's context window minus a reserve. Providers
that advertise an explicit runtime threshold can override that default. In particular,
Codex subscription sessions discover account/rollout-specific limits from Codex's
authenticated model catalog because those limits can differ from the public OpenAI API.
You can override the resulting threshold for a run:

```bash
tau --auto-compact-threshold 100000
```

Automatic compaction is best-effort: if summarization fails, Tau logs it and keeps
the original context. During successful overflow recovery, the TUI shows compaction
and retry progress instead of presenting the intermediate provider rejection as a
terminal error. The error becomes visible only if recovery cannot complete.

To change it while a session is running, without restarting, use `/autocompact`:

```text
/autocompact          # show the current threshold
/autocompact 100000   # compact once the context passes 100,000 tokens
/autocompact 80%      # 80% of the model's context window
/autocompact off      # turn automatic compaction off
```

The new value takes effect at the next compaction decision. Setting a value
after `off` turns automatic compaction back on. A malformed value, a token count
below one or above the context window, or a percentage outside 1%-100% is
rejected with a message, and the setting stays as it was. The change applies to
the current session only; it is not saved to your settings.

Unless you set one, the threshold is at most 150,000 tokens, so a very large
window still compacts before each call gets expensive. A value you set is capped
at the selected model's own limit while that model is active.

## Keeping the prompt cache over an idle

A session that waits for you loses its Anthropic prompt cache an hour after the
last request, and your next message pays to write the whole context back. Two
opt-in features act just before that expiry:

- **Keepalive** resends the last request, which reads the cache and so keeps it
  for another hour. It stops as soon as the reply starts, so each one costs a
  cache read and a token or two of output. A session sends at most
  `cacheWrite1h / cacheRead` of them in a row, 20 on Anthropic's prices: by then
  they have cost what one rewrite would have, so an idle never costs more than
  twice the cheapest choice in hindsight.
- **Timed compaction** compacts the session while the cache is still warm, at
  the last expiry the session lets happen, if the context is at least 60% of the
  auto-compact threshold. The summary reads the cache, and your next message
  writes only the much smaller compacted context. It does nothing while
  automatic compaction is off.

Both are off by default, and apply only to a conversation whose last reply was
written to the 1-hour cache, in a process that stays up while you are away: the
TUI, `--mode rpc` or `serve`. A print run exits when its run ends.

Turn them on per model in the
[catalog](/reference/configuration/#idle-prompt-cache), for one run with
`--cache-keepalive` and `--timed-compact`, or for the current session:

```text
/keepalive               # show the setting and what will happen
/keepalive on            # keep the cache warm while the session waits
/autocompact timed on    # compact before the cache lapses
/autocompact timed off
```

`/session` says what the session will do, for example *Prompt cache: warm until
14:05 (8 of 20 keepalives left); compacts at 14:00.* A keepalive's cost is
counted in the session's totals.

## Large tool results

A tool result larger than the inline limit does not go into context whole. Tau
saves the full text of every result to a file beside the session
(`<session>.outputs/<tool>-<call-id>.txt`), and the model sees a window of an
oversized one plus the path of a file that holds all of it, which it can page
through with `read` or search with `grep`. For `bash` and the other tools that
run in the workspace, that path is a copy the workspace keeps for itself
(`<session>.exec/outputs/<tool>-<call-id>.txt`), so it still works when the
workspace is on another machine. A `!` command's copy is
`bash-terminal-command.txt`, and later ones are numbered `-2`, `-3` and on. The
window is half the limit. It starts with a line saying the result was cut, such
as `[Output cut: 145 lines, middle omitted, see marker below.]`.

By default the window keeps both ends of the result: about 40% from the start
and 60% from the end, each cut between lines. A marker where the middle was
gives the omitted lines, the saved file, and any headings or definitions that
were left out:

```text
[… lines 25–88 omitted (3,100 chars); full output: <path>. Page it with read offset/limit or grep it. Omitted sections: Highlights (L30), Priorities (L41).]
```

A tool can ask for something else. `read` keeps as many whole lines from the
start as fit, and its marker points back at the source file and the offset to
continue from in place of the saved copy. A tool whose result is a finished
report, such as a sub-agent tool from an extension, can ask for it whole: such a
result is shown uncut up to 1/8 of the context window, and cut like any other
beyond that. See [`output_window`](extensions.md#tools) for how a tool declares
this.

The limit is 1/50 of the model's context window, between 2,000 and 4,000 tokens
(at about 4 characters per token): 8,000 characters on a window of 32K to 100K
tokens, and 16,000 on a 200K-token window. On a window under 32K tokens the
lower bound is 1/16 of the window, and never under 1,000 tokens. To change it,
set a token count in `~/.tau/settings.json`:

```json
{
  "toolResultInlineTokens": 8000
}
```

or for one run, in the environment:

```bash
TAU_TOOL_RESULT_INLINE_TOKENS=8000 tau
```

The environment variable wins over the settings file. The setting applies to
sessions started after the change; the variable is read on each tool call.

## Repeated tool calls

A model can lock onto one tool call, or a pair it takes in turn, and repeat it
for as long as a run lasts. Tau refuses a call that has already run twice among
the last ten calls with the same result each time. The refusal goes back to the
model in place of a result and says what to do instead, usually quoting what the
call gave. After plain output, such as a search's, it tells the model to use
what it has and answer if that is enough. A call whose result changes is never
refused, and a `write` or `edit` clears the record of earlier results, because a
read may now give something else. So does a `bash` command whose result differs
from its last run, or that has not run before, since it may have changed files
too. A call refused once is still refused after such a clear as soon as it gives
the same result again, unless it gave a different one in between.

A `bash` command that sleeps, such as `sleep 30; tail job.log`, may give the
same result five times, since that says only that the job is still running.
After ten waits with nothing new, it counts as any other command.

Tau also refuses a `bash` command that runs one of the session's tools as a
program, unless a program by that name exists on your `PATH`.

Eight refusals in a row stop the run, which ends as aborted with that reason. A
call that runs between them takes half a refusal off the count, but only when
its result is new in the run. So a model that slips new calls between repeats is
still stopped, unless at least two of its calls give something new for each
refusal.

A refusal is an ordinary tool result, so it does not invalidate the provider's
prompt cache.


## Replies cut off at the output limit

A reply that hits the output limit before making a tool call would end the run
with nothing done. Tau asks the model to act on its reasoning so far, up to
twice in a row. Replies that don't act on the request count toward a limit of
six per run.

## Empty replies

A busy local server can return a reply that ended normally but holds no text, no
tool call and no reasoning, which would leave you with no answer. Tau asks the
model to reply again, once per run, so a model that keeps answering empty still
stops.

## Runaway reasoning

When a model exposes its reasoning, Tau watches it as it streams. If the
reasoning starts going round the same text, or passes a budget, Tau ends that
reply and asks the model to act on what it has. A looped passage is left out of
the follow-up request; reasoning cut by a budget is kept so the model can build
on it. The text of a reply is watched for the same kind of loop until its first
tool call, and a reply cut for it is replaced by one line in later requests; the
saved session keeps what arrived. Repeated data and fenced code are not taken
for a loop there. After a budget cut, the request to act says it applies to the
next reply only, and stays in the history so the cached prefix is kept. It is
sent as user text, or as a system message where it falls on a chat completions
route that takes one: see [system
notes](/reference/configuration/#system-notes).

Any reply that holds reasoning and no answer or tool call, whether Tau cut it or
it ended that way by itself, carries a short bracketed line in later requests
that says so, because some providers do not accept a reply that holds reasoning
alone. The line is added only once another message follows the reply, and the
saved session keeps the reply as it arrived.

A budget applies when you set one, or when the thinking level is sent to the
provider only as on or off, so the level would otherwise have no effect. Those
level budgets are 4,096 characters for `minimal`, 8,192 for `low`, 32,768 for
`medium` and 65,536 for `high`. A budget is kept under the model's output limit,
with room left for the reply.

To change it while a session is running, use `/reasoning-guard`:

```text
/reasoning-guard          # show the current state and budget
/reasoning-guard 20000    # budget of 20,000 characters of reasoning per turn
/reasoning-guard off      # no loop cut, no budget, no tool-argument loop cut
/reasoning-guard on       # back to the default behaviour
```

The new value takes effect at the next provider request, even in the middle of a
run, and applies to the current session only. A value you set wins over the
`TAU_TURN_REASONING_CHARS` and `TAU_TURN_REASONING_TOKENS` environment
variables. To choose at startup, use `--reasoning-guard` or
`TAU_REASONING_GUARD`.

A low budget can cut long reasoning that was going somewhere. `off` also stops
Tau from ending a reply whose tool-call arguments have started repeating one
block of text, so a file that really holds that much repeated text can be
written in one call. Tau makes that cut only with providers that speak the chat
completions API, such as local and OpenAI-compatible servers; with other
providers there is nothing for `off` to change there. Repeated tool calls are
still refused.

## Malformed tool calls

Some models run a chat template's control tokens, such as `<|tool_call>`, into a
tool call's last string, or write a call as text and end the turn. Tau cuts the
leaked tail from an argument the call can run without, and says so in the
result. A call whose required value carries such a token is refused, with the
call to send instead, so a file that must contain those exact tokens can't be
written directly, by any tool, including a `bash` heredoc. Split the token
across strings in a command or script that joins them. A reply that ends with a
call written as text is asked again, up to twice in a row and four times a run.

## Manual compaction

Compact on demand any time:

```text
/compact
/compact focus on the database migration work
```

Optional text after `/compact` is added as extra focus for the summary. Like automatic
compaction, manual compaction summarizes an older prefix and keeps a recent suffix. If
there is not enough older context to summarize while retaining a real entry, Tau reports
that the context is too short to compact. Summary generation failures remain visible.

In the TUI, a manual compaction looks like a normal working turn: the prompt
activity indicator and terminal tab title animate while it runs, and a
turn-finished notification fires when it completes while the app is unfocused.
Press `Esc` to cancel a running compaction.

## Thinking modes

Some models can spend extra effort reasoning before answering. Tau exposes a
thinking level you can cycle:

```text
default → off → minimal → low → medium → high → xhigh → max
```

`default` leaves the choice downstream: Tau uses the provider catalog's
`thinking_default` if the model supports it, and otherwise sends no thinking
setting so the server decides.

- **Shift+Tab** cycles the thinking level (Tau starts at `medium`).
- **Ctrl+T** toggles whether reasoning tokens are shown (hidden by default).
  While they are hidden and the model is thinking, a line at the end of the
  transcript says so, and the answer or tool call takes its place. Scrolled
  back, that line shows above the prompt instead. Reasoning blocks are saved
  with the assistant response, so their original positions and visibility toggle
  are restored when you resume a session.

Thinking is model-aware: Tau enables it only when the active provider declares
supported levels for the active model. When it's unavailable, `/session` shows
the reason (e.g. the provider doesn't declare `thinking_levels`, or the model
isn't listed). Custom providers can opt in via `thinking_levels` in their config
— see [Configuration](/reference/configuration/#providers).

At startup Tau picks a valid level for the selected model automatically: a
remembered per-model choice wins, then `medium`, then the provider's own
default, then the first level the model supports. For example, `kimi-code:k3`
supports `low`, `high`, and `xhigh`; because `medium` is unavailable, it opens
at its `xhigh` catalog default.

You can also set the startup level from the command line with `--thinking`
(`-t`), for example `tau -t high` or `tau -t max -p "explain this"`. The flag
takes precedence over remembered and catalog defaults for that run but is not
saved as a new default; requesting a level the selected model does not support
exits with an error listing the available modes. In the TUI, use **Shift+Tab**
to cycle through the levels the current model supports.
