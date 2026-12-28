# Keeping the prompt cache over an idle

Status: built, in four phases (below).

A long-lived session (the TUI, `fram serve`, an RPC host) often sits idle
between runs. While it waits, its prompt cache expires: on Anthropic, an hour
after the last request touched it. The next message then pays to write the whole
context back, at twice the input price for a 1-hour entry. Two opt-in features
act just before that expiry:

- **Keepalive** resends the last request, which reads the cached prefix and so
  starts its lifetime again. It stops the moment the reply begins, so it costs a
  cache read and a token or two of output.
- **Timed compaction** compacts the session while the cache is still warm, when
  the context is already close to the size where auto-compaction would run. The
  summary request reads the cache, and the next message writes only the much
  smaller compacted context.

Both are off by default, enabled per model in the catalog, and overridable per
session from the CLI, the TUI and RPC.

## Fixed rules, no estimates

An earlier sketch estimated how likely the user was to come back from recorded
idle gaps. It was dropped for fixed rules: the same idle time and context size
always give the same action, and the behaviour can be stated in advance.

### Keepalive count: rent until rent equals the purchase

This is the ski-rental problem. A keepalive costs `C·r`, where `C` is the cached
context and `r` the cache-read price. Letting the cache lapse costs a rewrite,
`C·w`, if the user returns. Keep renting until the rent paid equals the
purchase, then stop:

    count = floor(w / r)

`C` cancels out, so the count depends only on the model's prices. With
Anthropic's 1-hour cache, `w = 2×` and `r = 0.1×` the input price, so the count
is 20: about 19 hours of idle covered after the last request.

The bound this buys, without predicting anything: an idle session never spends
more on keepalives than one rewrite of its context. Whenever the user returns,
the total is at most twice what perfect hindsight would have paid. A lower count
(a bot that is quiet overnight) keeps the bound.

The default count comes from the cost tier that fits the last request's prompt
size, `cacheWrite1h / cacheRead`. A catalog entry can set its own count. For a
model with neither, keepalive does nothing and `/session` says why: the count is
not guessed.

### Timed compaction: one threshold, checked at one moment

At the last expiry the session will not prevent, which is just before the final
keepalive's entry runs out, or the first expiry when keepalive is off:

- if the context estimate is at least `f ×` the auto-compact threshold, the
  session compacts;
- otherwise it lets the cache lapse.

`f` defaults to 0.6. It is chosen for quality, not cost: a context that big
would most likely reach the threshold within the next few runs, so compaction
happens a little earlier than it would have, not instead of never. The cache is
what makes doing it now cheap.

Timed compaction is a form of auto-compaction, so it does nothing when
auto-compaction is off for the session.

## When it applies

Only to a conversation whose last request was written to Anthropic's 1-hour
cache: `AssistantMessage.usage.cache_ttl == "1h"` on the session's current
model. That covers the TUI and bots (long-lived from their first request), OAuth
sessions, and any other session after its first idle. `_cache_ttl` in
`tau_ai/anthropic.py` explains why: a 1-hour request is not served from a
5-minute entry. A session on the 5-minute cache moves to 1 hour at its next
request after an idle anyway, so keeping its 5-minute entry alive would buy
nothing.

The request's TTL only asks for a lifetime. When the server reports what it
wrote (`usage.cache_write_1h`), the last request that wrote decides: if most of
it went to the 5-minute cache, there is no 1-hour entry to keep, and nothing is
done. A read reports no lifetime, and the entry keeps the one it was written
with.

It also needs a process that stays up while the session is idle. The TUI,
`--mode rpc` and `serve` do. A print run exits when its run ends, so the flags
are refused with `-p`.

Other providers record no cache lifetime, so nothing happens for them.

## Timing

The session times everything from the last request that touched the cache: the
start of the last response (its timestamp less its duration), or the last
keepalive. Each action is due `IDLE_CACHE_LEAD` (5 minutes) before that
request's entry expires. The lead covers the estimate of the start time and the
request's own latency.

The timer sleeps in short steps against the wall clock, not the monotonic one,
so a laptop that slept through the expiry wakes to find it passed. An action
whose expiry has already passed does nothing: the cache is gone, and a keepalive
or compaction would then cost a full write.

## What a keepalive sends

The request the agent loop last sent, byte for byte: the same system prompt,
tools, thinking settings and cache markers, and the history up to the last
reply, as `provider_context` gives it. Only then does the prefix match and the
request read the cache instead of writing it.

The provider builds that payload as `stream_response` would, reads the stream up
to `message_start`, which carries the usage (`cache_read`, and any `cache_write`
when the prefix did not match), and closes the connection. A keepalive is not
retried; one that fails lets the cache lapse, as if keepalive were off. One that
writes anything (`cache_write > 0`) stops the keepalives too: a setting changed
since the last request, so the cache no longer holds what the next one sends,
and more keepalives would only pay for it again.

That is an optional provider capability in `tau_ai`, beside
`ModelLimitsProvider`. The session looks the method up as an attribute, since
its provider wrappers forward attributes and a protocol check does not see
through them:

    @runtime_checkable
    class PromptCacheRefresher(Protocol):
        async def refresh_prompt_cache(
            self, *, model, system, messages, tools, cache_ttl
        ) -> Usage | None: ...

`tau_agent` does not change: the session already rebuilds the loop's request for
continuation compaction.

The usage is recorded as a `CustomEntry` in the `tau.cache_keepalive` namespace,
which the session statistics count, so the cost of keepalives shows up in
`/session` and in the cost totals.

## Never in the way

- The timer starts when a run settles. It is cancelled when a run starts, on a
  compaction, a reload, a session switch or a move in the tree, when the
  thinking level or the provider changes, and for good when the session closes.
  A run that starts while a keepalive or timed compaction is in flight cancels
  it and waits for it to stop. A cancelled compaction leaves the session as it
  was; one already writing its summary is waited for instead, by every caller.
  Writes that leave the timer running (a label, an extension's custom entry, a
  `!command` added to the context) wait for such a commit too, so they never
  share its parent entry. A prompt an input hook handles is not a run, so it
  leaves the timer alone.
- A timed compaction happens outside any run, so no run's events carry it.
  Extensions get the usual compaction start and end events; a host hears of it
  through `add_idle_compaction_listener`, and a local client sends the new
  transcript, as after any compaction.
- Before acting, the timer checks that nothing has run since it was set: no run,
  compaction or new message.
- Timed compaction is the one exception to "a session never compacts after a run
  ends" (`_maybe_auto_compact`). That rule protects single-slot local servers,
  which never reach this code, since they record no cache lifetime.

## Settings

Per model, in the catalog or a provider's `model_metadata`, as one `idle_cache`
table:

```toml
[providers.model_metadata.claude-opus-4-7]
idle_cache = { keepalive = true, timed_compact = true }
# keepalive_count defaults to floor(cacheWrite1h / cacheRead), 20 here;
# timed_compact_fraction defaults to 0.6.
```

Overrides, most specific first:

1. The session's own setting: `/keepalive on|off` and
   `/autocompact timed on|off` in the TUI, RPC's `set_cache_keepalive` and
   `set_timed_compaction`.
2. The command line: `--cache-keepalive/--no-cache-keepalive` and
   `--timed-compact/--no-timed-compact`, which set `TAU_CACHE_KEEPALIVE` and
   `TAU_TIMED_COMPACT` for the sessions the process builds.
3. The model catalog.
4. Built in: off.

The variables are inherited, like `TAU_REASONING_GUARD`: a `fram` started from a
shell inside a `--cache-keepalive` session has keepalive on wherever its own
settings say nothing.

A child session is always off: it waits on its parent, which may never come back
to it.

A setting changed while the session waits takes effect at once: a waiting timer
reads the settings when its next action is due, and a switch turned on where no
timer runs starts one. A timer stopped on purpose since the last run settled (by
a thinking-level or model change, a compaction or a move in the tree) stays
stopped until the next run settles.

The switches are the only overrides outside the catalog; the count and fraction
are set per model.

`/session` and `/keepalive` state what will happen, for example: *Prompt cache:
warm until 14:05 (8 of 20 keepalives left); compacts at 14:00.* Where nothing
can happen they say why: no 1-hour cache entry, or no keepalive count for the
model.

## Phases

1. Settings: catalog fields, session resolution, the statement in `/session`.
2. Keepalive: the provider capability and the session timer.
3. Timed compaction.
4. Controls (CLI, TUI, RPC) and the website docs.

## How it maps to Pi

Pi has neither. It is a cost feature on top of the harness: the reusable agent
brain is unchanged, the request goes through a provider capability, and the
policy lives in the coding session, like auto-compaction.
