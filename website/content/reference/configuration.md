---
title: Configuration & files
description: Where Tau stores state, and the shape of its config files.
---

Tau keeps durable state in your home directory (`~/.tau/`) and reads
project-local resources from your working directory. This page is a reference for
those locations and file formats.

## Tau home

Tau stores user-level configuration and state in `~/.tau/` by default. Set
`TAU_HOME` to select a different home for one invocation or shell profile:

```bash
TAU_HOME="$HOME/.tau-personal" tau
```

A non-empty override must be an absolute path after optional `~` expansion. An
unset or empty value keeps the `~/.tau` default. Tau does not interpolate
variables inside the value, so let your shell expand `$HOME` as in the example.
Symlink paths are preserved rather than resolved.

Every Tau-owned user path shown as `~/.tau/...` in this documentation follows
`TAU_HOME`, including credentials, sessions, provider preferences, settings,
trust decisions, extensions, logs, local-backend state, and model/update caches.
The override does not relocate `~/.agents`, project-level `.tau`/`.agents`
resources, explicit extension paths, or credentials supplied through environment
variables. It is an application-profile boundary, not a security sandbox.
Embedding applications that supply an explicit `TauPaths` keep using those
paths regardless of the environment.

To rename the project-level `.tau` folder, set `TAU_PROJECT_DIRNAME` to a single
folder name, such as `.fram`. Tau then reads project skills, prompts, themes,
system prompts, `AGENTS.md` and extensions from that folder instead, and asks
for project trust about it; a `.tau` folder beside it is ignored. `.agents`
folders are unaffected. Fram sets it to `.fram`.

For profiles containing OAuth credentials, create the directories with private
permissions before signing in:

```bash
# POSIX shells
install -d -m 700 "$HOME/.tau-personal" "$HOME/.tau-work"
```

On Windows, create the directories first and use the platform's access-control
tools if other local users can read your profile. PowerShell can select a home
for the current process with `$env:TAU_HOME = "$HOME\.tau-personal"` before
launching `tau`.

```text
<tau-home>/              # ~/.tau unless TAU_HOME is set
├── catalog.toml        # optional provider/model catalog overlay
├── providers.json      # provider/model preferences
├── models-store.json   # refreshed models.dev catalog cache
├── codex-models-store.json # account-scoped Codex model snapshot
├── credentials.json    # saved API keys / OAuth tokens (0600, atomic writes)
├── credentials.json.lock # serializes OAuth refreshes across Tau processes
├── state/extensions/    # built-in integration state, including llama.cpp
├── settings.json       # general settings (trust default, shell prefix)
├── trust.json          # versioned project-input trust decisions
├── tui.json            # TUI theme, keybindings, and layout
├── sessions/           # saved sessions, per project
├── jobs/               # background jobs, per project (TAU_JOBS_DIR names another place)
├── subagent-schedules/ # scheduled sub-agents, one file per session
├── skills/             # user-level skills
├── prompts/            # user-level prompt templates
├── themes/             # user-level TUI themes
├── SYSTEM.md           # optional replacement system-prompt base
├── APPEND_SYSTEM.md    # optional appended system-prompt instructions
├── AGENTS.md           # global project instructions
└── logs/               # diagnostics
```

Tau also reads user-level `.agents` resources: `~/.agents/skills/`,
`~/.agents/prompts/`, `~/.agents/AGENTS.md`.

`settings.json` may contain `"defaultProjectTrust": "ask" | "always" | "never"`.
It is user-global only; a project cannot choose its own trust policy. The
default is `ask`. Interactive `ask` opens the trust modal; headless `ask` safely
declines. `trust.json` is managed atomically by Tau; do not add relative paths
or unknown fields. See [Project trust](/guides/project-trust/).

`settings.json` may also set `"toolResultInlineTokens"`, a positive token count:
tool results larger than it are saved to a file and only a window of them stays
in context. `TAU_TOOL_RESULT_INLINE_TOKENS` overrides it for one run. See [Large
tool results](/guides/context/#large-tool-results).

Startup update checks cache their latest PyPI result in
`~/.tau/cache/update-check.json` and refresh at most once per day. A failed
check (for example while offline) is retried after an hour. Set
`TAU_NO_UPDATE_CHECK=1` to disable the check; Tau also skips it when `CI` is set.

`models-store.json` caches an ETag-revalidated models.dev catalog newer than the
bundled snapshot. `/model` refreshes it in the background at most every four
hours; `tau update --models` forces revalidation. Set `TAU_OFFLINE=1` to disable
catalog network access. User `catalog.toml` overrides still apply after the cache.

`codex-models-store.json` contains only parsed model metadata and the active
Codex account ID. Tau loads it at startup, then refreshes it when `/model`
opens; a snapshot from a different account is ignored. It never contains OAuth
tokens.

## System prompt files

Tau can replace or extend its generated system prompt with Tau-native Markdown
files:

```text
~/.tau/SYSTEM.md                 # user replacement
~/.tau/APPEND_SYSTEM.md          # user append
<project>/.tau/SYSTEM.md         # project replacement
<project>/.tau/APPEND_SYSTEM.md  # project append
```

Replacement inputs use precedence: explicit CLI input, then the project
`SYSTEM.md`, then the user `SYSTEM.md`. Append inputs compose instead of
shadowing one another: Tau adds the user `APPEND_SYSTEM.md`, then the project
`APPEND_SYSTEM.md`, then every explicit `--append-system-prompt` value in CLI
order. Replacement content still receives all append text, project instructions,
eligible skills, the current date, and the working directory. Empty files are
valid contributions.

Run `/reload` after adding, changing, or removing a file. Tau rebuilds the prompt
for the next model request without adding it to session history. `/session`
resource diagnostics identify selected append files and selected, shadowed, or
CLI-overridden replacement files. A selected file that cannot be inspected or
decoded as UTF-8 stops startup or reload rather than silently falling back.

System prompt files are Tau-specific and are not discovered from `.agents`.
Project files load only after the destination cwd is trusted. User files and
explicit CLI values remain available when project inputs are declined. Trust is
an input-loading guard, not a sandbox; inspect trusted prompt files because they
can replace or extend the model's highest-priority instructions.

## Network proxies

Tau uses `httpx2` for provider requests, OAuth token refreshes, and startup
update checks, so it honors standard proxy environment variables such as
`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, and `NO_PROXY`. It checks servers'
certificates against the system's own: the trust store on macOS and Windows, and
on Linux the CA bundle the system installs (`ca-certificates` or its
equivalent). A root installed system-wide, such as a corporate proxy's, is
trusted. `SSL_CERT_FILE` and `SSL_CERT_DIR` name other certificates instead.

SOCKS proxies are supported by the base installation. Use explicit schemes when
you can:

```bash
export ALL_PROXY=socks5://127.0.0.1:1080
# or, when proxy-side DNS resolution is required:
export ALL_PROXY=socks5h://127.0.0.1:1080
```

Tau also accepts the generic `socks://` form that some systems and tools set in
the environment. Before creating its own HTTP clients, Tau normalizes
`socks://...` to `socks5://...` because `httpx2` does not recognize the generic
scheme directly.

This matters for users behind corporate proxies, VPNs, local tunnels, or
privacy/network-routing setups: without SOCKS support and normalization, Tau can
fail before making a model API request with an error like
`Unknown scheme for proxy URL URL('socks://...')`.

## Providers

Tau separates provider metadata from runtime preferences:

- `src/tau_coding/data/catalog.toml` ships the built-in provider/model catalog.
- `~/.tau/catalog.toml` optionally adds personal providers or overlays built-ins.
- `~/.tau/providers.json` stores runtime preferences such as the default provider,
  default model, starred models, headers, and timeout/retry settings. Tau updates
  the default model automatically when a committed interactive `/model` selection
  finishes its preview at the next message.

The built-in llama.cpp backend stores only its normalized endpoint and safe
server-reported model snapshot at `~/.tau/state/extensions/llama.cpp.json`, and
those of each named server at `~/.tau/state/extensions/llama.cpp.d/<name>.json`.
Optional credentials remain in `credentials.json` or `LLAMA_API_KEY`; dynamic
llama.cpp provider definitions are not written to `catalog.toml` or
`providers.json`. Starred llama.cpp entries in `providers.json` contain only the
stable `llama.cpp` provider ID and exact model ID; stale entries do not create
availability or router work. For Hugging Face GGUF search, Tau reads `HF_TOKEN`
or standard Hugging Face token files but never stores or forwards that token to
the llama.cpp server. The independent server needs its own `HF_TOKEN` for gated
downloads. See the [local inference guide](/guides/local-inference/).

Tau intentionally reads catalog overlays only from the user-level
`~/.tau/catalog.toml`. There is no project-level `.tau/catalog.toml`, so cloning a
repository cannot silently redirect a provider's `base_url` or credentials to an
unexpected service.

### Provider catalog overlays

Add reusable custom provider definitions to `~/.tau/catalog.toml`:

```toml
schema_version = 1

[[providers]]
name = "local-gateway"
display_name = "Local Gateway"
kind = "openai-compatible"
base_url = "http://localhost:11434/v1"
api_key_env = "LOCAL_GATEWAY_API_KEY"
credential_name = "local-gateway"
models = ["qwen-coder"]
default_model = "qwen-coder"
docs_url = "https://example.test/local-gateway"

[providers.context_windows]
qwen-coder = 64000
```

Catalog entries support `kind` values of `openai-compatible`, `anthropic`, and
`openai-codex`. For most custom services, start with `openai-compatible`.

User catalog overlays can be partial when they use the same `name` as a built-in
provider. Scalar fields replace built-in values, `models` are merged with user
models first, and `context_windows` are merged. Provider-level `compat` is merged
key by key. Model metadata is merged by model;
its `headers`, `compat`, and `thinking_level_map` mappings are merged, while other
metadata fields—including the complete `cost_tiers` array—replace the built-in
value. A model's `compat` wins over the provider's, so a built-in per-model value
overrides a provider-level overlay — override at the model level to change it.

`removed_models` is an additive provider-scoped tombstone list. Tau applies it
last and removes matching model-list, metadata, context-window, thinking, and
default references after merging. Bundled tombstones therefore prevent stale
user overlays from restoring models that Tau previously advertised for the wrong
provider. They do not affect the same model ID on another provider.

### OpenAI prompt-cache compat keys

Tau enables OpenAI cache affinity automatically only for `api.openai.com` and the
dedicated Codex OAuth provider. OpenAI-compatible gateways can opt in per provider
or model:

| Key | Effect |
| --- | --- |
| `supportsPromptCacheKey` | Sends the stable session-derived `prompt_cache_key` body field |
| `sendSessionAffinityHeaders` | Sends headers using `sessionAffinityFormat` |
| `sessionAffinityFormat` | `openai` sends `session_id`; `openrouter` sends `x-session-id` |

Unknown gateways retain their existing request shape by default. Enable only fields
documented by the target service. Codex uses its dedicated `session-id` header
mapping and does not read these OpenAI-compatible settings.

### Assistant prefill

`supportsAssistantPrefill` (default `false`) says that the server continues a
chat-completions request's final assistant message as the start of its reply.
llama.cpp's `llama-server` does; most hosted APIs do not. When it is set, and
the reasoning guard is on, a follow-up after a turn cut at its thinking budget
is sent with its reply begun past the thinking, so the reply starts after a
closed thinking block instead of thinking again. Leaving thinking on for that
request keeps the prompt prefix the server has cached. Requests sent to
`/v1/responses` never get the prefill. Set it per model on a provider you
declare in configuration, for a llama.cpp route whose chat template renders an
empty thinking block for such a turn:

```toml
[providers.model_metadata."qwen3-30b-a3b"]
compat = { thinkingFormat = "qwen-chat-template", supportsAssistantPrefill = true }
```

The Qwen and Gemma 4 templates render such a turn that way. For another
template, check before turning it on: if the template leaves the thinking block
open, the model thinks after the newline as before. If the server answers the
follow-up with an error, for example because its build refuses a final assistant
message while thinking is on, turn the value off. Models that the built-in
llama.cpp extension adds take no compat values, so the prefill is not available
for them.

### System notes

`supportsSystemNotes` (default `false`) says that the server takes a system
message after the first one in a chat-completions request. When it is set, the
request to act after a turn cut at its thinking budget is sent in the system
role where it falls, which shortens the next reply's reasoning more than the
same words as user text. Without it, the request goes as user text. Requests
sent to `/v1/responses` always send it as user text. Set it per model on a
provider you declare in configuration, together with the prefill above:

```toml
[providers.model_metadata."qwen3-30b-a3b"]
compat = { thinkingFormat = "qwen-chat-template", supportsAssistantPrefill = true, supportsSystemNotes = true }
```

Some chat templates and gateways refuse a system message that is not first, or
move it to the top of the prompt. If the server answers that follow-up with an
error, turn the value off. As with the prefill, models that the built-in
llama.cpp extension adds take no compat values.

### Prompt progress

`supportsPromptProgress` (default `false`) asks llama.cpp's `llama-server` to
stream its progress while it reads the prompt (`return_progress`). A server
sends nothing until its first token, and reading a long prompt it has not cached
can take longer than the stall timer's first wait (60 s), so the request is
taken for stalled and sent again, to be read again from the start. With the
value set, each batch read is a chunk, and only a server that really stops is
called stalled. Set it per model, for a llama.cpp route:

```toml
[providers.model_metadata."gemma4-12b-q4"]
compat = { supportsPromptProgress = true }
```

### Anthropic prompt-cache compat keys

Providers using the `anthropic-messages` API accept three `compat` booleans
controlling prompt caching. All default to enabled, except that `cache_control` is
detected as unsupported for any base URL that is not `api.anthropic.com`, since
several providers speak the Anthropic protocol through a gateway.

| Key | Effect when `false` |
| --- | --- |
| `supportsCacheControl` | No cache breakpoints at all; the request is byte-identical to an uncached one |
| `supportsLongCacheRetention` | Holds every request at the 5 minute TTL, including interactive sessions |
| `supportsCacheControlOnTools` | Drops only the tool-schema breakpoint |

Set them per provider or per model. For example, to stop requesting the one-hour
cache on a Claude subscription:

```toml
schema_version = 1
[[providers]]
name = "anthropic"
compat = { supportsLongCacheRetention = false }
```

The thinking fields (`thinking_levels`, `thinking_models`,
`thinking_default`, `thinking_parameter`) replace as a group when
`thinking_levels` is present.

`catalog.toml` does not store runtime request options such as custom HTTP
headers, timeouts, or retry settings. Put those in `~/.tau/providers.json` on the
matching provider entry.

Invalid catalog files fail loudly. Tau rejects unknown keys, empty required
strings, empty model names, unsupported provider kinds, default models that are
not listed in `models`, `thinking_models` or `context_windows` entries for
unknown models, and non-positive or non-integer context-window values.

Model metadata can retain a backward-compatible flat `cost` and optionally
provide ordered `cost_tiers` for rates that depend on input size:

```toml
[providers.model_metadata."long-context-model"]
cost = { input = 0.3, output = 1.2, cacheRead = 0.06, cacheWrite = 0 }
cost_tiers = [
  { max_input_tokens = 512000, input = 0.3, output = 1.2, cacheRead = 0.06, cacheWrite = 0 },
  { input = 0.6, output = 2.4, cacheRead = 0.12, cacheWrite = 0 },
]
```

Limits are inclusive, must increase strictly, and the final tier must omit
`max_input_tokens` so every valid input size has a rate. Callers that understand
tiers should select the first tier whose limit includes the input-token count;
older callers continue to see `cost` as the base rate.

All rates are per million tokens. `cacheWrite` is the 5-minute cache-write
rate; entries may add an optional `cacheWrite1h` rate for Anthropic's 1-hour
TTL cache writes, which Anthropic bills higher. When `cacheWrite1h` is absent,
1-hour writes fall back to the `cacheWrite` rate.

### Idle prompt cache

A model's `idle_cache` table turns on, for that model, the features that act
before an idle session's 1-hour prompt cache expires (see [Managing
context](/guides/context/#keeping-the-prompt-cache-over-an-idle)):

```toml
[providers.model_metadata."claude-opus-4-7"]
idle_cache = { keepalive = true, timed_compact = true }
```

| Key | Default | Meaning |
| --- | --- | --- |
| `keepalive` | `false` | Resend the last request before the cache expires |
| `keepalive_count` | `floor(cacheWrite1h / cacheRead)` | Keepalives at most, in a row |
| `timed_compact` | `false` | Compact before the cache lapses, if the context is big enough |
| `timed_compact_fraction` | `0.6` | The share of the auto-compact threshold that is big enough |

The count's default comes from the cost tier that fits the last request. With no
count and no `cacheWrite1h` price, keepalive does nothing, and `/session` says
so. `--cache-keepalive`, `--timed-compact` and the session's own `/keepalive`
and `/autocompact timed` override the two switches; the count and fraction are
set here only.

### Provider preferences

Provider preferences live in `~/.tau/providers.json`:

```json
{
  "schema_version": 2,
  "default_provider": "local-gateway",
  "provider_preferences": {
    "local-gateway": {
      "default_model": "qwen-coder",
      "headers": { "X-Provider-Header": "value" },
      "thinking_defaults": { "qwen-coder": "low" },
      "timeout_seconds": 120,
      "max_retries": 2,
      "max_retry_delay_seconds": 0.5
    }
  },
  "scoped_models": [
    { "provider": "local-gateway", "model": "qwen-coder" }
  ]
}
```

- `provider_preferences` keys must refer to providers from the effective catalog
  (`src/tau_coding/data/catalog.toml` plus `~/.tau/catalog.toml`).
- `headers` is optional (string→string). For example, Hugging Face organization
  billing can be configured with `"headers": { "X-HF-Bill-To": "my-org" }` on
  the `huggingface` provider preference. `thinking_defaults` remembers the
  preferred thinking level per model for new sessions and for a switch to that
  model. Tau updates it when an explicitly previewed thinking choice is
  committed by sending a message, and you can set or clear it in the Models
  dialog (`/model`). Unsent choices, model-driven compatibility coercions, and
  `--thinking` overrides do not update it. Resumed sessions still use their
  session history. The built-in `huggingface` preference also accepts
  `"inference_providers": { "zai-org/GLM-5.2": "deepinfra" }`. Each key must be
  a configured model and each value an explicit provider suffix advertised by
  Hugging Face—not the `fastest`, `cheapest`, or `preferred` routing policies.
  Tau snapshots the selected suffix into new session metadata as a fixed route,
  retains it on resume, and sends only the suffixed wire model; ordinary model
  identity and catalog metadata remain unsuffixed. Without a preference, Tau
  starts in automatic mode and sends the bare model ID on every request. It
  records each response's `x-inference-provider` for diagnostics, and `/session`
  labels the latest value as the last observed provider rather than a route.
  Resuming an automatic session ignores routes saved by older sticky-routing
  versions. Explicitly configured routes remain fixed. Changing the active
  session route is available through the external
  [`tau-huggingface`](https://github.com/alejandro-ao/tau-huggingface) extension;
  clone it and launch Tau with `tau -e ./tau-huggingface`, then use `/hf route`.
  `timeout_seconds` defaults to `60` (> 0); `max_retries`
  defaults to `2`; `max_retry_delay_seconds` defaults to `1` (both ≥ 0).
  Retries cover transient HTTP statuses (`408`, `409`, `425`, `429`, `5xx`),
  transport errors, and transient in-stream SSE errors that arrive on an
  otherwise successful HTTP 200 response. Anthropic retries `api_error`,
  `overloaded_error`, and `rate_limit_error`; OpenAI Codex retries transient
  events such as `server_is_overloaded`. In-stream errors remain terminal after
  partial content to prevent duplicate output or tool calls. When the retries
  run out, the final error names what the last attempt saw: the exception type
  and text (for example `ReadTimeout`), the HTTP status and provider message, or
  the stream error code and message, plus the attempt count. The same text
  appears in the TUI, RPC events, the session file, and
  `~/.tau/logs/agent-calls.jsonl`. Existing session
  records that contain a Hugging Face route but predate route-mode metadata are
  treated as fixed, preventing an upgrade from overriding a potentially explicit
  user selection.
- OpenAI-compatible providers accept opt-in options for llama.cpp servers, both
  off by default: `cache_prompt` (boolean) sends `cache_prompt: true`, and
  `id_slot_count` (integer ≥ 1) sends a per-session `id_slot` below that count.
  A third, `max_concurrent_requests` (integer ≥ 1), queues this process's
  requests to the provider beyond that many in flight and tells the waiting
  session. Tau writes these back only when set. See [Single-slot local
  servers](../guides/providers-and-models.md#single-slot-local-servers).
- API keys and OAuth credentials are **not** stored here — they live in
  `~/.tau/credentials.json` (private but not encrypted). OAuth objects may contain
  provider metadata such as a GitHub Enterprise domain and are refreshed
  automatically. Resolution order: stored credential, then the env
  var named by `api_key_env`.
- The selected model must be present in that provider's `models` list. Add
  custom or local model names to `models` before using them as defaults,
  CLI/TUI selections, or starred models.
- `scoped_models` are the starred models, which **Ctrl+P** / **Shift+Ctrl+P**
  cycle forward / backward. Star them in the Models dialog (`/model`). The key
  keeps Pi's word, scoped, but it is Tau's own: Pi stores its list as
  `enabledModels` in its `settings.json`, so nothing is shared.
- `default_dynamic_model` (`{ "provider": "llama.cpp-gpu", "model": "qwen" }`)
  is the default for new sessions when it is a model of a llama.cpp server, and
  wins over `default_provider`. `dynamic_thinking_defaults` maps such a
  provider's ID to the thinking level chosen for each of its models. Tau writes
  both, and drops them when the server is removed.
- `providers.json` uses `schema_version: 2` and stores preferences only. Provider
  capabilities—model lists, context windows, transports, metadata, and thinking
  support—always come from the current effective catalog.
- Older `providers.json` files that contain full `providers` entries are migrated
  automatically on first load. Tau keeps the original as `providers.json.bak`,
  moves custom provider definitions to `~/.tau/catalog.toml`, and rewrites
  built-in providers from the current catalog while preserving safe preferences.
  This prevents old model or thinking metadata from hiding capabilities added by
  a Tau upgrade.
- Tau ignores unrecognized preference fields for cross-version compatibility,
  but rejects an unsupported `schema_version` rather than risking a destructive
  rewrite with the wrong format.
- Custom models declare thinking support in `catalog.toml` with
  `thinking_levels`, `thinking_default`, `thinking_models`, and
  `thinking_parameter` (`"reasoning_effort"`, `"reasoning.effort"`, or
  `"anthropic.thinking"`). A model's `model_metadata` (`reasoning = true`, a
  `thinking_level_map`) is enough to offer thinking levels, but an
  OpenAI-compatible provider only sends the selected level when it also sets
  `thinking_parameter` (which needs `thinking_levels`). Without it Tau warns at
  startup and in `/session`: no level reaches the request, and a model using
  `thinkingFormat = "qwen-chat-template"` gets `enable_thinking: false` on every
  request.

Writes after `/login`, `/model`, or starring changes reload the file first,
apply only the requested change, write atomically, and keep a `.bak` backup.

See the [Providers & models guide](/guides/providers-and-models/) for usage.

## Shell settings

Tau runs shell commands in a **non-interactive** shell — both terminal-input
commands (`! gst`, `!! ll`) and the agent's `bash` tool. On macOS and Linux that
shell is `bash` from your `PATH`. Only when bash is not installed does Tau fall
back to `/bin/sh`, and the tool's description then tells the model to avoid
bash-only syntax. Non-interactive shells don't load your aliases from `~/.zshrc`
or `~/.bashrc`, and Tau deliberately never reads those files (they can hold
tokens and side effects).

To make your own aliases available, opt in with a `shellCommandPrefix` in
`~/.tau/settings.json` that loads a small Tau-specific alias file:

```bash
# ~/.tau/shell-aliases.bash
alias gst='git status'
alias ga='git add'
alias gc='git commit'
```

```json
{
  "shellCommandPrefix": "shopt -s expand_aliases\nsource ~/.tau/shell-aliases.bash"
}
```

Then start a new session and try `! gst`. Notes:

- Commands run through bash-style non-interactive execution, so keep aliases
  POSIX/bash-compatible (zsh-only syntax, functions, or interactive startup
  logic may not work). Without bash, the fallback shell has no `shopt`, so the
  prefix above prints an error and the aliases are not defined.
- Changing `settings.json` affects **new** sessions; an already-running session
  keeps the prefix it started with.
- The snake_case key `shell_command_prefix` is also accepted.
- Unrecognized fields are ignored for compatibility with newer Tau versions;
  recognized fields remain strictly validated.

## Workspace placement

The built-in tools (`read`, `write`, `edit`, `bash`) and the tools extensions
publish with `setup_executor` act on the session's workspace. By default the
workspace runs in a `tau-exec` process of its own, started for the session and
ended with it. With `--workspace in-process`, or this setting in
`~/.tau/settings.json`, it runs in Tau's own process instead:

```json
{
  "workspacePlacement": "in-process"
}
```

The tools do the same in either placement, on the same files. What changes:

- Reading, editing and diffing a large file no longer holds up the TUI: the work
  happens in the other process.
- A project's extensions (`--project-extensions`) are found and imported only in
  that process, and only their `setup_executor` runs there. A `setup_loop` or
  `setup_frontend` they define is not called, as in-process.
- Extensions loaded there import from Tau's own environment. An extension whose
  imports are missing says so when it loads.
- If that process cannot start, the session runs the workspace in Tau's process
  and shows a warning. If it dies during a session, for example killed for
  running out of memory, the tool call it was running fails with an error naming
  how it ended, and the next call starts a new one. Extension tools are loaded
  again in it. Tau shows a warning when it starts one, naming any extension that
  did not load again, and extensions get a `workspace_restarted` event. A
  process that dies more than three times in ten minutes is not started again,
  and every tool call after that says so.
- Its log is `~/.tau/logs/tau-exec.log`. Jobs a session keeps running in the
  background are reclaimed across Tau runs with a key kept in
  `~/.tau/tau-exec.key`, readable only by you. If that file is a symbolic link,
  others can read it, or it is damaged, it is not used, and the session shows a
  warning that says why; such a run's jobs are not reclaimed by the next.

The default is `local-process`. The session list records which placement each
session was started with; resuming a session uses the current setting.

### The sandbox

With `"workspacePlacement": "sandbox"`, or `--workspace sandbox`, the workspace
runs in a rootless Podman container under gVisor, with no network and only the
project directory writable. The [sandbox guide](/guides/sandbox/) says how to
set a machine up for it, and what it protects and what it does not. If the
sandbox cannot be used, the session does not start; the workspace never runs
outside it in its place.

An optional `"sandbox"` object sets the container's image and limits:

```json
{
  "sandbox": {
    "image": "localhost/fram-workload:3.13",
    "memoryMb": 2048,
    "cpus": 2,
    "pids": 512,
    "tmpMb": 1024,
    "hostTools": false
  }
}
```

| Key        | Default                                    | What it sets                                       |
| ---------- | ------------------------------------------ | -------------------------------------------------- |
| `image`    | `localhost/fram-workload:<Tau's Python>`   | The image, from your local image store; never pulled |
| `memoryMb` | `2048`                                     | Memory, in MiB; the container has no swap          |
| `cpus`     | `2`                                        | CPUs                                               |
| `pids`     | `512`                                      | Processes and threads                              |
| `tmpMb`    | `1024`                                     | Size of `/tmp`, in MiB                             |
| `hostTools` | `false`                                   | Whether to offer extension tools that run outside the sandbox |

Each limit must be a positive number: a limit cannot be turned off. The runtime
is not a setting: it is always `/usr/local/libexec/fram/runsc-fram`, which root
installs.

`hostTools` is about the tools an extension registers in `setup_loop`, which run
in Tau's own process, with your machine's files and network. A sandboxed session
leaves them out, and warns which, unless it is `true`. Tools published from
`setup_executor` run in the sandbox, and are always offered.

`workspacePlacement: "sandbox"` also applies to a session a program builds
without naming a placement. A session that ran in the sandbox is resumed only in
one.

#### Egress

`sandbox.egress` lets the sandbox's programs reach HTTPS hosts through a proxy;
the [sandbox guide](/guides/sandbox/#installing-packages-egress) says what it
does and does not protect. It is read only from `~/.tau/settings.json`. It is
off by default.

```json
{
  "sandbox": {
    "egress": {
      "mode": "exit",
      "allow": ["registries"],
      "exit": "203.0.113.7:4443",
      "pin": "sha256:...",
      "untrusted": true
    }
  }
}
```

| Key              | Default | What it sets                                                     |
| ---------------- | ------- | ---------------------------------------------------------------- |
| `mode`           | `off`   | `off`, `local` (connect from this machine) or `exit` (through an exit) |
| `allow`          | none    | Names allowed: `"registries"`, a name, `"*.name"`, or `"*"`; required unless `off` |
| `deny`           | none    | Addresses and CIDRs refused besides this machine's own networks, such as the router's public address |
| `exit`           | none    | With `exit`: the exit's IP address and port, `ip:port` or `[ip]:port` |
| `pin`            | none    | With `exit`: the exit certificate's `sha256:` fingerprint, from `tau-egress init-exit` |
| `certHours`      | `12`    | How long each sandbox's certificate lasts, from 0.25 to 168      |
| `untrusted`      | `false` | `true` refuses `local` mode and `sandbox.hostTools: true`        |
| `idleSeconds`    | `300`   | A connection idle this long is closed                            |
| `maxMb`          | `4096`  | MiB a sandbox may move in each window; then new connections get `429` |
| `windowMinutes`  | `60`    | The byte window's length                                         |
| `maxConnections` | `32`    | Connections open at once; more wait                              |

`exit` mode needs the authority `tau-egress init-ca ~/.tau/sandbox/egress`
makes, and the `openssl` command; without them the sandbox does not start.

## TUI settings

The built-in frontend reads optional settings from `~/.tau/tui.json`:

```json
{
  "theme": "high-contrast",
  "sidebar_position": "right",
  "sidebar_visible": false,
  "turn_notification": "desktop",
  "keybindings": {
    "cancel": "escape",
    "command_palette": "ctrl+k",
    "session_picker": "ctrl+r",
    "insert_newline": "ctrl+j",
    "accept_completion": "tab",
    "completion_next": "down",
    "completion_previous": "up",
    "thinking_cycle": "shift+tab",
    "model_cycle": "ctrl+p",
    "model_cycle_reverse": "ctrl+shift+p",
    "toggle_thinking": "ctrl+t",
    "toggle_tool_results": "ctrl+o",
    "toggle_sidebar": "ctrl+b",
    "suspend": "ctrl+z",
    "undo": "ctrl+underscore,ctrl+slash",
    "copy_message": "ctrl+c",
    "quit": "ctrl+d"
  }
}
```

Built-in themes: `tau-dark` (default), `tau-light`, `high-contrast`. Custom
themes are JSON files in `~/.tau/themes/` or a project's `.tau/themes/` — see
[Themes](/guides/themes/). Set one with `/theme`.
Textual's native theme picker is mapped to the same Tau themes and persists
the same `theme` setting. A configured theme that cannot be found falls back
to `tau-dark` with a startup notice, without overwriting the setting. Keys use
Textual syntax; omitted keys keep their defaults. Tau ignores unrecognized
settings and keybinding names so a `tui.json` written by a newer Tau version does
not prevent an older version from starting. Recognized settings remain strict:
Tau rejects invalid values, empty keys, and duplicate assignments.

- `sidebar_position`: `"right"` (default), `"left"`, or `"off"`. Controls
  placement of the session metadata sidebar. `"off"` hides the sidebar entirely;
  the compact session info row below the prompt still works. In a running TUI,
  `/sidebar` temporarily toggles visibility without writing this setting; a
  temporarily shown `"off"` sidebar uses the default right position and the
  saved setting is honored again after restart.
- `sidebar_visible`: `false` (default) or `true`. Whether the sidebar shows at
  startup. When `true`, it still hides on small terminals, and with
  `sidebar_position: "off"` it never shows. `/sidebar` toggles it for the
  session either way. A hidden sidebar still hosts extension sections; only
  `sidebar_position: "off"` turns those off.
- `turn_notification`: `"desktop"` (default), `"bell"`, or `"off"`. When Tau's
  terminal surface is unfocused and the agent becomes fully idle, `"desktop"`
  selects OSC 9 for Ghostty, iTerm2, and MinTTY, or Kitty's OSC 99 protocol for
  Kitty. Unknown terminals receive no sequence rather than an incompatible one.
  `"bell"` explicitly emits the standard terminal bell so the terminal can mark
  the tab or request attention instead; depending on terminal settings, BEL may
  play a sound. Desktop notifications can also use the operating system's
  configured notification sound. No notification is emitted while Tau has focus.

Full list in [Keyboard shortcuts](/reference/keybindings/).

## Sessions

```text
~/.tau/sessions/<cleaned-path>-<short-hash>/
```

Each working directory gets its own subdirectory; transcripts are append-only
JSONL preserving messages and state changes. The last non-legacy-leaf entry in
file order is the active session-tree tip; historical `leaf` records remain
readable but are ignored. Per-entry bookmarks are append-only `label` changes
with `target_id` and an optional `label`; the latest change per target wins and
`null`/empty clears it. Session display names remain `session_info.title`.
Metadata is indexed per project. See the
[Sessions guide](/guides/sessions/).

## Skills, prompts & project context

Resource discovery order (later overrides earlier) is documented in
[Skills & prompt templates](/guides/skills-and-prompts/) and
[Project instructions](/guides/project-instructions/). In short: user-level
`~/.tau` and `~/.agents`, then project-level `.tau` and `.agents`, with
`AGENTS.md` discovered from the project root down to your current directory.

## Context

`/session` reports a rough context estimate and breakdown. Auto-compaction
triggers near the model's context window minus a reserve; override per run with
`--auto-compact-threshold`. Details in [Managing context](/guides/context/).
Keepalive and timed compaction, which act over an idle, are off unless a model's
[`idle_cache`](#idle-prompt-cache) table or a flag turns them on.
