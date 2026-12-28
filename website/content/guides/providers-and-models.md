---
title: Providers & models
description: Connect OAuth subscriptions, API-key providers, or a local model — and switch models any time.
---

A **provider** is the service hosting AI models; a **model** is the specific one
you talk to. Tau ships with several built-in providers and lets you add your own
OpenAI-compatible endpoints (including local models).

## The fastest setup: `/login`

Start Tau and use `/login` to connect a provider. It opens one list, with a row
for each way into each provider (its API key, or signing in with your account)
and **Other (OpenAI-compatible)…** last. Type to search it:

```bash
tau
```

```text
/login              # choose from the provider list
/login openai       # save an OpenAI API key
/login openai-codex # authenticate a Codex/ChatGPT subscription via OAuth
/login anthropic-subscription # authenticate Claude Pro/Max via OAuth
/login anthropic-api # save an Anthropic API key
/login github-copilot # authenticate GitHub Copilot with a device code
/login opencode-go  # save an OpenCode Go API key
/login nvidia       # save an NVIDIA NIM API key
/login custom       # add an OpenAI-compatible custom provider
```

Built-in providers include **OpenAI**, **Anthropic**, **OpenAI Codex**
(subscription), **GitHub Copilot**, **OpenCode Go**, **OpenCode Zen**,
**Moonshot AI (Kimi)**, **Kimi Code** (subscription), **OpenRouter**, **Hugging Face**,
and **NVIDIA NIM**.

### OAuth subscriptions

Choose a provider's **sign in with your account** row in `/login` for:

| Tau provider | Login flow | Prerequisite |
| --- | --- | --- |
| `openai-codex` | Browser callback with pasted-code fallback | A supported ChatGPT/Codex subscription |
| `anthropic` | Browser callback with PKCE and pasted-code fallback | Claude Pro/Max with Anthropic extra usage available |
| `github-copilot` | GitHub device code | An active Copilot plan; organization policy must allow the selected model |

GitHub Copilot asks for a GitHub Enterprise Server URL/domain. Leave it blank
for `github.com`. Device login also works in SSH/headless sessions: open the
shown verification URL on any device and enter the displayed code.

Anthropic uses distinct direct-login aliases so the authentication method is
unambiguous: `/login anthropic-subscription` starts OAuth, while
`/login anthropic-api` saves an API key. The `/login` list has a row for each:
**Anthropic — API key** and **Anthropic — sign in with your account**. OAuth
subscription requests use Anthropic's required Claude Code identity and may be
billed as extra usage rather than consuming ordinary Claude plan limits. Check
Anthropic's current account terms before using it.

OAuth tokens refresh automatically before they expire. `openai-codex` also
refreshes when OpenAI rejects a token early with HTTP 401, then retries the
request once, so a ChatGPT session ended on OpenAI's side does not need a new
`/login`. If the refresh itself is rejected, the error tells you to run
`/login openai-codex`. Tau processes that share one Tau home take turns
refreshing (through `credentials.json.lock`), so they never spend the same
refresh token twice. `/logout` removes Tau's local credential, but does not
revoke the grant remotely; use the provider's account settings for remote
revocation.

#### OpenAI prompt caching

For direct OpenAI API and Codex OAuth sessions, Tau sends a stable session-derived
prompt-cache key with every model request, including continuations after tool
calls. OpenAI can use that key to keep successive append-only requests on the same
cache path, improving reuse of the system prompt, tool schemas, and conversation
prefix. Resuming a Tau session reuses its key; starting or branching a session
creates a new one.

Requests remain stateless: Tau keeps provider storage disabled and resends the
complete transcript. The key improves cache affinity but cannot preserve a hit if
the prefix changes or the provider cache expires. OpenAI-compatible gateways do
not receive these fields unless their catalog compatibility settings explicitly
opt in. The TUI sidebar's latest-request cache rate shows whether the most recent
request actually hit.

#### Anthropic prompt caching

Tau marks cache breakpoints on Anthropic requests so the system prompt, tool
schemas, and conversation history are reused between turns instead of being
reprocessed. Which retention Tau asks for depends on how you authenticated:

- **Claude Pro/Max via OAuth** requests the one-hour cache. Subscription auth is
  not billed per token, and the five-minute default is shorter than a build, a
  test run, or the time it takes to read a diff — any of which would otherwise
  expire the cache mid-session.
- **An Anthropic API key** uses the five-minute default for work that runs
  straight through, such as sub-agents and print mode, because one-hour cache
  writes cost more per token.

The interactive session asks for the one-hour cache on every request with either
kind of auth, because it spends most of its time waiting for you. Other
conversations move to it when a request comes more than five minutes after the
previous one, since the short cache has already expired by then, and keep it
from that point. A model marked `supportsLongCacheRetention = false` stays at
five minutes throughout.

Providers that speak the Anthropic protocol through a gateway rather than being
Anthropic itself — `minimax`, `minimax-cn`, `fireworks`, and `vercel-ai-gateway` —
send no cache breakpoints, since not every gateway accepts them. Watch the
sidebar's cache hit rate to see caching working; see
[The interactive session](/guides/tui/) for how to read it.

Anthropic reports `input_tokens` as the fresh, uncached portion after the last
cache breakpoint. Tau preserves that value as fresh input, retains the separate
cache-read and cache-write counters, and reports total input as their sum. This
keeps usage and cost displays aligned with Anthropic's response contract.

#### Codex subscription context limits

OpenAI's public API and the ChatGPT/Codex subscription are separate serving
surfaces. A model with the same ID can have a smaller, rollout-specific context
window through Codex OAuth than through an API key. For example, the public
GPT-5.6 Sol API advertises a 1.05M-token window, while Codex has advertised
substantially smaller limits through its authenticated model catalog.

Tau loads the last successful account-specific snapshot from
`~/.tau/codex-models-store.json` when a session starts, so models discovered in a
previous session are immediately available without opening a picker. It refreshes
the authenticated catalog in the background when `/model` opens. Since OpenAI
filters the response by official-client version, Tau resolves
the current stable `@openai/codex` release from the npm registry and caches that
safe, non-secret version for four hours at `~/.tau/codex-version-store.json`.
Failed lookups use the stale cached version or Tau's bundled fallback. A
successful refresh replaces the Models dialog's Codex list, so newly enabled
and newly client-gated models appear without a Tau release. Models unavailable to
the account are not copied from the separate public API catalog. Tau also uses
reported context windows, compaction thresholds, input modalities, and reasoning
efforts when present.

If discovery is unavailable or invalid, Tau retains the last account-matched
snapshot, or the checked-in Codex model list when no snapshot is available; it
does not reuse the public API inventory or limits. `/session` reports whether the
active context value came from the live provider catalog or Tau's configured
fallback. The model cache contains only parsed account/model metadata (no OAuth
tokens), is scoped to the saved Codex account ID, and is never written to
`catalog.toml`, `providers.json`, or the models.dev cache.

Selecting a live-only Codex model through `/model` or Ctrl+P/Shift+Ctrl+P and
sending a message saves its provider/model ID as the default in `providers.json`.
This saves only the preference, not the account-specific inventory or metadata.
Starting, resuming, or restoring that default validates it against an
account-matched cache or authenticated discovery. Offline startup works for
static models and live-only models in the matching account's cache. If the saved
model is unavailable, Tau reports an error rather than silently starting a
different model. If a later refresh omits the active
model, Tau preserves its runtime metadata without adding it back to the picker.
Resume restores the transcript's saved model selection. If an older session
restores a stale selection, resume it and explicitly choose the intended model
in `/model` once to record the correction.

Live limits can vary by account or rollout and may change independently of Tau.
A discovery failure is non-fatal: Tau reports it in `/session` and continues with
the fallback. Direct OpenAI API sessions retain the context limits documented on
the API model page. Vision-capable Codex models retain their image-input
metadata separately from these runtime context limits, allowing image files read
by Tau to reach the model. The `gpt-5.6` alias, which routes to GPT-5.6 Sol, is only
available through the direct OpenAI API; Codex subscription users should select
the explicit `gpt-5.6-sol` model instead. Tau tombstones the API-only alias for
the Codex provider, so older user catalog overlays and saved preferences cannot
restore it after an upgrade.

### OpenCode Go and Zen

OpenCode Go and OpenCode Zen are **API-key providers**, not OAuth providers.
Sign in at the OpenCode console, subscribe to Go or fund Zen, copy the API key,
and then run:

```text
/login opencode-go  # subscription limits; https://opencode.ai/zen/go/v1
/login opencode     # Zen pay-as-you-go; https://opencode.ai/zen/v1
```

Both can also read `OPENCODE_API_KEY`. Tau stores their saved credentials under
separate `opencode-go` and `opencode` names, allowing different keys when
needed. Available models and plan limits change over time; consult the
[OpenCode Go](https://opencode.ai/docs/go) and
[OpenCode Zen](https://opencode.ai/docs/zen) pages for the current list.

### Z.AI

Log in with `/login zai` or set `ZAI_API_KEY`. Tau sends Z.AI's provider-specific
thinking object rather than an OpenAI `reasoning_effort` field:
`{"thinking": {"type": "enabled"}}` for an enabled logical mode and
`{"thinking": {"type": "disabled"}}` for `off`. This keeps configured
thinking enabled for GLM models whose endpoint does not accept the raw effort
field.

Z.AI documents `reasoning_effort` only for GLM-5.2 and newer, with model-specific
values. Tau therefore emits that additional field only when the selected model's
compatibility metadata explicitly supports it; unsupported providers and models
continue to omit it. See the [Z.AI deep-thinking
reference](https://docs.z.ai/guides/capabilities/thinking) and [chat-completion
schema](https://docs.z.ai/api-reference/llm/chat-completion) for the authoritative
wire contract.

### DeepSeek

`/login deepseek` saves a key for DeepSeek's own API. The model's output limit
is sent as `max_tokens`, the name DeepSeek reads, so it replaces the lower limit
the server applies when none is given.

With thinking on, DeepSeek asks for the reasoning of every earlier reply to be
sent back when a request has tools. Tau does so, also in a session begun with
another provider, and sends an empty one for a reply that had none. This follows
DeepSeek's docs and has not been tried on its live API. If it refuses such a
session, turn it off in your `catalog.toml`:

```toml
schema_version = 1

[[providers]]
name = "deepseek"
compat = { reasoningContentOnEveryReply = false }
```

### Hugging Face Inference Providers

Log in with `/login huggingface` or set `HF_TOKEN`. Tau's Hugging Face model
list is generated at build time from [models.dev](https://models.dev) and routed
through `https://router.huggingface.co/v1`. It includes tool-capable models from
DeepSeek, Gemma, GLM, GPT OSS, Kimi, Llama, MiniMax, MiMo, Qwen, Step, and other
families. Use `/model` to search the generated list; availability and the backing
inference provider can vary over time and by account.

Like Pi, Tau's released snapshot includes model names, limits, costs, modalities,
reasoning support, and verified effort values. Thinking levels are `off`,
`minimal`, `low`, `medium`, `high`, `xhigh`, and `max`; `max` is distinct from
`xhigh`. Empty or toggle-only reasoning options do not replace provider/manual
behavior. Hugging Face `zai-org/GLM-5.2` currently uses a narrow verified
correction exposing `off`, `high`, and `max`, so Tau never sends its unsupported
`medium` value. A bundled snapshot keeps startup offline. Opening `/model`
refreshes catalogs in the background and caches them in
`~/.tau/models-store.json`; run `tau update --models` to force revalidation.
New models and capability changes can therefore arrive without upgrading Tau.
Set `TAU_OFFLINE=1` to use cached/bundled data without catalog network access.

For a session without an explicit preference, Tau sends the bare model ID on
every request and lets Hugging Face choose the backing provider each time. Tau
records Hugging Face's `x-inference-provider` response header on each assistant
message for diagnostics and cache analysis. `/session` also shows the last
observed provider, but Tau never turns that observation into an outbound suffix.
Resuming an automatic session ignores a route saved by older sticky-routing
versions. To choose a fixed provider instead, add a per-model
`inference_providers` preference to `~/.tau/providers.json`:

```json
{
  "schema_version": 2,
  "default_provider": "huggingface",
  "provider_preferences": {
    "huggingface": {
      "default_model": "zai-org/GLM-5.2",
      "inference_providers": { "zai-org/GLM-5.2": "deepinfra" }
    }
  },
  "scoped_models": []
}
```

Use the exact provider suffix advertised for that model by Hugging Face. Tau
sends `zai-org/GLM-5.2:deepinfra` on the wire and continues to display and store
the logical `zai-org/GLM-5.2` model. The pin survives resume; changing the
preference does not rewrite existing sessions. `/session` shows the active pin.
Route selection is available through the external
[`alejandro-ao/tau-huggingface`](https://github.com/alejandro-ao/tau-huggingface)
extension rather than a built-in command. It requires Tau 0.3.10 or newer. Clone
and load it explicitly:

```bash
git clone https://github.com/alejandro-ao/tau-huggingface.git
tau -e ./tau-huggingface
```

Then use `/hf route` to pick from the model's currently live routes,
`/hf route <provider>` to select a fixed route, or `/hf route automatic` to
clear a fixed route and return to non-sticky automatic routing. Switching models
uses that model's configured fixed route or starts automatic routing again.
`/session` reports `automatic (last observed <provider>)` when diagnostic
metadata is available and `<provider> (fixed)` for an explicit route.

Transient failures retain the normal provider-level retry rules: they retry the
same wire model, and stream failures are not retried after text or a tool call
has started. Automatic requests remain bare during those retries. Routes chosen
through `/hf route <provider>` or the `inference_providers` preference remain
fixed so Tau never overrides explicit user intent. A fixed route can improve
provider-local prefix-cache consistency, but cannot prevent eviction, TTL expiry,
or load balancing among workers. Automatic routing may switch providers and
incur a cold prefix prefill. See
[Configuration](/reference/configuration/#provider-preferences).

### Moonshot AI API vs. Kimi Code

Both Kimi providers authenticate requests with Bearer API keys; neither uses
OAuth. They are separate because the keys come from different consoles, use
different endpoints, and charge against different billing plans:

| Tau provider | Access and billing | Model | Endpoint | Environment variable |
| --- | --- | --- | --- | --- |
| `moonshotai` | Pay-as-you-go key from the [Kimi Open Platform](https://platform.kimi.ai/console/api-keys) | `kimi-k2.7-code` | `https://api.moonshot.ai/v1` | `MOONSHOT_API_KEY` |
| `kimi-code` | Subscription key from the [Kimi Code console](https://www.kimi.com/code/console) | `k3` or rolling `kimi-for-coding` alias | `https://api.kimi.com/coding/v1` | `KIMI_CODE_API_KEY` |

Kimi K3 uses the `k3` model ID, accepts text and image input, and supports up to
a 1,048,576-token context window on eligible plans. It supports three
reasoning-effort levels via the `reasoning_effort` field: `low`, `high`, and
`max` (default). Tau exposes these as the distinct `low`, `high`, and `max`
thinking levels, and starts new K3 sessions at `max` unless a remembered
per-model choice exists. Start a new session when switching to K3 so the
previous model's context cache is not re-prefilled. See
[Kimi's model documentation](https://www.kimi.com/code/docs/en/kimi-code/models)
for current plan availability and context limits.

A key for one service should not be treated as interchangeable with a key for
the other. Tau stores them independently under the `moonshotai` and `kimi-code`
credential names, so `/login moonshotai` and `/login kimi-code` can configure
both at once. The distinct environment variable names provide the same
separation when credentials are supplied through the shell.

Credentials saved through `/login` live in `~/.tau/credentials.json` with
private `0600` permissions and atomic file replacement. The file is not
encrypted; protect your Tau home directory and do not share its contents. The custom-provider
flow asks for the provider name, display name, base URL, API-key environment
variable, default model, and API key; it writes the provider definition to
`~/.tau/catalog.toml` and runtime preferences to `~/.tau/providers.json`.

Check what's configured and how each provider will authenticate:

```bash
tau providers
```

## Managing saved credentials

Use these slash commands inside Tau:

```text
/login [provider]   # add or refresh a saved credential
/logout [provider]  # remove a saved credential
```

Saved credentials take precedence over environment variables. `/logout` only
edits saved credentials — it never touches your environment or `providers.json`.
The `/logout` picker lists each built-in provider that has a saved credential,
then every other saved credential by the name it is stored under: a custom
provider's key, or a key whose provider is gone. It leaves out the keys of
llama.cpp servers, which `/local` keeps. `/logout <name>` takes a built-in
provider, a stored name from that list, or a custom provider's name; for a name
with nothing saved under it, Tau says so and lists what is saved. A custom
provider whose key is removed stays defined in `catalog.toml` and can still read
its key from the environment variable you gave it.

Logging out of the provider the session is using does not take the key from the
running session. Tau rebuilds the provider from what is left, such as the
provider's environment variable; when nothing is, it says so, and the session
keeps using the key it has until you switch provider or restart Tau.

A session that does not save provider settings, such as a child session, refuses
`/login` and saves nothing; log in from your main session instead.

### Multiple account profiles

Tau stores one saved credential per provider in its user-data home. To use
multiple accounts for the same provider, give each account a separate
`TAU_HOME`. This isolates credentials, sessions, provider preferences, settings,
extensions, and caches:

```bash
# POSIX shells
install -d -m 700 "$HOME/.tau-work" "$HOME/.tau-personal"
alias tau-work='TAU_HOME="$HOME/.tau-work" command tau'
alias tau-personal='TAU_HOME="$HOME/.tau-personal" command tau'
```

In PowerShell, a function can scope the environment change to one invocation:

```powershell
function tau-personal {
  $previous = $env:TAU_HOME
  try { $env:TAU_HOME = "$HOME\.tau-personal"; tau @args }
  finally { $env:TAU_HOME = $previous }
}
```

Run each alias or function and authenticate that profile once:

```text
/login anthropic-subscription
```

`TAU_HOME` must be an absolute path after optional `~` expansion. User-level
`~/.agents` resources and project `.tau`/`.agents` resources remain shared, as
do credentials supplied directly through environment variables. See
[Configuration](/reference/configuration/#tau-home) for the
complete boundary.

> [!NOTE] OAuth troubleshooting
> Browser login can fall back to a pasted redirect URL/code when the callback
> port is unavailable or the browser runs on another machine. In that flow the
> login screen copies the authorization URL to your clipboard and renders it as
> a link, so paste or click it rather than selecting the wrapped text — a URL
> reassembled by hand loses characters at the line breaks and the provider
> rejects it. Copilot uses a device code instead: open the short verification
> URL and enter the code shown beneath it. A denied or expired code requires a
> new `/login`. If a Copilot model reports that it is unsupported, enable it in
> Copilot Chat's model selector or ask your organization administrator;
> provider/model access varies by plan and policy.

## The providers screen

`/providers`, or **Providers** in `/settings`, lists every provider Tau knows:
your custom providers first, then those with a key, then the rest. The pane
below the list shows the highlighted provider's URL, key, default model and
models.

- **Enter** edits the provider. For a custom provider you can change its name,
  base URL, key variable, default model and key. For a built-in provider you can
  change only its default model and key, because the catalog defines the rest.
  Leave the key empty to keep the one saved.
- **p** asks a custom OpenAI-compatible server what models it serves, and saves
  nothing yet. The dialog names the listed models the server no longer serves,
  and offers a checklist of the models it serves that are not listed. Every
  model starts ticked; untick one that is not for chat, such as an embedding
  model. **Add** lists the ticked models in `catalog.toml`, with the context
  windows the server reports. Models are never removed: one the server no longer
  serves is only named.
- **a** opens the same form as `/login custom`, to add an endpoint.

Edits are written in place in `catalog.toml`: only the lines of the values that
change are written again. Every other line stays as it is, comments included,
and so does a comment at the end of a line that is written again. A comment
inside a value that spans several lines, such as a long `models` list, is lost
when that value changes. The file keeps its line endings, and if it is a
symbolic link the file it points at is the one changed.

The default model is kept in `providers.json` and the key in `credentials.json`,
as `/login` keeps them. Changing a provider's default model does not make it
your default provider. A key saved for a custom provider that has no
`credential_name` gets one in `catalog.toml`, so the key can be found.

The screen does not open while the agent is running, and a save is refused
during a run. A save or probe that fails says why below the provider's details.

## Choosing and switching models

- **`/model`** — open the [Models dialog](/guides/tui/#models-and-starring)
  (lists models across configured providers; choosing one can switch the active
  provider too). Its pane also stars the model and sets its default thinking
  level.
- **`tau -m <model>`** or **`tau --provider <name> -m <model>`** — choose at
  launch.
- **Ctrl+P** / **Shift+Ctrl+P** — cycle your *starred* models forward / backward
  without opening the dialog. Star a model by ticking `Starred` in its pane in
  the `/model` dialog, which lists them first. Pi calls these scoped models and
  edits them with `/scoped-models`, which Tau does not have. Tau's own
  `scoped_models` key in `~/.tau/providers.json` keeps Pi's word; Pi stores its
  list as `enabledModels` in its `settings.json`, so nothing is shared.

The dialog opens from the current snapshot without waiting for provider settings
to reload. A background refresh that omits the active model leaves its existing
runtime working, but does not offer that model as a new selection. Even an empty
catalog does not prevent the dialog from opening when the active model is stale.

A `/model` (or Ctrl+P/Shift+Ctrl+P) selection applies immediately to the session
and is previewed in the status bar until your next message, when Tau commits it.
`/new` commits it too, and the new session starts on it. Committed selections
are also saved as the provider's **default model** in `~/.tau/providers.json`.
If you explicitly change the thinking level before sending, Tau remembers that
level for the selected provider/model pair too. Brand-new sessions therefore
restore both choices. Quitting before sending leaves saved defaults unchanged,
and automatic thinking coercion caused by a model preview is not remembered.
Launching with `tau -m <model>` or `--thinking <level>` overrides the
corresponding default for that run only; it does not change saved preferences.
To edit defaults by hand, see [configuration](/reference/configuration/).

Tau validates the selected model against the active provider's configured model
list before creating or refreshing a runtime provider. This prevents accidental
provider/model mismatches, such as trying to send an API-only OpenAI model to the
separate `openai-codex` subscription provider.

When a switch crosses provider APIs, Tau compiles existing tool history for the
target provider. Provider-specific tool-call IDs are deterministically translated
to a portable format, with the same translated ID used for each call and result.
When compiling history for Anthropic, Tau also omits opaque reasoning signatures
created by other APIs. This lets a session continue after tools have run without
exposing users to provider validation errors or rewriting the saved JSONL history.

### Claude Opus 5

Tau supports Anthropic's `claude-opus-5` through the direct `anthropic`
provider. The model has a 1M-token context window, accepts text and images,
generates up to 128k tokens, and costs $5 / $25 per million input/output tokens.
Anthropic enables adaptive thinking by default. Tau exposes models.dev's
verified `low`, `medium`, `high`, `xhigh`, and `max` efforts as distinct modes.

Use `/login anthropic-api` or `/login anthropic-subscription`, then select
**Claude Opus 5** in `/model`. See Anthropic's
[Claude Opus 5 guide](https://platform.claude.com/docs/en/about-claude/models/whats-new-opus-5)
for current behavior and availability.

## Dynamic extension providers

Tau's extension API has a process-local `DynamicProvider` contract validated
by a permanent second fake backend and a test-only Ollama adapter. Unlike
providers created by `/login custom` or `tau setup`, these definitions are
source/generation-owned overlays and are never copied into `catalog.toml`,
`providers.json`, sessions, or generic disk storage. Source ownership is a stable
host identity derived from the canonical extension entry path—not the display
name. Tau freezes every discovered identity before importing extension code, so
symlink retargeting cannot change registration or cleanup ownership; separate
same-name extension files cannot remove one another's providers. They support
dormant model sets, deeply immutable compatibility metadata, atomic
model-snapshot refresh, per-caller refresh deadlines, retry-safe coalescing, and
required/optional/no authentication without fake keys or exposed auth provenance.
Custom auth-resolution exceptions are reduced to a categorical host error during
runtime creation; Tau's required-key guidance remains actionable.

Phase 1 established the contracts and registry mechanics. The `/local` host now
provides the generic TUI flow for registered dynamic local backends. Dynamic
providers still do not become durable catalog entries or automatic startup
fallbacks: configure a backend, then choose its provider/model explicitly. The
trusted built-in llama.cpp provider is the narrow exception: Tau may persist its
stable provider ID plus exact model ID, as a starred model or as the default for
new sessions, and the thinking level chosen for a model. An unloaded/stale
reference remains visible as unavailable and cannot trigger load or download.
User and project dynamic providers cannot opt into durable references. See the
[local backends guide](/guides/local-inference/) and
[Extensions](/guides/extensions/#dynamic-providers).

## Adding a custom / local provider

Any OpenAI-compatible endpoint works — including local servers like llama.cpp or
Ollama. The easiest interactive path is:

```text
/login custom
```

It is also the **Other (OpenAI-compatible)…** row at the end of the `/login`
list. Tau asks for a name, the server's URL, its model ids (separated by commas)
and an API key; ←/→ choose the default model among those listed. The name you
type is shown in the UI, and the id used in commands is derived from it (shown
under the field). The key is also read from an environment variable, derived
from the id unless you fill in **Key variable**. Tau saves the API key, writes
the provider metadata to `~/.tau/catalog.toml`, and makes the provider available
immediately.

The provider's context windows are learned from its server once it answers; see
[Context windows from the server](#context-windows-from-the-server).

### Built-in llama.cpp backend

Tau's first-class llama.cpp integration is configured through the provider-neutral
`/local` command. For download/load/unload management, start llama.cpp
independently in router mode without a model argument:

```bash
llama-server --models-max 1 --parallel 1 --flash-attn auto
```

See the [official router guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#using-multiple-models)
and Tau's complete guide below before adding hardware- or model-specific flags.

Then open Tau and run:

```text
/local
```

Choose and confirm the recommended `llama.cpp` backend. Tau automatically
checks the saved, environment, or default endpoint; use **Configure** for a
server elsewhere and an optional API key. Tau discovers exact loaded model IDs
through OpenAI-compatible or compatible router discovery; it does not use a
fake key or fake model. Compatible b9688–b10595 routers show arrow-key
navigable model states plus explicitly confirmed load, unload, Hugging Face GGUF
search, and server-side download actions. Load/download confirmations preselect
Cancel as an unlabelled safety default. Closing `/local` leaves an active
server-side download running; reopen it to cancel explicitly. No key means no
`Authorization` header. A saved key takes precedence over `LLAMA_API_KEY`.

Use the discovered ID explicitly from the TUI or print mode:

```bash
tau --provider llama.cpp --model <model-id>
tau --provider llama.cpp --model <model-id> --print "summarize this project"
```

The configured endpoint and safe model snapshot are stored under
`~/.tau/state/extensions/llama.cpp.json`; secrets stay in the credential store.
A cached snapshot allows explicit startup during temporary server downtime.
`/local` never scans ports or processes, stops the external server, or deletes
model files. To use several servers, add named ones in `/local`: each is a
provider of its own, `llama.cpp-<name>`. See the [complete llama.cpp
guide](/guides/local-inference/) for endpoint precedence, Doctor, reset, and
troubleshooting.

An older manually configured provider named `llama-cpp` remains separate and is
not migrated. Configure the built-in `llama.cpp` layer through `/local`, and use
the custom-provider flow below for Ollama and other OpenAI-compatible servers.
Tau does not ship an Ollama backend.

For scripted or one-off setup with another OpenAI-compatible server, use the
same `tau setup` flow. For example, Ollama's OpenAI-compatible endpoint usually
runs at `http://localhost:11434/v1`:

```bash
tau --provider local \
  --base-url http://localhost:11434/v1 \
  --api-key-env LOCAL_API_KEY \
  --model qwen \
  setup
```

This writes the provider definition to `~/.tau/catalog.toml`, writes runtime
preferences to `~/.tau/providers.json`, and (by default) makes it the default
provider.

For reusable provider definitions, add a user-level catalog overlay at
`~/.tau/catalog.toml`:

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

Tau loads its bundled `src/tau_coding/data/catalog.toml` first, then overlays
`~/.tau/catalog.toml`. A user entry with the same `name` can extend or override a
built-in provider: scalar fields replace built-in values, `models` are merged
with your models first, and `context_windows` are merged.

There is intentionally **no project-level** `.tau/catalog.toml`. Only the
user-level `~/.tau/catalog.toml` is loaded, so cloning a repository cannot
silently redirect a provider's `base_url` or credentials to an unexpected
service.

### Context windows from the server

This is about custom providers in `catalog.toml`. A server added in `/local`
[reports more](/guides/local-inference/#what-tau-learns-from-the-server), and
needs no catalog entry.

A local server's window is the one it was started with, so the same model on two
hosts can have two windows. Tau learns it from the server rather than guessing
from the model's name.

When a custom provider's model has no window in the catalog, Tau asks the
server's `/models` once, after the model's first successful answer: by then the
server has loaded the model and can report the window it was started with. Tau
uses that window for the rest of the session and saves it to
`~/.tau/catalog.toml`, so later sessions start with it. A window the catalog
already has is never asked for, so a deliberate value you set stays.

That ask never notices a window that changed, such as a server restarted with a
new `--ctx-size`. `/model-probe [model]` asks the server about the current
model, or the one named, and saves the answer over the catalog's value. If the
server reports no window, because the model is not loaded, Tau loads it with a
one-token request and asks again. A large model can take minutes to load, and on
a llama-swap host loading one may unload another, so the probe is refused while
a run is going and while another probe is loading. In the TUI it runs in the
background and reports in the transcript when it is done.

When a request overflows and the server names its window in the error, as
llama.cpp does ("exceeds the available context size (N tokens)"), a window below
the one in use is used for the rest of the session, so compaction aims below it.
It is not saved; a later `/model-probe` replaces it.

With `TAU_OFFLINE` set, Tau asks no server for a window, and `/model-probe`
refuses.

Run the custom provider with:

```bash
tau --provider local-gateway
tau --provider local-gateway "summarize this project"    # TUI with an initial prompt
tau --provider local-gateway -p "summarize this project" # one-shot print mode
```

Catalog TOML is for provider and model metadata. It does **not** accept runtime
request options such as custom HTTP headers, timeouts, or retry settings. Put
those in `~/.tau/providers.json` instead. Saved `providers.json` entries support
`headers`, `timeout_seconds`, `max_retries`, and `max_retry_delay_seconds`, and
the opt-in local-server options described under [Single-slot local
servers](#single-slot-local-servers). For the full JSON shape, the catalog TOML
shape, and `thinking_levels` for custom models, see
[Configuration](/reference/configuration/#providers).

> [!TIP] Hugging Face org billing
> To send a Hugging Face billing header, keep the provider definition in the
> catalog, then add the header to the matching provider preference in
> `~/.tau/providers.json`:
>
> ```json
> {
>   "default_provider": "huggingface",
>   "provider_preferences": {
>     "huggingface": {
>       "default_model": "openai/gpt-oss-120b",
>       "headers": { "X-HF-Bill-To": "my-org" },
>       "thinking_defaults": { "openai/gpt-oss-120b": "low" },
>       "timeout_seconds": 60,
>       "max_retries": 2,
>       "max_retry_delay_seconds": 1
>     }
>   },
>   "scoped_models": []
> }
> ```

## Slow and stalled servers

A response is ended by time only when the server stops sending. On
OpenAI-compatible providers, Tau calls a stream stalled when nothing arrives for
60 seconds, not even a keep-alive comment, and retries it, doubling the wait on
each try up to 10 minutes. Tau makes five tries by default, so a request that
lands on a server still loading its model can succeed once the load finishes. A
server that accepts requests and never answers uses all five, about 25 minutes,
before Tau reports an error. A steady stream, however slow, is never stopped. A
`--timeout-seconds` above a try's wait raises that wait to match.

Set `TAU_STREAM_STALL_SECONDS` to use one fixed wait on every try, or to `0` or
`off` to turn the timer off. Once text or a tool call has arrived, a stall is
reported as an error rather than retried.

A server can also go quiet after streaming only thinking, before any answer.
Nothing has been said or done yet, so Tau retries such a stream once and starts
the reply over: the first attempt's thinking is dropped, and a client that joins
deltas by content index sees the thinking block begin again (see
`AssistantRetryEvent` in `tau_agent.provider_events`). The status line then
reads `after thinking, then <reason>`, for example
`after thinking, then the server sent nothing for 60 s`. Only once, so a hosted
model is not billed for its reasoning on every try.

A stream that closes before the server says it has finished, as a server
dropping a request can, did not finish. That is a chat completions stream with
neither a finish reason nor `[DONE]` (an empty finish reason counts as none), a
Responses stream (Codex's too) without its final event, a Mistral stream with
neither a finish reason nor `[DONE]`, or an Anthropic stream with neither a stop
reason nor `message_stop` (a gateway's `[DONE]` ends one only after a whole
answer). Before any answer text it is retried like a dropped connection, with
the reason `the stream ended before the model finished`; on Mistral, only before
any thinking too. If it was writing a tool call, the reply ends as an error and
the partial call does not run. Answer text that arrived is not asked for again:
the reply ends as an error that keeps it, but on chat completions it is kept as
the answer, since some servers send neither marker.

A chat completions reply that ends with a finish reason saying the server gave
up (`insufficient_system_resource`, `aborted`, or `error` with no message of the
server's own) did not finish either. It is retried if no answer had begun, and
otherwise ends as an error that keeps the text.

An answer stopped by the provider's content filter is kept, marked as cut off,
and the model is not asked to go on.

An error the server sends inside the stream, or a plain JSON body from a server
that ignores streaming, ends the reply as an error with the server's own message
and is not retried. The exception is Anthropic's transient stream errors
(`overloaded_error`, `rate_limit_error` and `api_error`), which are retried like
a dropped connection: before any answer, and after only thinking just once.

Each retry appears as a status line while Tau waits, and print mode writes it to
stderr, so you can see that Tau is waiting, not hung.

## Single-slot local servers

A llama.cpp server keeps a cached prompt prefix per slot, and with
`--parallel 1` it has exactly one slot. Tau's hosted-API cache hints
(`prompt_cache_key`, affinity headers) do nothing there, so custom
OpenAI-compatible providers that point at `llama-server` can opt in to its own
fields in `~/.tau/providers.json`. Every option is off unless you set it:

```json
{
  "provider_preferences": {
    "llama": {
      "cache_prompt": true,
      "id_slot_count": 1,
      "max_concurrent_requests": 1
    }
  }
}
```

- `cache_prompt: true` sends llama.cpp's `cache_prompt` field, asking the server
  to reuse the longest cached prefix instead of reprocessing the whole prompt.
  Current `llama-server` builds default it on; setting it keeps the behavior
  explicit and turns it on for older builds.
- `id_slot_count` sends an `id_slot` chosen from the session id, in
  `0..id_slot_count-1`. Set it to the server's `--parallel` value. Each session
  then asks for the same slot on every turn (and after a resume), so sessions on
  a multi-slot server stop overwriting each other's cached prefix. Requests
  without a session id, such as model discovery, omit it.
- `max_concurrent_requests` (integer ≥ 1) makes Tau queue its own requests to
  this provider once that many are in flight. With `1`, a background subagent's
  request waits for the main session's request to finish, and vice versa,
  instead of both being sent and evicting each other's cached prefix from the
  one slot. The waiting session shows a notice such as
  `Waiting for llama: 1 request ahead (max_concurrent_requests=1)`. The queue is
  shared by everything in one Tau process (sessions, in-process subagents,
  compaction, naming); it cannot see other Tau processes or other clients of the
  same server.

`cache_prompt` and `id_slot` apply to chat-completions requests only. Servers
that reject unknown request fields will fail with them set, so enable them only
for llama.cpp or servers that accept its fields. The built-in `llama.cpp`
backend configured through `/local` is managed separately and does not read
these preferences.

## Prompt-cache misses

Tau watches the `cache_read` count that providers report with each response.
Once a provider and model have served part of a prompt from cache in the current
session, a later response that reports no cache read for a prompt of at least
8,192 tokens shows a status line such as:

```text
… Prompt cache miss: 41,250 prompt tokens reprocessed (earlier llama turns were served from cache)
```

On a hosted API this usually means the cache expired between turns and the
prompt was billed at the full input price. On a local server with one slot, it
usually means another request (a subagent, another Tau process, or another
client) used the slot and evicted this session's cached prefix, so the turn ran
as slowly as a cold start. The same signal reaches extensions and RPC clients as
the `prompt_cache_miss` event. Providers that never report cache reads never
show it.

A compaction's own request can displace the cached prefix, so the turn after it
is not judged, and a new or resumed session is not judged until it has seen a
cache hit of its own.

## How credentials are resolved

For a given provider, Tau uses, in order: a stored credential in
`~/.tau/credentials.json`, then the environment variable named by the provider's
`api_key_env`. OAuth credentials are refreshed immediately before a request and
the replacement is saved atomically. Use `/login` for built-in providers or
`/login custom` for OpenAI-compatible custom providers.
