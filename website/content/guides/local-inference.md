---
title: Local inference with llama.cpp
description: Configure Tau's built-in llama.cpp backend through /local.
---

Tau ships llama.cpp as a trusted, hidden built-in local backend. The
provider-neutral entry point is `/local`; there is no `/llama` or `/llama-cpp`
command. The built-in provider ID is `llama.cpp`, distinct from an older
user-created `llama-cpp` catalog provider.

## Start llama.cpp

Install llama.cpp separately using its official
[server quick start](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#quick-start).
Tau recommends [router mode](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#using-multiple-models)
for `/local` model download/load/unload management: start the server **without**
a model argument. This conservative single-user baseline keeps one model and
one inference slot resident:

```bash
llama-server \
  --models-max 1 \
  --parallel 1 \
  --flash-attn auto
```

Some installations expose the same entry point as `llama serve`. Bare
`llama-server` also works, but its defaults permit up to four loaded models and
choose the slot count automatically. A single-model server remains supported
for inference but does not expose router management:

```bash
llama-server -hf <tool-capable-gguf>
```

There is no universally optimal command. For one interactive Tau user with
enough unified memory/VRAM and a model supporting a 65,536-token context, use a
long-context profile only after confirming it fits:

```bash
llama-server \
  --models-max 1 \
  --parallel 1 \
  --ctx-size 65536 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
```

- `--models-max 1` limits simultaneously loaded models, not downloaded models.
- `--parallel 1` gives one request the context/KV cache instead of spending
  memory on concurrent slots.
- `q8_0` KV caches use less memory than the `f16` defaults while retaining more
  fidelity than lower-bit cache types.
- `--ctx-size 65536` can still exceed the hardware or model limit; reduce it
  first when loading fails.
- `--flash-attn auto` is portable; force `on` only on a supported backend.

Sampling and reasoning options are model behavior, not universal performance
settings. `--min-p 0` disables llama.cpp's default min-p sampler.
`--reasoning-effort medium` (or the older template-kwargs equivalent) and
`--reasoning-preserve` should be used only with templates that support them.
Check the model card and run `/local` → Doctor instead of applying those flags
to every model.

Some newer llama.cpp builds keep old reasoning in the prompt by default, with no
`--reasoning-preserve` given. Gemma 4 then reads all its earlier thinking on
every turn, which costs context and can make it loop: start its server with
`--no-reasoning-preserve`, if `llama-server --help` lists it.

The default endpoint is `http://127.0.0.1:8080`. Tau does not install, start,
stop, or scan for llama.cpp. Keep the server running while Tau uses it. In
compatible router mode, Tau can explicitly ask that independent server to
download a selected Hugging Face model; Tau itself never writes or deletes the
model file.

## Configure `/local`

Start Tau and enter:

```text
/local
```

Choose the recommended `llama.cpp` backend and confirm the choice, even when it
is the only backend. Tau immediately probes the saved endpoint,
`LLAMA_BASE_URL`, or the default `http://127.0.0.1:8080`. Use **Configure** for a
server URL elsewhere (with or without `/v1`) and an optional API key. Tau probes
only that one effective endpoint; it never scans ports, processes, or the local
network.

Endpoint precedence is:

1. a URL submitted through **Configure**;
2. the saved endpoint;
3. `LLAMA_BASE_URL` for the current process;
4. `http://127.0.0.1:8080` as the offered default.

Opening the confirmed backend triggers the probe. Probing the offered default
makes discovered models available for the current Tau process but does not save
the endpoint; use **Configure** to persist it. Successful discovery uses exact
IDs from `/v1/models` and never requires a fake model ID.

### Authentication

Use the optional key in one of these ways:

- enter it through the secret `/local` field; Tau stores it in
  `~/.tau/credentials.json`;
- set `LLAMA_API_KEY` for an environment-only setup;
- leave both empty for an unauthenticated server.

A stored key wins over `LLAMA_API_KEY`. Without a key Tau sends no
`Authorization` header. Keys never enter the llama.cpp state file, sessions,
exports, or diagnostics. See [Project trust and security](/guides/project-trust/#security-boundary).

### Several servers

To use more than one llama.cpp server, open `/local`, choose `llama.cpp`, then
**Add another server…**. Give it a name, its address, and its key if it has one.
A name is up to 32 lowercase letters, digits, hyphens and underscores.

Each named server is a provider of its own, `llama.cpp-<name>`. Its models are
listed under that provider in `/model`, and it has its own entry in `/local`:

```bash
tau --provider llama.cpp-gpu-box --model <model-id>
```

`LLAMA_BASE_URL` and `LLAMA_API_KEY` apply only to the unnamed `llama.cpp`
server, so its key is never sent to the others. A named server uses the address
and key saved for it. Its settings are in
`~/.tau/state/extensions/llama.cpp.d/<name>.json`, and its key is in
`~/.tau/credentials.json`.

A named server has **Remove this server…** in place of Reset. Removing deletes
its saved settings and its stored key; the server itself is not touched. A
conversation that is using the server keeps its connection until you choose
another model. Another Tau that is already running sees added and removed
servers after it restarts.

### What Tau learns from the server

Tau reads a model's context window, image input and thinking levels from the
server, so a llama.cpp server needs no entry in `catalog.toml`. The model list
gives some of this. The rest is in `/props`, which describes only a model that
is loaded.

Tau never loads a model just to describe it. A model nobody has loaded yet shows
no thinking levels, and is sent none, until its first answer. Tau then asks the
server again, offers the levels, and remembers what it learned for later
sessions. `/model-probe [model]` does the same without a conversation: it loads
the model with a one-token request, which may unload another one.

The levels are those the model's chat template takes. With `default`, where a
new model starts, Tau sends nothing about thinking and the server's own setting
decides. `off` turns thinking off. A model that can only turn thinking on or off
has `medium` for on. The level you choose is remembered for each model.

Tau does not learn output limits, and does not know how long a server keeps its
prompt cache.

### llama-swap

The llama.cpp backend also works with
[llama-swap](https://github.com/mostlygeek/llama-swap): add its address as you
would a llama.cpp server's. All its models are listed, and choosing one that is
not running makes llama-swap start it on the first message. Tau asks llama-swap
which models are running, and reads `/props` of those alone.

llama.cpp's own router is not asked this way: with several models in its list,
Tau offers no thinking levels for them yet.

This support is built into the llama.cpp backend for now. Loading and unloading
from `/local` is only for llama.cpp's own router.

## Choose a model

After setup, `/model` shows server-reported model IDs and display names. Start
explicitly when using scripts or a new TUI session:

```bash
tau --provider llama.cpp --model <model-id>
tau --provider llama.cpp --model <model-id> --print "summarize this project"
```

Both print mode and the TUI load the built-in provider before validating an
explicit selection. A saved safe snapshot can keep an explicit startup usable
while the server is temporarily down. If several models are available,
headless startup requires the exact `--model`; Tau never silently chooses a
different explicit model. Local inference is not an automatic global-provider
fallback.

A model you choose from a llama.cpp server, named or not, becomes the default
for new sessions, as any other model does. If the server is down, a new session
still starts on it from what Tau remembers. If the default cannot be used at
all, Tau says so and does not go on to another provider, which might be a paid
one. Removing a server clears a default that points to it.

Image input follows what the server reports. A model whose `/v1/models` entry
lists `image` in `architecture.input_modalities` (llama.cpp reports this when it
was started with a vision projector, `--mmproj`) receives images, for example
from the read tool. Reported `audio` and `video` inputs are ignored because Tau
does not send them. For older single-model servers that report no usable inputs
in `/v1/models`, Tau checks `/props.modalities.vision`. If neither endpoint
reports usable capabilities, the model is treated as text-only; declare its
image input with a [`catalog.toml`](/guides/providers-and-models/) entry instead.

The safe integration snapshot is stored at
`~/.tau/state/extensions/llama.cpp.json`. It contains only the normalized
endpoint, selected model reference, allowlisted model metadata, and a timestamp.
The file is versioned, locked, atomically replaced, and private. Dynamic provider
definitions are never copied into `catalog.toml` or `providers.json`, which holds
only which model is the default and the thinking level chosen for each.

## Router model management

A current `llama-server` started without a model runs in router mode. Tau enables
management only when `/props` identifies the router and its `build_info` is in
the tested **b9688–b10595** range. Unknown, older, or newer builds safely degrade
to `/v1/models` discovery: inference remains available, but Tau sends no router
mutation. Single-model servers remain fully supported.

After the automatic probe or Refresh confirms a compatible router, `/local`
lists loaded, sleeping, unloaded, loading, downloading, failed, and unknown
server states in a dedicated model section. A separate actions section contains
Hugging Face search/download, configuration, refresh, Doctor, and reset. Arrow
keys move within and between both sections, while Tab moves to the next section
and then to the buttons. Only the focused section shows a `focused` marker, accent border, and
highlighted row, so Enter's target is explicit. Only loaded or sleeping models
enter `/model`. Router models in the `unloaded` state are labelled **available to
load**; press Enter on one to review a loading confirmation. Enter on a
loaded/sleeping row offers use or unload. Actions are always explicit:

- Confirming an unloaded row waits until refreshed router state reports loaded
  or sleeping. If other models are active, choose whether to keep or unload
  them; Tau never decides for a shared router. Cancel is preselected as a safety
  default but is not labelled as recommended.
- **Unload model** asks for model-specific confirmation.
- **Search Hugging Face models…** accepts a model ID or search text, then opens
  an arrow-key navigable repository/quantization list with gating and reported
  sizes. `Q4_K_M` is marked recommended only as a UI preference, not persisted
  model metadata.
- **Download an exact Hugging Face model…** accepts
  `owner/repository[:quantization]`. Both search and exact-ID paths open a
  separate confirmation showing the selected model and known size before
  requesting the server-side download. During transfer, `/local` shows a
  full-width block progress bar, transferred bytes, and bytes remaining. Closing
  `/local` detaches from the transfer without stopping llama.cpp. Reopening it
  refreshes server status, reattaches to the latest byte progress, and offers
  **Cancel active download…**
  to stop the download explicitly. On completion, stale transfer text and the
  progress bar are cleared and the model immediately appears as **available to
  load**.

Progress is bounded and explicitly cancellable. llama.cpp documents
`/models/unload` as the cancel operation for load/download, so Tau requests it
and then refreshes. On a
timeout or lost connection Tau refreshes if possible and never replays the
interrupted POST; review state before manually retrying. Tau never restores,
unloads, downloads, or deletes a model without a displayed decision.

### Hugging Face tokens and gated repositories

Tau uses `HF_TOKEN`, `$HF_HOME/token`, or the standard Hugging Face token file
only for Hugging Face **search/details** requests. It does not save this token,
copy it into integration state, or forward it to llama.cpp. A gated repository
requires accepting its terms on `huggingface.co`.

The independently running llama.cpp server performs downloads, so that server
process separately needs an authorized `HF_TOKEN` in its own environment. A Tau
search succeeding does not prove the server can download a gated model.

## Starred llama.cpp models

Loaded or sleeping llama.cpp models can be starred and unstarred in the Models
dialog (`/model`, then `Starred` in the model's pane), then selected there or
cycled with **Ctrl+P** like other starred models. Tau persists only
`{provider: "llama.cpp", model: "<exact-id>"}`; the dynamic provider definition,
endpoint, credentials, and metadata stay out of `providers.json`.

If another client unloads the model, its starred row remains visible as
**unavailable**. It is inert: selecting or cycling cannot synthesize a model,
contact Hugging Face, or trigger router load/download. Unstar it in the Models
dialog, or load the model explicitly through `/local` and Refresh.

## Status and Doctor

`/local` provides status and refresh. Refresh publishes a complete model
snapshot atomically. Temporary downtime retains the last safe snapshot and marks
it stale; it does not erase the active provider or block unrelated providers. If
the server stops reporting the active model, Tau keeps the current runtime
usable, marks the snapshot stale, and does not offer a replacement model without
an explicit selection after the original model returns.

Doctor is an explicit action. It reports endpoint reachability, model discovery,
streaming, tool-schema acceptance, and observed tool-call emission. A model that
streams but does not emit the probe tool receives a compatibility warning rather
than a connectivity failure. Use a tool-capable instruct model and the server's
required chat-template options when tool calls are unavailable.

## Model profiles

Local models vary widely in speed and in how many characters they write per
token. Run `tau probe --provider <name> --model <model>` once after you start a
server. It measures decode and prefill speed and checks whether the server
honours `max_tokens`. Tau then refines the profile after every response. View it
with `tau profile show`, or as JSON with `tau profile show --json`. See [Model
profiles](/reference/cli/#model-profiles).

## Reset

Reset removes only Tau's llama.cpp integration settings and safe snapshot. It
never stops the external server or deletes model files. Settings reset and stored
credential deletion are separate actions; a stored credential remains until its
separate deletion confirmation succeeds.

## Troubleshooting

- **Connection refused or timeout:** start `llama-server`, check the exact URL,
  and choose `/local` → Refresh. Tau does not discover another port.
- **HTTP 401/403:** enter the server's configured key in `/local`, or set
  `LLAMA_API_KEY`. A stored key wins over the environment value.
- **Loading:** wait for llama.cpp to finish loading, then refresh.
- **`model limit reached` during download:** the shared router rejected the
  request. Review `/local`; unload another model only if intended, or try again
  later. Tau refreshes state and shows the router's exact rejection message.
- **Malformed or empty `/v1/models`:** inspect the server response and model
  loading state. Tau does not invent an ID or metadata.
- **Print mode reports an unavailable model:** configure `/local` first and pass
  `--provider llama.cpp` plus the exact discovered `--model`. A cached snapshot
  can work offline, but a first-time explicit model needs discovery.
- **Tools are not called:** run Doctor. Streaming can work while a model's GGUF
  chat template does not support tools. Use a tool-capable instruct GGUF and
  check llama.cpp's template/server flags.
- **An old `llama-cpp` provider remains:** it is a separate manually configured
  provider. Use `llama.cpp` for the built-in backend, or retain the old provider
  for its existing catalog setup.

## Migration from manual local providers

Existing custom OpenAI-compatible providers continue to work. To move a
manually configured llama.cpp server to the built-in integration, open
`/local`, choose and confirm the recommended backend, enter the endpoint and
optional key, then use the exact ID returned by `/v1/models`. The built-in
provider ID is `llama.cpp`; an older `llama-cpp` catalog entry is not migrated,
rewritten, or removed automatically. Remove it only after verifying the new
session. Ollama and other local servers remain on the custom-provider path and
are not shipped Tau backends.

Tau never copies old fake keys, fake model IDs, catalog definitions, project
settings, or environment endpoints into built-in state. Reset removes only
built-in settings and safe snapshots; it never stops a server or deletes model
files. For other OpenAI-compatible endpoints, keep using [`/login custom`](/guides/providers-and-models/#adding-a-custom--local-provider)
or `tau setup`.

Router management never changes the safety boundary: all mutations are explicit,
model files are never deleted, and standard OpenAI-compatible single-model
inference remains supported.
