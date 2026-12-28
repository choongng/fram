# What a llama.cpp server says of its models

## What was added

A llama.cpp server added in `/local` needs no hand-written settings. Fram reads
each model's context window, image input and thinking levels from the server,
sends the chosen level, and can save such a model as the default for new
sessions.

## Why

`/v1/models` lists models but says nothing about thinking, so each server had to
be described again in `catalog.toml`, on every machine. The llama-server behind
it does know: `/props` has the chat template and what the template takes.

## How it works

- `llama_cpp/props.py` reads `/props`. `chat_template_caps` gives the efforts. A
  template with only an on/off switch gets `off` and `medium`, because
  llama-server takes any effort but `none` as on.
- `default` is the first level of every such model, and where a new one starts:
  no thinking field is sent, and the server's own setting decides.
- `/props` describes a loaded model only. llama-swap has none of its own, and
  passes `/upstream/<model>/props` on, starting the model first. Discovery must
  not do that, so it asks only the models `/running` lists as ready.
- What was learned is kept in the server's state file. A model never loaded has
  unknown levels, and is sent none. `DynamicProvider.learns_from_use` tells the
  session to refresh the provider once after such a model's first answer. The
  answer is shown first, and the level the session then has is saved in it, so a
  resumed session keeps it.
- `update_dynamic_model_runtime` changes the request settings of the running
  provider, so a new level needs no new connection. A provider with a factory of
  its own is left alone.

`providers.json` has two new fields, written only when set:
`default_dynamic_model` and `dynamic_thinking_defaults`. They are apart from
`default_provider` and `provider_preferences` because those must name providers
of the catalog. Only built-in providers with stable references may use them; an
extension's provider may be gone at the next start.

A saved default that cannot be used stops the start with an explanation. Going
on to `default_provider` could spend money the user did not mean to spend.

## Older versions

An older Fram or Tau ignores the two `providers.json` fields, but refuses a
server state file with `thinking_levels` in it. After going back to one, remove
the server's file and add the server again.

## What is left

- Output limits and the life of the prompt cache are not in `/props`. They keep
  their defaults for these servers.
- A router's models use the model list and what is remembered. `/props?model=`
  would tell more, and is not asked.
- llama-swap support sits inside the llama.cpp backend for now. A host that
  swaps models and a server that runs one are different things, and a later
  design should separate them.

## How it maps to Pi

Pi has thinking levels per model from its catalog. Learning them from the server
is Tau's own, as is the local-backend host.

## How to test

```bash
uv run pytest tests/test_llama_cpp_details.py tests/test_llama_cpp_servers.py
```
