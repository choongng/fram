# Named llama.cpp servers

## What was added

A home can have several llama.cpp servers. The built-in `llama.cpp` provider
stays as it was; **Add another server…** in `/local` saves a named one, which is
a provider and a local backend of its own with the id `llama.cpp-<name>`.
**Remove this server…** deletes it.

## Why it is a provider per server

Everything that names a model does so as a provider and a model: `/model`,
`--provider`, starred models, saved sessions. With one provider for all servers,
two that serve the same model could not be told apart. With one provider each,
none of that code had to change.

## How it works

- `LlamaCppServers` (`llama_cpp/servers.py`) makes one `LlamaCppService` per
  server and registers them all at start. A named server exists as long as its
  file does: `state/extensions/llama.cpp.d/<name>.json`, in the same format as
  the unnamed server's file. There is no separate list to fall out of step.
- A named service drops `LLAMA_BASE_URL` and `LLAMA_API_KEY`. The environment
  has one key, for one server; sending it to every server would hand it to the
  wrong ones.
- A named server whose file cannot be read asks nothing, and says to remove it
  and add it again. It must not fall back to the default address, which is
  another server.
- Unused stored keys are deleted at start. A key counts as used if any server's
  file names it, and if one file cannot be read no key is deleted.
- A refresh saves nothing if the server's file is gone, so another process that
  still shows a removed server does not bring it back.
- A new server is registered once it has been asked for its models, or has not
  answered. Cancelling before that removes its file and key again, so the name
  is free.

An older Fram or Tau on the same home does not know the named files. When it
starts, it sees their keys as unused and deletes them. The keys then have to be
entered again with Configure.

## The generic contract

The host knows nothing of llama.cpp. `LocalBackend` got two optional
capabilities:

- `add_server` with `add_server_spec`, the form to fill in. The callback
  registers the new backend and names it in `added_backend_id`; the screen then
  turns to it.
- `remove_server`, which deletes what the backend saved.
  `LocalBackendRegistry.remove_server` takes the backend and its provider out of
  the registries once the callback has finished. Doing it inside the callback
  would cancel the operation that is running.

They are read from the backend, not from `LocalBackendStatus.actions`, so a
server that is down can still be removed.

A session that uses a removed server keeps the connection it has until another
model is chosen.

## The providers screen

`/providers` used to give its detail pane the height of whatever it showed, so
the dialog grew and shrank at each step through the list. The pane now takes the
height its longest provider needs at the current width, up to the same limit of
12 rows. It is measured again when the list is read or the terminal is resized.
`FitsTerminal` honours a height set in cells, and still shrinks it on a short
terminal.

## How it maps to Pi

This does not follow a design of Pi's. It extends Tau's own local-backend host,
described in `architecture/phase-6-local-inference-hardening.md`.

## How to test

```bash
uv run pytest tests/test_llama_cpp_servers.py tests/test_tui_local_backends.py tests/test_tui_providers_screen.py
```
