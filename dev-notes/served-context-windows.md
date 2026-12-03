# Context windows from the server that serves the model

Fram sent requests past a local model's context window whenever the catalog did
not declare one. Compaction aimed at the default window, the server refused with
HTTP 400, and the user fixed it by hand-editing `~/.fram/catalog.toml`. This
note records how windows now come from the server.

## Why the provider, not the model

A llama.cpp server's window is the `--ctx-size` it was started with. The same
model on two hosts can run with two windows, so the number belongs to the
provider's entry, `[providers.context_windows]`, and is learned from that
provider's server. Nothing is guessed from a model's family.

## What was added

- `tau_coding/served_models.py` reads a `/v1/models` answer.
  `reported_context_window` takes `context_window` or `context_length` from one
  entry; llama-swap reports them only for a model it has loaded.
  `fetch_served_models` asks a server.
- In session: when the catalog has no window for a custom provider's model, the
  session asks the server once, after that model's first successful answer
  (`served_context_window`, then `catalog_edit.save_served_window`). Not before:
  a llama-swap host reports a window only for a model it has loaded since it
  started, and a load can take minutes, so Fram waits for the load the user's
  own request causes rather than causing one. The window is used for the rest of
  the session and saved to the user catalog. A window the catalog has is never
  asked for.
- `catalog_edit` saves it in place, touching only the keys of the provider's
  `[providers.context_windows]` table, so the user's comments survive. An inline
  `context_windows` is refused, and every result is parsed again.
  `catalog_loader.write_user_catalog_text` checks the merged catalog loads
  before writing it atomically.
- `/model-probe [model]` asks on request, for when a window changed: a server
  restarted with a new `--ctx-size` is never asked about, because the catalog
  has a window. `CodingSession.probe_model_window` asks `/models`; if no window
  comes back, `served_models.load_served_model` sends a one-token request to
  load the model and the server is asked again. The answer replaces the
  catalog's value. The command only returns `CommandResult.model_probe`; the TUI
  runs the probe in a worker, through `SessionClient.probe_model_window`,
  because a large model's load can take minutes and the key handler must not
  wait for it.
- At run time, `stated_context_window` reads the window from an overflow error
  ("exceeds the available context size (N tokens)", or "maximum context length
  is N tokens"). When it is below the window in use, the session keeps it for
  that provider and model, ahead of every declared source, so compaction and the
  usage display aim below it from then on. It is not saved, and a `/model-probe`
  answer replaces it.

Nothing is asked when a provider is added, and there is no bulk refresh. A
llama-swap host reports a window only for a loaded model, so asking at add time
mostly finds nothing, and `/model-probe` covers a window that changed. The probe
is refused during a run, and while another probe is loading, because loading a
model on a llama-swap host may unload the one answering. Any failure to ask, or
to save, leaves the turn as it was.

## How it maps to Pi

Pi keeps model limits in its model registry and lets providers supply them. Fram
keeps the same split: the catalog is the registry, a provider's server is the
source, and the session only consults what was learned.

## How to test it

```bash
uv run pytest tests/test_served_models.py tests/test_catalog_edit.py \
  tests/test_served_window_session.py -q
uv run pytest tests/test_tui_app.py tests/test_commands.py -q -k "model_probe or pi_aligned"
uv run pytest tests/test_coding_session.py -q -k stated
```
