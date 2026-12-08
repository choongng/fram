# The providers screen

Adding a custom provider had a form (`/login custom`), but nothing showed the
providers afterwards. Changing a base URL meant hand-editing `catalog.toml`, and
taking in a model a server had started serving meant editing it again.
`/providers` lists the providers, edits one, and asks a custom server what it
serves.

## Layers

- `tau_coding/provider_admin.py` holds the home-level calls:
  - `list_providers` and `provider_edit_problem`.
  - `save_provider_edit`.
  - `probe_provider_models`, which writes nothing.
  - `add_provider_models`.

  It reads the effective catalog, `providers.json` and the credential store of
  the home it is given.
- `SessionClient` carries the four calls, as it does the logins. A frontend
  never writes a home itself. Over `tau attach` the calls go on the wire, so the
  served session's home is the one edited. A server of an older build answers
  `no_such_method`, which the remote client raises as `NotImplementedError`.
  `save_provider_edit` and `add_provider_models` are queued calls of a shared
  session, like the other writes.
- `tui/providers_screen.py` holds the screens: `ProvidersScreen`,
  `ProviderEditScreen` and `ProviderProbeScreen`. They depend only on the
  `ProviderCalls` protocol, a slice of `SessionClient`, so their tests use a
  fake.

## Decisions

- **A probe is read-only, and adding is a choice.** A llama-swap host serves its
  embedding model next to its chat models. Adding everything it serves would
  offer an embedding model in `/model`. So the probe dialog ticks every new
  model and the user unticks what is not for chat.
- **Nothing is removed.** A listed model the server does not serve is named, not
  deleted. It may be unloaded for now, and its catalog entry may hold metadata
  worth keeping.
- **Only a custom OpenAI-compatible provider is probed**, the same rule as
  `Session._served_window_provider`. A built-in provider's models come from the
  catalog.
- **A built-in provider edits only its default and key.** The rest is the
  catalog's. Overriding a built-in's URL belongs in `catalog.toml`, where the
  overlay is explicit.
- **In-place edits.** `catalog_edit.set_provider_values` replaces only the lines
  of the keys it sets. A value that spans lines is found by adding lines until
  `tomllib` parses them. A missing key is added after the provider's last key,
  before any trailing comment. The comment ending a one-line value is kept;
  comments inside a value over several lines go with it. The result is parsed
  again and must equal the intended change, or nothing is written. The file's
  line endings are kept, and a catalog that is a symbolic link has its target
  replaced, so the link stays.
- **Editing is not choosing.** A provider's default model is written to
  `providers.json` without changing the home's default provider.
- **A saved key must be findable.** Keys are read under the catalog's
  `credential_name`. Saving a key for a custom provider without one writes
  `credential_name` too.
- **Writes in order.** An edit writes the catalog, then the key, then the
  default model. Each write is whole, so a failure leaves the earlier ones and
  not the later ones.
- **Not during a run.** The writes reload the session's provider settings, so
  the client refuses them while the agent runs, and the TUI does not open the
  screen then.
- **Workers.** Saves and probes run in workers, and a failure is shown on the
  screen's status line. A probe that ends after the screen was closed or covered
  opens nothing. The provider being probed cannot be edited until it ends.

## Testing

- `tests/test_provider_admin.py`: listing, edits, refusals, probe and add,
  against a temporary home.
- `tests/test_catalog_edit.py`: the in-place edits.
- `tests/test_session_wire.py`: the round trip over the wire, which edits the
  served home.
- `tests/test_tui_providers_screen.py`: the screens.
- `tests/test_tui_dialog_fit.py`: the screens fit and can be reached by
  keyboard.
