# Switching extensions off and on

## What was added

`/extensions` switches extensions off or on, and the choice lasts past the
current launch. Bare, it opens a checklist in the TUI (`ExtensionsScreen`) and
prints a list in print mode. `/extensions off a on b` makes changes by name.
After a change the session reloads, so the change takes effect at once.

## Why

Before this, the only ways to stop an extension were `--no-extensions`, which
drops every extension including the sub-agent package, or moving the file out of
`~/.fram/extensions/` and running `/reload`. Neither is a switch you can flip
back.

## How it works

- `tau_coding/extension_settings.py` reads and writes
  `<home>/extension-settings.json`, as `{"disabled": [...]}`, with an
  `"enabled": [...]` list once an optional extension is switched on. Reads are
  tolerant: a missing or malformed file switches nothing. Writes are atomic.
- A package can declare an extension in `tau_coding.optional_extensions` instead
  of `tau_coding.extensions`. It is installed but off by default
  (`DiscoveredExtension.on_by_default` is False), and loads only when its name
  is in `enabled`. It suits an extension that needs something installed before
  it works, such as `ipython`, whose kernel needs a Python with IPython. A name
  in `disabled` wins over one in `enabled`.
- Discovery leaves out an entry whose name is in that list, but only for the
  `user` and `package` sources (`SWITCHABLE_EXTENSION_SOURCES`), and before the
  entry claims its name, so a same-named extension from another source still
  loads. An explicit `-e` path always loads, built-ins always load, and project
  extensions stay under project trust.
- `CodingSession.extension_choices` lists what can be switched. It is found by
  discovery when first asked for and kept until a reload or a switch.
  `set_extensions_enabled` updates the file, writing only a choice that differs
  from the extension's default. It refuses during a run and refuses names it
  does not offer, except that a name the file lists can be switched back, so one
  no longer installed can still be taken off its list.
- The list reaches the TUI as the snapshot field `available_extensions`. The
  screen sends one `/extensions off ... on ...` command for everything that
  changed, then reloads once.

## How it maps to Pi

In Pi, the extension directory is what decides what loads. This keeps the
directory as the record of what is installed and adds one small settings file,
in `tau_coding` rather than the agent harness, for what is switched off.

## How to test it

- `uv run pytest tests/test_extensions.py -k switch`
- `uv run pytest tests/test_package_extensions.py -k optional`
- `uv run pytest tests/test_commands.py -k extensions`
- `uv run pytest tests/test_tui_app.py -k extensions_screen`
- By hand: run `/extensions` in the TUI, switch one off, press Escape, and check
  that `/session` no longer lists it, then restart and check it is still off.
