# Fram's permanent divergences from Tau

One entry per deliberate, lasting difference between Fram and upstream Tau.
These are not candidates to send upstream. Each entry says what differs, where
it lives, and what an upstream merge must check.

## 1. The `fram-agent` distribution

- **What:** Fram installs as the `fram-agent` distribution and `fram` command,
  alongside upstream's unchanged `tau` packaging.
- **Where:** `packaging/fram/`, and one line in `src/tau_coding/version.py`: Tau
  0.5 looks its version up by the name it has on PyPI, and Fram keeps the two
  apart so that only the lookup changes.
- **Touches Tau at:** `tau_coding.version._DISTRIBUTION_NAME` and
  `tau_coding.__version__`, both set at startup by `fram.cli`. It also defaults
  `TAU_HOME` to `~/.fram` and sets the `TAU_NO_UPDATE_CHECK` variable, and
  intercepts the `--version` and `update` arguments before Tau's CLI sees them.
- **On each upstream merge:** if Tau's version changed, bump
  `packaging/fram/src/fram/__init__.py`. Copy dependency changes, then run
  `uv run pytest packaging/fram/tests`.
- **Details:** `dev-notes/fram-packaging.md`.

## 2. Fram's branding

- **What:** the installed `fram` calls itself Fram in Tau's display text, with
  `►` as its prompt mark and `► fram` as its sidebar logo.
- **Where:** `packaging/fram/src/fram/branding.py`, declared as the wheel's
  `tau_coding.branding` entry point.
- **Touches Tau at:** the branding seam, `src/tau_coding/branding.py`, and the
  display strings across `tau_coding` that read it. Unlike entry 1, the seam
  changes upstream files. It is meant to go upstream, after which only the entry
  point remains Fram's.
- **On each upstream merge:** resolve conflicts in branded strings, then run
  `uv run pytest packaging/fram/tests`; its scan fails on new display text that
  spells out "Tau" (`dev-notes/branding.md` says how to fix it).
- **Details:** `dev-notes/branding.md`, `dev-notes/fram-packaging.md`.

## 3. The Markdown wrap check

- **What:** Markdown prose Fram writes or edits wraps at 80 columns, and CI
  checks it.
- **Where:** `scripts/check_md_wrap.py`, the `markdown-wrap` job in
  `.github/workflows/fram-ci.yml`, and a paragraph at the end of `AGENTS.md`.
- **Touches Tau at:** `AGENTS.md` only. The check compares with the upstream
  commit Fram last merged, so it never asks for upstream's text to be rewrapped.
- **On each upstream merge:** nothing, unless Fram's own paragraphs conflicted;
  run the check after resolving them.
- **Details:** `dev-notes/markdown-wrap.md`.

## 4. Subagents and the extension switch

- **What:** Fram has its own subagents (the bundled tau-subagents) and its own
  `/extensions`. Tau 0.5 added a second version of each, and Fram leaves those
  out: the built-in subagents extension (#834), the switch with its
  `--enable-extension` and `--disable-extension` options, and the RPC commands
  that came with them for listing tools, describing a model's thinking levels
  and suggesting a prompt (#837, #840, #847).
- **Where:** `vendor/tau-subagents/`, `src/tau_coding/extensions/`,
  `src/tau_coding/session.py`, `src/tau_coding/rpc.py`.
- **Touches Tau at:** the files above, plus the 0.5.0 entry in
  `src/tau_coding/data/release-notes/releases.json`. Fram shows those notes
  after an upgrade, so lines about features it does not have are removed.
- **On each upstream merge:** keep Fram's side where a conflict is about these
  features, delete tests that cover only them, and check the new release notes
  for lines that describe them.
- **Why the RPC commands wait:** nothing that drives Fram asks for them yet. The
  first two only read state and can be added when something does. The third
  makes a full-context paid request that would miss Fram's prompt cache as
  written.
