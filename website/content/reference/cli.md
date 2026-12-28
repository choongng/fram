---
title: CLI reference
description: Every Tau command-line command and flag.
---

The `tau` command launches the interactive TUI by default; subcommands and flags
cover everything else.

```text
tau [OPTIONS] [PROMPT] [COMMAND] [ARGS]
```

- With no arguments, `tau` opens the interactive [TUI](/guides/tui/).
- A positional `PROMPT` opens the TUI and submits it as the first turn.
- `/local` is available in the TUI for registered local backends; print mode reports that setup is interactive-only.
- `-p/--print` (or `--mode`) runs that same positional prompt in [print mode](/guides/print-mode/) instead of the TUI.
- Put flags before the prompt — Tau treats everything after the last recognized flag as prompt text, including tokens that look like flags. The exact two-argument form `tau WORD --help` is a help-discovery exception, described below.

Interactive startup requires both stdin and stdout to be terminals. Redirected
input or output, including `/dev/null` and exhausted pipes, produces an actionable
error before Tau prepares a session or starts the TUI. Use `--print` or
`--mode text|json|transcript` for scripts and pipelines, or `--mode rpc` for JSONL
RPC. Help and utility commands do not require a terminal.

`tau --help` displays CLI help. The exact two-argument form `tau WORD --help`
(such as `tau sessions --help` or `tau skills --help`) displays the same general
help, not command-specific help. Unsupported words do not create subcommands:
there is no `tau skills` CLI command. To submit those tokens as a literal prompt,
quote them (`tau "skills --help"`) or use `tau -- skills --help`. Longer prompts
and prompts following print-mode flags keep their literal help tokens.

On TUI and text print-mode startup, Tau may show a non-blocking notice when a
newer release of its PyPI package is available. Starting with 0.5.0, that package
is `tau` (see [Moving from tau-ai](/quickstart/#moving-from-tau-ai)).
In the TUI, a cached result is the
first transcript item and appears in bright yellow; when the daily check is due,
it runs in the background after the TUI opens and the notice is added once PyPI
answers. Run `tau update` to upgrade. Disable
the check with `TAU_NO_UPDATE_CHECK=1`; utility commands such as `tau --version`,
`tau update`, `tau sessions`, and `tau export` do not run it. After an upgrade,
the TUI also adds a one-time release-notes message to the transcript with the new
features and fixes.

## Commands

| Command | What it does |
| --- | --- |
| `tau` | Open the interactive TUI |
| `tau "<prompt>"` | Open the TUI with an initial prompt |
| `tau update` | Upgrade Tau with the installer that owns its environment. Windows uv-tool updates are handed off and begin after Tau exits; follow the printed log path for the final result. |
| `tau update --models` | Force-refresh models.dev catalogs and cache them in `~/.tau/models-store.json` without upgrading Tau. |
| `tau install <source> [--force]` | Install a trusted local or Git extension under `~/.tau/extensions/`; `--force` replaces an existing install. |
| `tau sessions` | List indexed sessions (id, title, model, cwd) |
| `tau export <ref> [dest] [--format html\|jsonl]` | Export a session id or JSONL path (HTML default) |
| `tau --export <ref> [dest]` | Same as `tau export`, as a top-level flag |
| `tau providers` | List configured providers and how each authenticates |
| `tau serve [--socket PATH] [--token-file PATH] [--linger SECONDS] [--detached-dialogs wait\|cancel]` | Serve one session on a Unix socket, for clients that attach and detach; see the [RPC protocol](/reference/rpc/#tau-serve-a-session-behind-a-socket) |
| `tau attach --socket PATH [--token-file PATH]` | Open the TUI on a session that `tau serve` keeps; see [attaching the TUI](/reference/rpc/#attaching-the-tui) |
| `tau [setup options] setup` | Create/update an OpenAI-compatible provider |
| `tau probe [--provider P] [--model M]` | Send three short capped requests to a model and store its measured profile (decode and prefill speed, characters per token, whether `max_tokens` is honoured) in `~/.tau/model-profiles.json` |
| `tau profile show [--provider P] [--model M] [--json]` | Print stored model profiles; `--json` prints the machine-readable document described below |

## Options

| Flag | Description |
| --- | --- |
| `-p, --print` | Run the positional prompt in non-interactive print mode |
| `-m, --model TEXT` | Model to request from the provider |
| `--provider TEXT` | Configured provider name to use |
| `-t, --thinking LEVEL` | Initial [thinking level](/guides/context/#thinking-modes) for this run (`default`, or `off`…`max`); overrides remembered defaults without persisting, errors if the model doesn't support it |
| `--max-turns N` | Print mode: turn budget for the run. The model is warned two turns before it, then gets one last reply for a final report, and any tool call in it is not run |
| `--reasoning-guard VALUE` | Start with the reasoning guard `on`, `off`, or set to a per-turn budget in characters. `off` also turns off the cut of tool-call arguments that repeat, which only chat-completions providers have. Same as `TAU_REASONING_GUARD`. |
| `--cwd PATH` | Working directory for the built-in tools |
| `--workspace [in-process\|local-process\|sandbox]` | Where the workspace and its tools run: in Tau's process, in a `tau-exec` process of their own, or in a [sandbox](/guides/sandbox/) under gVisor. Defaults to the `workspacePlacement` [setting](/reference/configuration/#workspace-placement) |
| `--mode [text\|json\|transcript\|rpc]` | Select headless output; `rpc` starts the JSONL subprocess protocol |
| `--session TEXT` | Resume a session id in the TUI or print mode |
| `--new-session` | Start a new session instead of resuming the default |
| `--session-id TEXT` | Set the exact id for a newly created print-mode session; errors if it already exists |
| `--system-prompt TEXT_OR_PATH` | Replace Tau's default system-prompt base with literal text or an existing UTF-8 file |
| `--append-system-prompt TEXT_OR_PATH` | Append literal text or an existing UTF-8 file (repeatable) |
| `--auto-compact-threshold INT` | Auto-compact above this rough token estimate |
| `--cache-keepalive / --no-cache-keepalive` | Keep an idle session's 1-hour prompt cache warm. Default: the model's catalog setting. Not in print mode. Same as `TAU_CACHE_KEEPALIVE=on\|off`. |
| `--timed-compact / --no-timed-compact` | Compact an idle session before its prompt cache lapses. Default: the model's catalog setting. Not in print mode. Same as `TAU_TIMED_COMPACT=on\|off`. |
| `-e, --extension PATH` | Load an [extension](/guides/extensions/) file or directory (repeatable) |
| `--no-extensions` | Disable extension directory and installed package discovery (explicit `-e` paths still load) |
| `--project-extensions` | Also load trusted `<project>/.tau/extensions`; project trust and this code opt-in are both required |
| `-a, --approve` | Trust protected project inputs for this invocation only |
| `-na, --no-approve` | Decline protected project inputs for this invocation only |
| `-v, --version` | Print the version and exit |

`tau install` accepts local Python files, local package directories, Pi-style
`git:github.com/owner/repository[@ref]` sources, and normal HTTP/SSH Git URLs.
See [Extensions](/guides/extensions/#install-an-extension)
for package-layout, dependency, and security details.

`--approve` and `--no-approve` are mutually exclusive and never write the
trust store. See [Project trust](/guides/project-trust/)
for interactive scopes, headless defaults, protected resources, and the
non-sandbox boundary.

### System prompt input

`--system-prompt` replaces Tau's default base prompt. Repeat
`--append-system-prompt` to add sections in command-line order; Tau separates each
resolved value with exactly one blank line. Put these flags before the positional
prompt, like other recognized options:

```bash
tau --system-prompt "You are a focused reviewer." \
  --append-system-prompt ./team-rules.md \
  --append-system-prompt "Report risky changes first." \
  -p "review this repository"
```

For either option, Tau reads the value as a UTF-8 file when that path exists.
Otherwise it uses the value verbatim, so a nonexistent path is literal prompt
text. Existing directories, unreadable files, and invalid UTF-8 files stop
startup with an error naming the option and path. `~` is expanded when checking
for a file.

A custom base still receives appended text, discovered project instructions,
eligible skills when the `read` tool is enabled, the current date, and the
working directory. The options apply to print mode and interactive startup;
when used with `--session`, they configure the resumed session's next provider
request. They are startup controls and are not stored in session history, so
pass them again on a later resume when needed.

Tau also discovers `SYSTEM.md` and `APPEND_SYSTEM.md` under the project or user
`.tau` directory. A CLI replacement wins over trusted project and user
`SYSTEM.md` files. Append content is cumulative: user `APPEND_SYSTEM.md`, then
trusted project `APPEND_SYSTEM.md`, then repeated CLI values. Use `/reload` after
changing a file. These are Tau-specific configuration files, not `.agents`
resources. See
[Configuration & files](/reference/configuration/#system-prompt-files)
for paths, precedence, diagnostics, and the project-resource security warning.

### Resume in print mode

Use `--print` and `--session` together to append a non-interactive follow-up to
an existing conversation. Tau loads the session's saved working directory,
provider, model, and conversation history:

```bash
tau --print --session <session-id> "Follow-up message"
```

Explicit `--provider`, `--model`, and system-prompt options override the saved
startup choices for this invocation. After configuring a local backend in the
TUI, pass its provider and exact discovered model explicitly in print mode:

```bash
tau --provider llama.cpp --model <model-id> --print "summarize this project"
```

Tau does not run `/local` setup or select a model implicitly headlessly. An
endpoint-keyed safe snapshot can let an explicit local startup continue while
llama.cpp is temporarily down; a first-time explicit model still needs discovery.
`--session` cannot be combined with
`--new-session` or `--session-id`. An unknown session id exits with an error.

`--resume`, `--prompt`, `-o/--output`, and `-x` are removed; each now exits
with an error naming its replacement (`--session`, `--print`, `--mode`, and
`-e/--extension`, respectively).

### Provider setup options

Tau's setup mode registers an OpenAI-compatible provider. Put these flags before the final `setup` argument:

| Flag | Default | Description |
| --- | --- | --- |
| `--provider TEXT` | `openai` | Provider name to create/update |
| `--model TEXT` | default model | Default model for the provider |
| `--base-url TEXT` | OpenAI URL | OpenAI-compatible base URL |
| `--api-key-env TEXT` | `OPENAI_API_KEY` | Env var holding the API key |
| `--timeout-seconds FLOAT` | `60.0` | HTTP timeout; also the shortest wait before a silent stream counts as stalled |
| `--max-retries INT` | `4` | Retry count for transient failures |
| `--max-retry-delay-seconds FLOAT` | `1.0` | Delay between retries |
| `--set-default / --no-set-default` | set-default | Make this the default provider |

Example:

```bash
tau --provider local \
  --base-url http://localhost:11434/v1 \
  --api-key-env LOCAL_API_KEY \
  --model qwen \
  setup
```

### Model profiles

Tau keeps a profile for each provider, endpoint (base URL), and model it talks
to. The profile is updated after every response that reports usage. It holds:

- decode tokens/s, split by prompt size (`lt_8k`, `8k_32k`, `ge_32k`)
- uncached prefill tokens/s
- characters per token, for thinking, for visible output, and combined
- the limits seen
- whether the server honours `max_tokens`
- how many prompt tokens the server had cached, and how many it read anew

Each speed and ratio is a token-weighted moving average, stored with its sample
count and last update time. The prompt cache counts are running totals.
`cold_requests` counts requests that read at least 128 prompt tokens and had
fewer than 128 cached. A session's first request is one. Many more than one per
session means something changes the start of the prompt between requests, or the
server evicts its cache. Hosted APIs cache nothing below a minimum prompt size
(often 1,024 tokens), so short requests there count as cold too. A server that
reports no cache reads at all shows as "no cache reads reported". `tau probe`
requests are not counted.

`tau probe` gives a new model a starting estimate, usually in under a minute.
Other programs can read the profiles with `tau profile show --json`:

```json
{
  "version": 1,
  "profiles": [
    {
      "provider": "local",
      "endpoint": "http://localhost:8080/v1",
      "model": "my-model",
      "decode_tokens_per_second": {
        "lt_8k": {"value": 31.2, "samples": 14, "weight": 4200.0, "updated_at_ms": 1761300000000},
        "8k_32k": null,
        "ge_32k": null
      },
      "prefill_tokens_per_second": {"value": 310.0, "samples": 9, "weight": 15400.0, "updated_at_ms": 1761300000000},
      "chars_per_token": {"thinking": null, "output": null, "combined": {"value": 2.7, "samples": 20, "weight": 9800.0, "updated_at_ms": 1761300000000}},
      "prompt_cache": {"requests": 20, "cached_tokens": 410000, "uncached_tokens": 36000, "cold_requests": 1},
      "limits": {"context_window": 131072, "max_output_tokens": 16384, "largest_output_tokens": 15980},
      "request_parameters": {"max_tokens_honoured": true},
      "updated_at_ms": 1761300000000
    }
  ]
}
```

A value with no samples yet is `null`. `weight` is the number of tokens behind a
value: until it reaches about 10,000, the value is a plain token-weighted mean,
so the first few replies cannot fix it. Timestamps are Unix milliseconds.

See also: [RPC protocol](/reference/rpc/), [Slash commands](/reference/slash-commands/) (in-session), and
[Keyboard shortcuts](/reference/keybindings/).
