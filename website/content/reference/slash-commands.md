---
title: Slash commands
description: Every in-session slash command in the Tau TUI.
---

Type these inside the interactive [TUI](/guides/tui/). Open the searchable
command palette with **Ctrl+K**. After a command and a space, completion offers
the values it takes, or a hint where there is no fixed list.

In the TUI, a setting's command given no value (`/keepalive`, `/autocompact`,
`/autocompact timed`, `/reasoning-guard`) shows its status and opens the
[settings list](/guides/tui/#the-settings-list) at that setting.

A built-in command checks its arguments against the forms shown here and refuses
any other, so a command shown without arguments refuses one.

| Command | Description |
| --- | --- |
| `/quit` | Exit the session |
| `/settings` | Open every session setting in one list; see [the settings list](/guides/tui/#the-settings-list) |
| `/reasoning-guard [on\|off\|chars]` | Show or set the reasoning guard for this session: the loop cut and the per-turn reasoning budget, in characters. `off` also turns off the cut of tool-call arguments that repeat, which only chat-completions providers have. |
| `/new` | Start a new session |
| `/session` | Show session info and stats (model, cwd, tools, skills, context) |
| `/system` | Show the active system prompt grouped by source without adding it to context or session history |
| `/queue <prompt>` | Send the prompt once the agent finishes, as a follow-up, instead of steering the run now. Text on the lines after `/queue` is part of the prompt. In print mode the prompt is sent at once. |
| `/compact [instructions]` | Summarize and compact the active context |
| `/autocompact [tokens\|percent%\|off]` | Show or set the automatic compaction threshold for this session |
| `/autocompact timed [on\|off]` | Show or set timed compaction: compact before an idle session's prompt cache lapses |
| `/keepalive [on\|off]` | Show or set prompt-cache keepalive for this session, and what will happen while it waits |
| `/export [--format html\|jsonl] [dest]` | Export the current session |
| `/resume [session-id]` | Resume a previous session, or open the picker |
| `/tree` | Branch from an earlier point in the session tree |
| `/name <new name>` | Rename the current session and, in supported terminals, the terminal tab title |
| `/model` | Refresh provider catalogs and open the [Models dialog](/guides/tui/#models-and-starring): choose the active model, star models for the Ctrl+P / Shift+Ctrl+P quick-cycle, and set each model's default thinking level |
| `/model-probe [model]` | Ask a custom provider's server for the current or named model's [context window](/guides/providers-and-models/#context-windows-from-the-server), loading the model if it must, and save it to `~/.tau/catalog.toml`. For a llama.cpp server added in `/local`, its image input and thinking levels too, saved with the server |
| `/tools` | Browse active tools and open their full descriptions |
| `/theme [name]` | Show or set the TUI theme |
| `/login [provider]` | Connect a built-in provider with OAuth or an API key; Anthropic uses `anthropic-subscription` or `anthropic-api` |
| `/providers` | List your providers; edit one, or ask a custom server what it serves and add its models; interactive-only |
| `/local` | Choose and manage a registered local backend; interactive-only. Compatible llama.cpp routers add explicit load/unload, Hugging Face GGUF search, and server-side download actions with confirmation and reconciliation. More llama.cpp servers can be added by name, and removed. |
| `/sidebar` | Toggle the sidebar for this session without changing `tui.json` |
| `/logout [provider]` | Remove saved credentials for a built-in or custom provider |
| `/reload` | Reload local skills, prompts, extensions, and project context |
| `/extensions [on\|off <name>...]` | Switch your own and installed package extensions off or on; the choice holds for later launches, and Tau reloads to apply it. Bare, it opens a checklist in the TUI and prints the list in print mode. |
| `/prompts` | Search loaded prompt templates; press Enter to insert an invocation or Ctrl+E to edit the file |
| `/hotkeys` | Show the keyboard shortcuts |
| `/skills` | Open a searchable picker of loaded skills and insert a selection into the prompt |
| `/skill:<name> [request]` | Expand a loaded skill into your prompt |

> [!NOTE] No `/scoped-models`
> Tau departs from Pi here. Pi edits the models Ctrl+P cycles through with a
> separate `/scoped-models` command and calls them scoped models; Tau stars them
> in the Models dialog (`/model`) and calls them starred. Tau's own
> `scoped_models` key in `~/.tau/providers.json` keeps Pi's word, as do the
> `toggle_scoped_model` and `cycle_scoped_model` session calls. Pi stores its
> list as `enabledModels` in its `settings.json`, so nothing is shared.

`/system` labels contiguous prompt sections with their origin, including Tau's
built-in prompt, `SYSTEM.md` and `APPEND_SYSTEM.md` files, project instruction
files, skills, extension sections, and runtime date/cwd values. In the TUI,
each section uses a separate faint background matching its source-name color.
If the active prompt no longer matches Tau's deterministic composition, Tau conservatively
shows one runtime-composed source instead of guessing.

> [!NOTE] Live HTML exports include the system prompt
> `/export` includes the current system prompt in a collapsed section when it
> creates HTML. Review it before sharing because it may expose project
> instructions or other local context. JSONL exports do not include the prompt.
> Offline `tau export` from stored JSONL cannot recover it and omits the section.
> The HTML export's **Usage** view charts token and cache activity. Its prompt-input
> chart marks compactions, model and thinking-level changes, and branch summaries
> against the next model request so cache changes have session context.

> [!NOTE] `/skill:` is special
> `/skill:<name>` is a *prompt-expansion* path, not a normal command — Tau expands
> the named skill into your prompt and runs it as a turn. Its optional request may
> start on the same line or on following lines. See
> [Skills & prompt templates](/guides/skills-and-prompts/).

Only registered commands are consumed locally. Other slash-prefixed input, including
absolute paths such as `/tmp` or `/Users/me/file.png`, is sent to the model as a normal
prompt.

Related:

- **Thinking mode** is keyboard-driven, not a slash command — see
  [Keyboard shortcuts](/reference/keybindings/) and [Managing context](/guides/context/#thinking-modes).
- **Prompt templates** use slash invocations (for example, `/wt …`). Use `/prompts` to search loaded templates, insert an invocation without submitting it, or edit a selected template with **Ctrl+E**.
