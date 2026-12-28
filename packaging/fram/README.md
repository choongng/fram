<p align="center">
  <img src="https://raw.githubusercontent.com/choongng/fram/main/fram-banner.svg" alt="Fram — modular coding agent for long tasks and open models. A drawing of the polar ship Fram beset in pack ice." width="100%" />
</p>

<p align="center">
  <strong>A modular, hackable terminal coding agent built for long-running tasks and local models.</strong>
</p>

<p align="center">
  <a href="https://github.com/choongng/fram">GitHub</a>
  ·
  <a href="https://twotimespi.dev/">Tau documentation</a>
</p>

---

## What is Fram?

Fram is a coding agent similar to Claude Code, [Pi](https://pi.dev), or
[Tau](https://github.com/huggingface/tau) (on which it is based). It is intended
to perform well out of the box on complex and long-running tasks across a range
of open models, incorporating accumulated lessons about effective context
management, and how to mitigate the failure modes of small and locally hosted
models. Philosophically, given a user directive Fram should continue to execute
against that until successful, avoiding or recovering from any faults it
encounters.

Hackability is a primary goal, Fram is written in Python and structured as a
contributing fork of Tau, maintaining Tau's repo layout and conventions. If you
want to extend it with your own memory, steering, or other integrations it
should be easy to do so.

## Install

Fram needs Python 3.12 or newer. Install it as its own tool with
[`uv`](https://docs.astral.sh/uv/):

```bash
uv tool install fram-agent
fram --version
```

The distribution is `fram-agent` because the shorter name `fram` is taken on
PyPI by an unrelated project. The command is still `fram`, and `fram --version`
names the Tau release it is based on.

Fram bundles Tau's own packages (`tau_ai`, `tau_agent`, `tau_coding`) under
their usual import names, so Tau extensions keep working. Because of that, it
replaces `tau` (`tau-ai` before 0.5) in any environment it is installed into.
Installing it as a uv tool keeps it in an environment of its own.

Upgrade with:

```bash
uv tool upgrade fram-agent
```

(`fram update` is not currently supported, because Tau's updater would install
`tau`. `fram update --models` still refreshes the model catalogs.)

Fram keeps its configuration and sessions in `~/.fram`, and reads project
resources from `.fram/` folders. Set `TAU_HOME` to use another home, including
Tau's `~/.tau`, and `TAU_PROJECT_DIRNAME=.tau` to share Tau's project folders.

Fram before 0.4.10.5 read project resources from `.tau/`. A project's `.tau/`
skills, `SYSTEM.md`, `AGENTS.md`, extensions and subagent settings no longer
load under Fram: rename the folder to `.fram`, or set
`TAU_PROJECT_DIRNAME=.tau`.

## Quickstart

Run Fram from the project you want it to work on:

```bash
cd my-project
fram
```

Connect a model provider the first time with `/login`, choose a model with
`/model`, then type a request and press **Enter**:

```text
explain what this project does
```

One-shot print mode is useful for scripts and quick prompts:

```bash
fram -p "summarize the architecture"
fram --cwd /path/to/project -p "find the CLI entry point"
```

Fram supports the same providers as Tau: OpenAI, Anthropic, OpenAI Codex
subscription auth, OpenRouter, Hugging Face, and custom OpenAI-compatible
endpoints, including local models. See Tau's [providers
guide](https://twotimespi.dev/guides/providers-and-models/).

## Subagents

Fram ships with [tau-subagents](https://github.com/rian-dolphin/tau-subagents),
by Rian Dolphin, and turns it on by default. It gives the model an `agent` tool
that hands a task to a second, scoped session, in the foreground or in the
background, plus `/agents` to watch and steer those runs. The wheel also
installs tau-subagents' `tau-job` command, which runs long shell jobs in the
background.

Set `FRAM_NO_SUBAGENTS=1` to start Fram without it. To try a different version,
load a checkout with `fram -e /path/to/tau-subagents`, which replaces the
bundled copy for that run.

## The name

*Fram* is Norwegian for *forward*. It is the name of an [exploration
ship](https://en.wikipedia.org/wiki/Fram_(ship)) engineered to manage crushing
polar ice through careful geometry, rather than trying to fight the forces
directly.

## License

Fram is released under the [MIT
License](https://github.com/choongng/fram/blob/main/LICENSE).

tau-subagents is copyright Rian Dolphin and is also released under the MIT
License. Its license ships in the wheel as `tau_subagents/LICENSE`.
