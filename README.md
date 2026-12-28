<p align="center">
  <img src="fram-banner.svg" alt="Fram — modular coding agent for long tasks and open models. A drawing of the polar ship Fram beset in pack ice." width="100%" />
</p>

<p align="center">
  <strong>A modular, hackable terminal coding agent built for long-running tasks and local models.</strong>
</p>

<p align="center">
  <a href="#install">Install</a>
  ·
  <a href="#quickstart">Quickstart</a>
  ·
  <a href="https://pypi.org/project/fram-agent/">PyPI</a>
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
models. The [tau-subagents](https://github.com/rian-dolphin/tau-subagents)
plugin is included so that sub-agents work out of the box.

Philosophically, given a user directive Fram should continue to execute against
that until successful, avoiding or recovering from faults and obstacles.

Hackability is a primary goal, Fram is written in Python and follows the modular
design approach of Pi/Tau. If you want to extend it with your own memory,
steering, or other integrations it should be easy to do so.

### Model Support

Fram is regularly tested against the following models:

- LFM 3 VL 2B
- Nanbeige 4.2 3B
- Qwen 3.5 4B, 9B
- Qwen 3.6 35B
- Qwen 3.8 Flash Next 125B
- Gemma 4 26B
- DeepSeek 4.1 Flash 1017
- Sonnet 5.5
- Opus 5.5

Qwen Flash Next is the smallest model that is likely to work for long-running
coding tasks, the smaller models are usable for a variety of other automation
applications.

## Install

Fram needs Python 3.12 or newer. Install it as its own tool with
[`uv`](https://docs.astral.sh/uv/):

```bash
uv tool install fram-agent
fram --version
```

Fram bundles Tau's packages, so it replaces `tau` (`tau-ai` before 0.5) in any
environment it is installed into. Installing it as a uv tool keeps it in an
environment of its own.

Upgrade with:

```bash
uv tool upgrade fram-agent
```

(`fram update` is not currently supported, because Tau's updater would install
`tau`. `fram update --models` still refreshes the model catalogs.)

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

## Development

```bash
git clone https://github.com/choongng/fram.git
cd fram
uv sync --dev
uv run pytest
uv run pytest packaging/fram/tests
uv run ruff check .
uv run mypy
```

To build the `fram-agent` wheel:

```bash
cd packaging/fram
uv build --wheel
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for layer boundaries and testing
expectations, and [`dev-notes/fram-packaging.md`](dev-notes/fram-packaging.md)
for the release steps.

## The name

*Fram* is Norwegian for *forward*. It is the name of an [exploration
ship](https://en.wikipedia.org/wiki/Fram_(ship)) engineered to manage crushing
polar ice through careful geometry, rather than trying to fight the forces
directly.

## License

Fram is released under the [MIT License](LICENSE).
