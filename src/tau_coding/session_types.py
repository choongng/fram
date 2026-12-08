"""Plain data a session hands to whoever drives it.

These types hold no session and no provider. They live apart from
`tau_coding.session` so that a frontend, which may run in another process than
the session, can name them without importing the session itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tau_agent.messages import AgentMessage, AssistantMessage
from tau_coding.branding import BRANDING

#: A session setting that `clear_setting` can return to the value the session
#: started with: a launch flag or environment variable, else the model's or
#: Tau's default.
SessionSetting = Literal["auto-compact", "timed-compaction", "keepalive", "reasoning-guard"]

#: Every `SessionSetting`, in the order the settings list shows them.
SESSION_SETTINGS: tuple[SessionSetting, ...] = (
    "auto-compact",
    "timed-compaction",
    "keepalive",
    "reasoning-guard",
)

TREE_RUNNING_MESSAGE = (
    f"{BRANDING.product_name} is still working. Press Escape to interrupt before using /tree."
)


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """A selectable model and the provider that serves it."""

    provider_name: str
    model: str


@dataclass(frozen=True, slots=True)
class ModelSettingsInfo:
    """What the user has saved of a model, and what they may save."""

    #: Whether the model may be added to or removed from the scoped list.
    can_star: bool
    #: Whether a default thinking level may be saved for the model.
    can_set_thinking_default: bool
    #: The saved default thinking level, None when none is saved.
    thinking_default: str | None


@dataclass(frozen=True, slots=True)
class ExtensionChoice:
    """An extension the user can switch off or on, as `/extensions` lists it.

    ``source`` is ``"user"`` for the user's extension directory and
    ``"package"`` for an installed package; ``location`` is the entry file or
    the package's entry point. ``on_by_default`` is False for a package
    extension that loads only once switched on.
    """

    name: str
    source: str
    location: str
    enabled: bool
    on_by_default: bool = True


@dataclass(frozen=True, slots=True)
class ModelSelectionResult:
    """Result of a candidate-first provider/model selection."""

    choice: ModelChoice
    changed: bool


@dataclass(frozen=True, slots=True)
class QueuePromptResult:
    """What ``CodingSession.queue_prompt`` did with a message.

    ``queued``: the running agent has it. ``handled``: an `input` hook
    consumed it, so nothing is left to deliver. ``refused``: the agent is not
    running and the caller still owns the message.

    ``prepared_text`` is set on a refusal that came after the `input` hooks and
    prompt expansion ran. Deliver that text with ``prepared=True`` rather than
    the original, so that neither runs a second time on the same message.
    """

    status: Literal["queued", "handled", "refused"]
    prepared_text: str | None = None


@dataclass(frozen=True, slots=True)
class TerminalCommandResult:
    """Result of an input-bar terminal command."""

    command: str
    output: str
    exit_code: int | None
    ok: bool
    added_to_context: bool


@dataclass(frozen=True, slots=True)
class SessionTreeChoice:
    """One branchable entry in the active session tree."""

    entry_id: str
    label: str
    active: bool = False
    is_tool_call: bool = False
    bookmark_label: str | None = None
    label_timestamp: float | None = None


@dataclass(frozen=True, slots=True)
class SessionTreeBranchResult:
    """Result of moving the active session tree leaf."""

    message: str
    input_prefill: str | None = None


@dataclass(frozen=True, slots=True)
class TerminalCommandRequest:
    """Parsed input-bar terminal command request."""

    command: str
    add_to_context: bool


@dataclass(frozen=True, slots=True)
class PromptPrefix:
    """A character that sends a prompt somewhere other than the model.

    `!` sends it to the shell, and extensions add their own. Typed twice, the
    prefix keeps what runs from the model.
    `runs_during_run` says whether the prompt may be sent while the agent runs,
    and `completes` whether `complete_prompt_prefix` can complete its text.
    """

    prefix: str
    description: str
    runs_during_run: bool = False
    completes: bool = False


TERMINAL_COMMAND_PREFIX = PromptPrefix(
    "!", "Run a shell command in the working directory", runs_during_run=True
)


@dataclass(frozen=True, slots=True)
class PrefixedPrompt:
    """A prompt that starts with a prefix: the text after it, and whether it was
    typed twice, which keeps what runs from the model."""

    prefix: str
    text: str
    private: bool


@dataclass(frozen=True, slots=True)
class PromptPrefixResult:
    """What an extension's prefix did: the messages it added to the
    conversation, and a notice for the person, if any."""

    messages: tuple[AgentMessage, ...] = ()
    notice: str | None = None
    ok: bool = True


@dataclass(frozen=True, slots=True)
class PromptCompletionMatch:
    """One way to complete a prompt: its text, and what it is (``function``,
    ``path``, ``magic``...), or an empty kind."""

    text: str
    kind: str = ""


@dataclass(frozen=True, slots=True)
class PromptCompletion:
    """What a prefix would complete: replace ``text[start:end]`` with one of
    `matches`. Offsets count in the text after the prefix, as it was sent."""

    start: int
    end: int
    matches: tuple[PromptCompletionMatch, ...] = ()


@dataclass(frozen=True, slots=True)
class ManualCompactionResult:
    """Structured result from one manual compaction."""

    summary: str
    first_kept_entry_id: str
    tokens_before: int
    estimated_tokens_after: int
    replaced_entry_count: int


def is_context_overflow_error(message: AssistantMessage) -> bool:
    """Return True when an assistant error looks like a context overflow."""
    text = message.error_message or ""
    normalized = text.lower()
    markers = (
        "context length",
        "context window",
        "context limit",
        "maximum context",
        "max context",
        "input is too long",
        "input length",
        "prompt is too long",
        "too many tokens",
        "token limit",
        "exceeds the limit",
        "exceeded the limit",
        # llama.cpp: "request (N tokens) exceeds the available context size".
        "context size",
    )
    return any(marker in normalized for marker in markers)


_STATED_CONTEXT_SIZE = (
    # llama.cpp: "request (49241 tokens) exceeds the available context size (49152 tokens)".
    re.compile(r"available context size \((\d+) tokens\)"),
    # vLLM and OpenAI: "This model's maximum context length is 32768 tokens".
    re.compile(r"maximum context length is (\d+) tokens"),
)


def stated_context_window(message: AssistantMessage) -> int | None:
    """Return the context window an overflow error states, if it states one."""
    text = message.error_message or ""
    for pattern in _STATED_CONTEXT_SIZE:
        match = pattern.search(text)
        if match is not None and int(match.group(1)) > 0:
            return int(match.group(1))
    return None


def parse_prompt_prefix(
    text: str, prefixes: Sequence[PromptPrefix] = (TERMINAL_COMMAND_PREFIX,)
) -> PrefixedPrompt | None:
    """Read a prompt that starts with one of `prefixes`, or None.

    White space around the prompt is ignored, a doubled prefix is private, and
    a prefix with nothing after it is an ordinary prompt.
    """
    stripped = text.strip()
    for prefix in prefixes:
        mark = prefix.prefix
        if not stripped.startswith(mark):
            continue
        private = stripped.startswith(mark * 2)
        body = stripped[2 * len(mark) if private else len(mark) :].strip()
        if not body:
            return None
        return PrefixedPrompt(prefix=mark, text=body, private=private)
    return None


def parse_terminal_command(text: str) -> TerminalCommandRequest | None:
    """Parse input-bar terminal command syntax."""
    prompt = parse_prompt_prefix(text)
    if prompt is None:
        return None
    return TerminalCommandRequest(command=prompt.text, add_to_context=not prompt.private)
