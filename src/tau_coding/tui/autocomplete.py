"""Prompt autocomplete helpers for Tau's Textual TUI."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from tau_coding.command_args import (
    CommandArgs,
    CommandParam,
    enum_values,
    param_usage,
    usage_lines,
)
from tau_coding.commands import CommandRegistry, SlashCommand
from tau_coding.paths import project_dirname
from tau_coding.prompt_templates import PromptTemplate
from tau_coding.skills import Skill

IGNORED_FILE_COMPLETION_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tau",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
    }
)
MAX_FILE_COMPLETIONS = 50


def ignored_completion_dirs() -> frozenset[str]:
    """The folders file completion skips, with the project resource folder."""
    return IGNORED_FILE_COMPLETION_DIRS | {project_dirname()}


@dataclass(frozen=True, slots=True)
class FileEntry:
    """One entry of a directory, with a link taken as what it leads to."""

    name: str
    is_dir: bool


class CompletionFiles(Protocol):
    """The files that completion may offer, named relative to one directory.

    Both methods answer at once from what is already known: completion runs on
    a keypress and must not wait for a filesystem.
    """

    def tree(self) -> Sequence[tuple[str, bool]]:
        """Return every path under the directory, with whether it is a directory.

        Paths are relative, with ``/`` between names, and leave out the folders
        completion skips. A directory comes before what it holds.
        """
        ...

    def children(self, directory: str) -> Sequence[FileEntry] | None:
        """Return a directory's entries, ordered by name without regard to case.

        `directory` is relative to the same directory as `tree`, empty for that
        directory itself, and may climb out of it with ``..``. The answer is
        ``None`` when it is not a directory, or is not known yet.
        """
        ...


class HostFiles:
    """The files under a directory of this machine, read as they are asked for."""

    def __init__(self, cwd: Path) -> None:
        self._cwd = cwd

    def tree(self) -> tuple[tuple[str, bool], ...]:
        return tuple(
            (path.relative_to(self._cwd).as_posix(), path.is_dir())
            for path in _iter_file_reference_paths(self._cwd)
        )

    def children(self, directory: str) -> tuple[FileEntry, ...] | None:
        target = self._cwd / directory if directory else self._cwd
        if not target.is_dir():
            return None
        try:
            entries = sorted(target.iterdir(), key=lambda path: path.name.lower())
        except OSError:
            return None
        return tuple(FileEntry(entry.name, entry.is_dir()) for entry in entries)


@dataclass(frozen=True, slots=True)
class CompletionOption:
    """A possible argument completion value with optional picker metadata."""

    value: str
    description: str | None = None


class CompletionKind(StrEnum):
    """Source of a prompt completion and its Enter-key behavior."""

    COMMAND = "command"
    PROMPT_TEMPLATE = "prompt_template"
    SKILL = "skill"
    ARGUMENT = "argument"
    FILE_REFERENCE = "file_reference"
    SHELL_PATH = "shell_path"
    #: A match from the completer of an extension's prompt prefix.
    PROMPT_PREFIX = "prompt_prefix"


@dataclass(frozen=True, slots=True)
class CompletionItem:
    """One selectable prompt completion."""

    display: str
    replacement: str
    start: int
    end: int
    kind: CompletionKind
    description: str | None = None
    category: str | None = None

    def apply(self, text: str) -> str:
        """Apply this completion to input text."""
        return f"{text[: self.start]}{self.replacement}{text[self.end :]}"

    def cursor_after_apply(self) -> int:
        """Return the cursor offset just after the applied replacement."""
        return self.start + len(self.replacement)


#: Returns the values of a named choice list (`CommandParam.choices`), built
#: only when someone completes a parameter that names it.
ChoiceSource = Callable[[], Sequence[CompletionOption]]


@dataclass(frozen=True, slots=True)
class CompletionState:
    """Current autocomplete state for the prompt input.

    `hint` describes the command argument under the cursor when there is
    nothing to complete, such as a number. It is not an item, so it neither
    takes Up and Down nor changes what Enter does.
    """

    items: tuple[CompletionItem, ...] = ()
    selected_index: int = 0
    hint: str | None = None
    #: Whether the selection was moved with Up or Down since the state was built.
    chosen: bool = False
    #: Whether the word under the caret has text before the caret. When it has
    #: none, an argument item is a suggestion until it is chosen.
    typed: bool = True

    @property
    def selected(self) -> CompletionItem | None:
        """Return the currently selected completion item."""
        if not self.items:
            return None
        return self.items[self.selected_index]

    @property
    def enter_accepts(self) -> bool:
        """Whether Enter accepts the selected item rather than submitting.

        A file reference is accepted with Tab only. An argument offered with
        nothing typed before the caret is a suggestion until it is chosen with
        Up or Down: Enter submits what was typed (`/keepalive ` shows its
        status, and `/keepalive off` with the caret before `off` stays off).
        """
        selected = self.selected
        if selected is None or selected.kind is CompletionKind.FILE_REFERENCE:
            return False
        if selected.kind is CompletionKind.ARGUMENT and not self.typed:
            return self.chosen
        return True

    def select_next(self) -> CompletionState:
        """Return a state with the next item selected."""
        if not self.items:
            return self
        return replace(
            self, selected_index=(self.selected_index + 1) % len(self.items), chosen=True
        )

    def select_previous(self) -> CompletionState:
        """Return a state with the previous item selected."""
        if not self.items:
            return self
        return replace(
            self, selected_index=(self.selected_index - 1) % len(self.items), chosen=True
        )


def build_completion_state(
    text: str,
    *,
    cursor: int | None = None,
    command_registry: CommandRegistry,
    skills: Sequence[Skill],
    prompt_templates: Sequence[PromptTemplate],
    choices: Mapping[str, ChoiceSource] | None = None,
    cwd: Path | None = None,
    files: CompletionFiles | None = None,
) -> CompletionState:
    """Build autocomplete suggestions for the current prompt text.

    A command's arguments complete from its declaration, with the named lists
    its parameters use (models, themes) from `choices`. File and path
    completions come from `files`. A caller with only a directory of this
    machine may pass it as `cwd`, and it is read on the spot.
    """
    cursor = len(text) if cursor is None else max(0, min(cursor, len(text)))
    if files is None and cwd is not None:
        files = HostFiles(cwd)
    if not text.startswith("/") or text.startswith("//"):
        if files is not None:
            shell_completions = _shell_path_completions(text=text, cursor=cursor, files=files)
            if shell_completions is not None:
                return CompletionState(shell_completions)
            return CompletionState(
                _file_reference_completions(text=text, cursor=cursor, files=files)
            )
        return CompletionState()

    token_end = _first_token_end(text)
    token = text[:token_end]
    has_argument_text = token_end < len(text)
    if token.startswith("/skill:"):
        if has_argument_text and _matches_skill_command(token, skills):
            # Skill arguments are prompt text, so @ file references stay available.
            if files is not None:
                return CompletionState(
                    _file_reference_completions(text=text, cursor=cursor, files=files)
                )
            return CompletionState()
        return CompletionState(_skill_completions(token=token, token_end=token_end, skills=skills))

    if ":" in token:
        return CompletionState()

    command = command_registry.get(token.removeprefix("/").lower())
    if has_argument_text and command is not None and command.args is not None:
        if cursor <= token_end:
            return CompletionState()
        return _argument_completions(
            text=text, cursor=cursor, start=token_end, args=command.args, choices=choices or {}
        )

    if has_argument_text and _matches_prompt_template_command(token, prompt_templates):
        if files is not None:
            return CompletionState(
                _file_reference_completions(text=text, cursor=cursor, files=files)
            )
        return CompletionState()

    if has_argument_text and _matches_registered_command(token, command_registry):
        return CompletionState()

    return CompletionState(
        _command_completions(
            token=token,
            token_end=token_end,
            registry=command_registry,
            prompt_templates=prompt_templates,
        )
    )


def _file_reference_completions(
    *, text: str, cursor: int, files: CompletionFiles
) -> tuple[CompletionItem, ...]:
    token = _active_file_reference_token(text, cursor)
    if token is None:
        return ()
    start, end = token
    prefix = text[start + 1 : cursor]
    existing = text[start:end]
    external_completions = _external_file_reference_completions(
        prefix=prefix,
        existing=existing,
        start=start,
        end=end,
        files=files,
    )
    if external_completions is not None:
        return external_completions

    suggestions: list[CompletionItem] = []
    for relative, is_dir in files.tree():
        if prefix.lower() not in relative.lower():
            continue
        display = f"@{relative}{'/' if is_dir else ''}"
        if display == existing:
            continue
        suggestions.append(
            CompletionItem(
                display=display,
                replacement=display,
                start=start,
                end=end,
                kind=CompletionKind.FILE_REFERENCE,
                description="File reference",
            )
        )
        if len(suggestions) >= MAX_FILE_COMPLETIONS:
            break
    return tuple(suggestions)


def _external_file_reference_completions(
    *, prefix: str, existing: str, start: int, end: int, files: CompletionFiles
) -> tuple[CompletionItem, ...] | None:
    if prefix == ".." or prefix.endswith("/.."):
        if files.children(prefix) is None:
            return ()
        display = f"@{prefix}/"
        if display == existing:
            return ()
        return (
            CompletionItem(
                display=display,
                replacement=display,
                start=start,
                end=end,
                kind=CompletionKind.FILE_REFERENCE,
                description="File reference",
            ),
        )

    if not prefix.startswith("../"):
        return None

    parent_text, name_prefix = prefix.rsplit("/", 1)
    if any(part in ignored_completion_dirs() for part in Path(parent_text).parts):
        return ()
    children = files.children(parent_text)
    if children is None:
        return ()

    suggestions: list[CompletionItem] = []
    for child in children:
        if child.name in ignored_completion_dirs():
            continue
        if not child.name.lower().startswith(name_prefix.lower()):
            continue
        display = f"@{parent_text}/{child.name}{'/' if child.is_dir else ''}"
        if display == existing:
            continue
        suggestions.append(
            CompletionItem(
                display=display,
                replacement=display,
                start=start,
                end=end,
                kind=CompletionKind.FILE_REFERENCE,
                description="File reference",
            )
        )
        if len(suggestions) >= MAX_FILE_COMPLETIONS:
            break
    return tuple(suggestions)


def _active_file_reference_token(text: str, cursor: int) -> tuple[int, int] | None:
    token_start = max(text.rfind(" ", 0, cursor), text.rfind("\n", 0, cursor)) + 1
    at_index = text.rfind("@", token_start, cursor)
    if at_index == -1:
        return None
    end = cursor
    while end < len(text) and not text[end].isspace():
        end += 1
    return at_index, end


def _iter_file_reference_paths(cwd: Path) -> tuple[Path, ...]:
    if not cwd.exists() or not cwd.is_dir():
        return ()
    paths: list[Path] = []
    stack = [cwd]
    while stack:
        directory = stack.pop()
        try:
            children = sorted(directory.iterdir(), key=lambda path: path.name.lower())
        except OSError:
            continue
        for child in children:
            if _is_ignored_file_completion_path(child, cwd=cwd):
                continue
            paths.append(child)
            if child.is_dir():
                stack.append(child)
    return tuple(paths)


def _is_ignored_file_completion_path(path: Path, *, cwd: Path) -> bool:
    try:
        relative_parts = path.relative_to(cwd).parts
    except ValueError:
        return True
    return any(part in ignored_completion_dirs() for part in relative_parts)


def _shell_path_completions(
    *, text: str, cursor: int, files: CompletionFiles
) -> tuple[CompletionItem, ...] | None:
    prefix_span = _shell_command_prefix_span(text)
    if prefix_span is None:
        return None
    if cursor < prefix_span[1]:
        return ()

    start, end = _active_shell_path_token(text=text, cursor=cursor, command_start=prefix_span[1])
    token = text[start:cursor]
    if not token:
        return ()

    shell_path = _parse_shell_path_token(token)
    if shell_path is None:
        return ()
    parent_text, name_prefix, replacement_prefix = shell_path

    ignored = ignored_completion_dirs()
    if any(part in ignored for part in parent_text.split("/")):
        return ()
    children = files.children(parent_text)
    if children is None:
        return ()

    suggestions: list[CompletionItem] = []
    for child in children:
        if child.name in ignored:
            continue
        if not child.name.lower().startswith(name_prefix.lower()):
            continue
        relative = f"{parent_text}/{child.name}" if parent_text else child.name
        replacement = f"{replacement_prefix}{relative}{'/' if child.is_dir else ''}"
        if replacement == text[start:end]:
            continue
        suggestions.append(
            CompletionItem(
                display=replacement,
                replacement=replacement,
                start=start,
                end=end,
                kind=CompletionKind.SHELL_PATH,
                description="Directory" if child.is_dir else "File",
            )
        )
        if len(suggestions) >= MAX_FILE_COMPLETIONS:
            break
    return tuple(suggestions)


def _shell_command_prefix_span(text: str) -> tuple[int, int] | None:
    leading_whitespace = len(text) - len(text.lstrip())
    stripped = text[leading_whitespace:]
    if stripped.startswith("!!"):
        return (leading_whitespace, leading_whitespace + 2)
    if stripped.startswith("!"):
        return (leading_whitespace, leading_whitespace + 1)
    return None


def _active_shell_path_token(*, text: str, cursor: int, command_start: int) -> tuple[int, int]:
    token_start = command_start
    escaped = False
    for index in range(cursor - 1, command_start - 1, -1):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char.isspace():
            token_start = index + 1
            break
    return token_start, _shell_token_end(text, cursor)


def _shell_token_end(text: str, cursor: int) -> int:
    index = cursor
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char.isspace():
            return index
        index += 1
    return len(text)


def _parse_shell_path_token(token: str) -> tuple[str, str, str] | None:
    replacement_prefix = ""
    path_text = token
    if path_text.startswith("./"):
        replacement_prefix = "./"
        path_text = path_text[2:]
    if path_text.startswith(("/", "~")):
        return None
    if any(char in path_text for char in "\"'`$*?[{"):
        return None

    parent_text, separator, name_prefix = path_text.rpartition("/")
    if separator and not parent_text:
        return None

    parent_parts = parent_text.split("/") if parent_text else []
    if any(part in {"", ".", ".."} for part in parent_parts):
        return None
    return parent_text, name_prefix, replacement_prefix


def _matches_skill_command(token: str, skills: Sequence[Skill]) -> bool:
    command_name = token.removeprefix("/skill:").lower()
    return any(skill.name.lower() == command_name for skill in skills)


def _matches_prompt_template_command(
    token: str, prompt_templates: Sequence[PromptTemplate]
) -> bool:
    command_name = token.removeprefix("/").lower()
    return any(template.name.lower() == command_name for template in prompt_templates)


def _matches_registered_command(token: str, registry: CommandRegistry) -> bool:
    command_name = token.removeprefix("/").lower()
    return registry.get(command_name) is not None


def _command_completions(
    *,
    token: str,
    token_end: int,
    registry: CommandRegistry,
    prompt_templates: Sequence[PromptTemplate],
) -> tuple[CompletionItem, ...]:
    prefix = token.removeprefix("/").lower()
    command_suggestions: list[CompletionItem] = []
    for command in registry.list_commands():
        command_suggestions.extend(
            _command_alias_completions(command, prefix=prefix, token_end=token_end)
        )
    prompt_suggestions = [
        CompletionItem(
            display=f"/{template.name}",
            replacement=f"/{template.name}",
            start=0,
            end=token_end,
            kind=CompletionKind.PROMPT_TEMPLATE,
            description=template.description or "Prompt template",
            category="Custom prompts",
        )
        for template in prompt_templates
        if template.name.lower().startswith(prefix)
    ]
    return (
        *sorted(command_suggestions, key=lambda item: _command_completion_sort_key(item, prefix)),
        *sorted(prompt_suggestions, key=lambda item: _command_completion_sort_key(item, prefix)),
    )


def _command_completion_sort_key(item: CompletionItem, prefix: str) -> tuple[int, str]:
    if not prefix:
        return (0, item.display)
    display_name = item.display.removeprefix("/").removesuffix(":").lower()
    direct_match_rank = 0 if display_name.startswith(prefix) else 1
    return (direct_match_rank, item.display)


def _command_alias_completions(
    command: SlashCommand, *, prefix: str, token_end: int
) -> list[CompletionItem]:
    names = (
        (command.name,) if not prefix else (command.name, *command.aliases, *command.search_terms)
    )
    suggestions: list[CompletionItem] = []
    seen: set[str] = set()
    for name in names:
        if not name.startswith(prefix):
            continue
        replacement_name = name if name in (command.name, *command.aliases) else command.name
        display = f"/{replacement_name}{_usage_tail(command)}"
        replacement = f"/{replacement_name}"
        if command.name == "skill" and replacement_name == command.name:
            display = "/skill:"
            replacement = "/skill:"
        if display in seen:
            continue
        seen.add(display)
        suggestions.append(
            CompletionItem(
                display=display,
                replacement=replacement,
                start=0,
                end=token_end,
                kind=CompletionKind.COMMAND,
                description=command.description,
                category="Commands",
            )
        )
    return suggestions


def _usage_tail(command: SlashCommand) -> str:
    """What follows the name in the command list: its arguments, in brief.

    The first usage line's arguments, with `…` when subcommands add more:
    `/autocompact [tokens|percent%|off] …`, `/extensions on|off …`.
    """
    if command.args is None:
        return ""
    words = usage_lines(command.name, command.args)[0].split()[1:]
    if command.args.subcommands:
        if not words:
            words.append("|".join(command.args.subcommands))
        words.append("…")
    return "".join(f" {word}" for word in words)


def _skill_completions(
    *, token: str, token_end: int, skills: Sequence[Skill]
) -> tuple[CompletionItem, ...]:
    prefix = token.removeprefix("/skill:").lower()
    suggestions = [
        CompletionItem(
            display=f"/skill:{skill.name}",
            replacement=f"/skill:{skill.name}",
            start=0,
            end=token_end,
            kind=CompletionKind.SKILL,
            description=skill.description,
        )
        for skill in sorted(skills, key=lambda item: item.name)
        if skill.name.lower().startswith(prefix)
    ]
    return tuple(suggestions)


def _argument_completions(
    *,
    text: str,
    cursor: int,
    start: int,
    args: CommandArgs,
    choices: Mapping[str, ChoiceSource],
) -> CompletionState:
    """Complete the argument word under the cursor, by the command's declaration.

    The words before it are walked the way `parse_args` reads them, to find
    which subcommand, option or parameter the word belongs to.
    """
    words = _words(text, start)
    # The word the caret is in or touches, from its start to its end: Tab
    # replaces all of it, and the text before the caret is the prefix.
    current = next((word for word in words if word[1] <= cursor <= word[2]), None)
    before = [word for word in words if word[2] < cursor and word is not current]
    word_start, word_end = (current[1], current[2]) if current else (cursor, cursor)
    word = text[word_start:word_end]
    prefix = text[word_start:cursor].lower()

    declaration = args
    params = list(args.params)
    taken = 0
    given: list[str] = []
    option: CommandParam | None = None
    for index, (prior, _, _) in enumerate(before):
        is_option = prior.startswith("-") and len(prior) > 1 and bool(declaration.options)
        if option is not None:
            if is_option:
                return CompletionState()  # `--format --format`: parse_args refuses it
            option = None
            continue
        if index == taken and declaration.subcommands:
            sub = _subcommand(declaration, prior)
            if sub is not None:
                declaration = sub
                params = list(sub.params)
                taken = index + 1
                continue
        if is_option:
            name, has_value, _ = prior.partition("=")
            found = _option(declaration, name[2:]) if name.startswith("--") else None
            if found is None:
                return CompletionState()  # an unknown option: parse_args refuses it
            if not has_value:
                option = found
            continue
        if not params:
            return CompletionState()
        if params[0].rest:
            # Free text after its first word: nothing to complete or hint.
            return CompletionState()
        if params[0].many:
            given.append(prior.lower())
        else:
            params.pop(0)

    options: list[CompletionOption] = []
    hint_param: CommandParam | None
    inline = (
        _option(declaration, word[2 : word.index("=")])
        if word.startswith("--") and "=" in word and declaration.options
        else None
    )
    if option is not None:
        hint_param = option
        options.extend(_param_options(option, choices))
    elif inline is not None and cursor > word_start + word.index("="):
        # `--format=h`: complete the value after the `=`.
        word_start += word.index("=") + 1
        prefix = text[word_start:cursor].lower()
        hint_param = inline
        options.extend(_param_options(inline, choices))
    elif word.startswith("-") and declaration.options:
        if "=" in word:
            # The caret is in the name of `--format=html`: keep the value.
            word_end = word_start + word.index("=")
        hint_param = None
        options.extend(
            CompletionOption(f"--{opt.name}", opt.description or param_usage(opt))
            for opt in declaration.options
        )
    else:
        if len(before) == taken and declaration.subcommands:
            options.extend(
                CompletionOption(name, " ".join(usage_lines(name, sub)[0].split()[1:]) or None)
                for name, sub in declaration.subcommands.items()
            )
        hint_param = params[0] if params else None
        if hint_param is not None:
            options.extend(
                entry
                for entry in _param_options(hint_param, choices)
                if entry.value.lower() not in given
            )

    items = tuple(
        CompletionItem(
            display=entry.value,
            replacement=entry.value,
            start=word_start,
            end=word_end,
            kind=CompletionKind.ARGUMENT,
            description=entry.description,
        )
        for entry in options
        if entry.value.lower().startswith(prefix)
    )
    if len(items) == 1 and items[0].replacement.casefold() == text[word_start:word_end].casefold():
        # The word is already the one value that fits: nothing to complete.
        return CompletionState()
    if items or hint_param is None:
        # Nothing typed before the caret (or a lone `-`, which `parse_args`
        # reads as a value): the items are suggestions Enter does not take.
        return CompletionState(items, typed=bool(prefix) and prefix != "-")
    hint = param_usage(hint_param)
    if hint_param.description:
        hint = f"{hint}  {hint_param.description}"
    return CompletionState(hint=hint)


def _words(text: str, start: int) -> list[tuple[str, int, int]]:
    """The words of `text` from `start`, each with its start and end offsets."""
    words: list[tuple[str, int, int]] = []
    index = start
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        end = index
        while end < len(text) and not text[end].isspace():
            end += 1
        words.append((text[index:end], index, end))
        index = end
    return words


def _subcommand(args: CommandArgs, word: str) -> CommandArgs | None:
    for name, declaration in args.subcommands.items():
        if name.lower() == word.lower():
            return declaration
    return None


def _option(args: CommandArgs, name: str) -> CommandParam | None:
    return next((option for option in args.options if option.name.lower() == name.lower()), None)


def _param_options(
    param: CommandParam, choices: Mapping[str, ChoiceSource]
) -> list[CompletionOption]:
    description = param.description or None
    options = [CompletionOption(value, description) for value in enum_values(param.schema)]
    source = choices.get(param.choices) if param.choices else None
    if source is not None:
        options.extend(source())
    return options


def _first_token_end(text: str) -> int:
    separator = text.find(" ")
    return len(text) if separator == -1 else separator
