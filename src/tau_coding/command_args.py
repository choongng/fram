"""Declared slash-command arguments: parsing, usage lines and completion.

A command declares its arguments as a `CommandArgs`. Each parameter's values
are described by a JSON Schema, in the subset `tau_agent.tool_arguments`
checks tool calls with, so the same checker and the same error wording serve
both. The declaration is plain data, so it crosses the wire with the rest of
the command registry, and a frontend in another process can parse and complete
without asking the session.

See `dev-notes/design/settings-and-command-args.md`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from tau_agent.tool_arguments import describe_schema, value_problems
from tau_agent.types import JSONValue

STRING: Mapping[str, JSONValue] = MappingProxyType({"type": "string"})
ON_OFF: Mapping[str, JSONValue] = MappingProxyType({"enum": ["on", "off"]})
_INTEGER = re.compile(r"-?[0-9]+")
_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")


class CommandArgsError(ValueError):
    """The words given to a command do not fit its declaration."""


@dataclass(frozen=True, slots=True)
class CommandParam:
    """One argument of a slash command, or one `--option`."""

    name: str
    schema: Mapping[str, JSONValue] = field(default_factory=lambda: dict(STRING))
    required: bool = False
    #: Takes the rest of the line as one string, spaces and all.
    rest: bool = False
    #: Takes every word left, as a list.
    many: bool = False
    #: Names a list of values only the frontend knows (models, themes). It is
    #: offered for completion; whether a value is valid stays the handler's call.
    choices: str | None = None
    description: str = ""

    @property
    def label(self) -> str:
        """How this parameter's values read in a usage line."""
        if any(key in self.schema for key in ("title", "enum", "anyOf")):
            return describe_schema(self.schema)
        return self.name


@dataclass(frozen=True, slots=True)
class CommandArgs:
    """What a slash command accepts after its name."""

    params: tuple[CommandParam, ...] = ()
    options: tuple[CommandParam, ...] = ()
    #: Words that select a different declaration for the rest of the line.
    subcommands: Mapping[str, CommandArgs] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedArgs:
    """A command's arguments, as values keyed by parameter name."""

    values: Mapping[str, JSONValue] = field(default_factory=dict)
    subcommand: str | None = None


def parse_args(args: CommandArgs, text: str) -> ParsedArgs:
    """Read `text`, the words after a command's name, by `args`.

    Raises `CommandArgsError` naming the first problem.
    """
    words = text.split()
    if words and args.subcommands:
        sub = _subcommand(args, words[0])
        if sub is not None:
            name, declaration = sub
            rest = text.strip()[len(words[0]) :]
            parsed = parse_args(declaration, rest)
            return ParsedArgs(parsed.values, name)
    return ParsedArgs(_parse_words(args, text))


def usage_lines(command: str, args: CommandArgs) -> tuple[str, ...]:
    """The usage lines of `/command`: its own, then one per subcommand."""
    lines = [_usage(f"/{command}", args)]
    for name, declaration in args.subcommands.items():
        lines.extend(usage_lines(f"{command} {name}", declaration))
    return tuple(lines)


def param_usage(param: CommandParam) -> str:
    """One parameter as a usage line shows it: `<x>`, `[x]` or `[x...]`."""
    text = f"{param.label}..." if param.many else param.label
    return f"<{text}>" if param.required else f"[{text}]"


def format_usage(lines: Sequence[str]) -> str:
    """`Usage:` and the lines under it, aligned."""
    if not lines:
        return ""
    first, *others = lines
    pad = " " * len("Usage: ")
    return "\n".join([f"Usage: {first}", *(f"{pad}{line}" for line in others)])


def enum_values(schema: Mapping[str, JSONValue]) -> tuple[str, ...]:
    """The fixed words `schema` accepts: its `enum`, and those of its `anyOf`."""
    values: list[str] = []
    enum = schema.get("enum")
    if isinstance(enum, list):
        values.extend(option for option in enum if isinstance(option, str))
    branches = schema.get("anyOf")
    if isinstance(branches, list):
        for branch in branches:
            if isinstance(branch, Mapping):
                values.extend(enum_values(branch))
    return tuple(dict.fromkeys(values))


def word_value(schema: Mapping[str, JSONValue], word: str) -> JSONValue:
    """The JSON value a typed `word` stands for under `schema`.

    An enum value matches without regard to case; an integer or number schema
    reads the word as one when it is written in ASCII digits (`12`, `-3`,
    `1.5`, not `+5` or `4_000`); anything else is the word itself. Within
    `anyOf`, the first branch the word fits wins, else the first that reads it
    as something other than a string, so `0` is the integer the checker then
    refuses as too small. The result is not checked: `value_problems` does that.
    """
    branches = schema.get("anyOf")
    if isinstance(branches, list) and branches:
        mappings = [branch for branch in branches if isinstance(branch, Mapping)]
        values = [word_value(branch, word) for branch in mappings]
        for branch, value in zip(mappings, values, strict=True):
            if not value_problems(branch, value):
                return value
        return next((value for value in values if not isinstance(value, str)), word)
    enum = schema.get("enum")
    if isinstance(enum, list):
        for option in enum:
            if isinstance(option, str) and option.lower() == word.lower():
                return option
    types = schema.get("type")
    names = types if isinstance(types, list) else [types]
    if "integer" in names and _INTEGER.fullmatch(word):
        return int(word)
    if "number" in names and _NUMBER.fullmatch(word):
        return float(word) if "." in word else int(word)
    return word


# -- the wire form -----------------------------------------------------------------


def args_to_json(args: CommandArgs) -> dict[str, JSONValue]:
    """`args` as a JSON object, for the wire."""
    return {
        "params": [_param_to_json(param) for param in args.params],
        "options": [_param_to_json(param) for param in args.options],
        "subcommands": {name: args_to_json(sub) for name, sub in args.subcommands.items()},
    }


def args_from_json(data: Mapping[str, JSONValue]) -> CommandArgs:
    """The `CommandArgs` `args_to_json` wrote. Unknown keys are ignored."""
    subcommands = data.get("subcommands")
    return CommandArgs(
        params=_params_from_json(data.get("params")),
        options=_params_from_json(data.get("options")),
        subcommands=(
            {
                name: args_from_json(sub)
                for name, sub in subcommands.items()
                if isinstance(sub, Mapping)
            }
            if isinstance(subcommands, Mapping)
            else {}
        ),
    )


def _param_to_json(param: CommandParam) -> dict[str, JSONValue]:
    return {
        "name": param.name,
        "schema": dict(param.schema),
        "required": param.required,
        "rest": param.rest,
        "many": param.many,
        "choices": param.choices,
        "description": param.description,
    }


def _params_from_json(data: JSONValue | None) -> tuple[CommandParam, ...]:
    if not isinstance(data, list):
        return ()
    params: list[CommandParam] = []
    for item in data:
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            continue
        schema = item.get("schema")
        choices = item.get("choices")
        description = item.get("description")
        params.append(
            CommandParam(
                name=str(item["name"]),
                schema=dict(schema) if isinstance(schema, Mapping) else dict(STRING),
                required=item.get("required") is True,
                rest=item.get("rest") is True,
                many=item.get("many") is True,
                choices=choices if isinstance(choices, str) else None,
                description=description if isinstance(description, str) else "",
            )
        )
    return tuple(params)


# -- parsing -----------------------------------------------------------------------


def _subcommand(args: CommandArgs, word: str) -> tuple[str, CommandArgs] | None:
    for name, declaration in args.subcommands.items():
        if name.lower() == word.lower():
            return name, declaration
    return None


def _parse_words(args: CommandArgs, text: str) -> dict[str, JSONValue]:
    values: dict[str, JSONValue] = {}
    remaining = text.strip()
    params = list(args.params)
    while remaining:
        word, after = _first_word(remaining)
        if word.startswith("-") and len(word) > 1 and args.options:
            remaining = _parse_option(args, word, after, values)
            continue
        if not params:
            raise CommandArgsError(f"Unexpected argument {word!r}.")
        param = params.pop(0)
        if param.rest:
            values[param.name] = _checked(param, remaining)
            return _with_required(args, values)
        if param.many:
            values[param.name] = [_checked(param, item) for item in remaining.split()]
            return _with_required(args, values)
        values[param.name] = _checked(param, word)
        remaining = after
    return _with_required(args, values)


def _parse_option(args: CommandArgs, word: str, after: str, values: dict[str, JSONValue]) -> str:
    if not word.startswith("--"):
        raise CommandArgsError(f"Unknown option {word}.")
    name, has_value, inline = word[2:].partition("=")
    option = next((option for option in args.options if option.name.lower() == name.lower()), None)
    if option is None:
        raise CommandArgsError(f"Unknown option --{name}.")
    if has_value:
        values[option.name] = _checked(option, inline)
        return after
    value, rest = _first_word(after)
    if not value or value.startswith("--"):
        raise CommandArgsError(f"--{option.name} needs a value: {option.label}.")
    values[option.name] = _checked(option, value)
    return rest


def _first_word(text: str) -> tuple[str, str]:
    parts = text.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], parts[1].strip() if len(parts) > 1 else ""


def _checked(param: CommandParam, word: str) -> JSONValue:
    value = word if param.rest else word_value(param.schema, word)
    problems = value_problems(param.schema, value, param.name)
    if problems:
        raise CommandArgsError(f"{problems[0][0].upper()}{problems[0][1:]}.")
    return value


def _with_required(args: CommandArgs, values: dict[str, JSONValue]) -> dict[str, JSONValue]:
    for param in args.params:
        if param.required and param.name not in values:
            raise CommandArgsError(f"Missing {param_usage(param)}.")
    return values


def _usage(prefix: str, args: CommandArgs) -> str:
    parts = [prefix]
    parts.extend(f"[--{option.name} {option.label}]" for option in args.options)
    parts.extend(param_usage(param) for param in args.params)
    return " ".join(parts)
