"""Check a tool call's arguments against the JSON schema its tool declares.

Covers the keywords Tau's tools and slash commands use: `type`, `required`,
`properties`, `additionalProperties`, `enum`, `items`, `anyOf`, `minimum` and
`pattern`. Other keywords are ignored. An optional argument sent as null counts
as not sent. Arguments are only checked, never coerced.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from tau_agent.types import JSONValue

_TYPE_NAMES = ("string", "integer", "number", "boolean", "array", "object", "null")


def argument_problems(
    schema: Mapping[str, JSONValue], arguments: Mapping[str, JSONValue]
) -> list[str]:
    """Every way `arguments` breaks `schema`, each naming the argument's path."""
    problems: list[str] = []
    _check(schema, arguments, "", problems)
    return problems


def value_problems(schema: Mapping[str, JSONValue], value: JSONValue, name: str = "") -> list[str]:
    """Every way one `value` breaks `schema`, each naming it as `name`."""
    problems: list[str] = []
    _check(schema, value, name, problems)
    return problems


def invalid_arguments_message(tool_name: str, problems: list[str]) -> str:
    """The one error a model gets for a call whose arguments do not fit."""
    return (
        f"Invalid arguments for {tool_name}: {'; '.join(problems)}. "
        "Send the call again with these fixed."
    )


def _check(schema: object, value: object, path: str, problems: list[str]) -> None:
    if not isinstance(schema, Mapping):
        return
    branches = schema.get("anyOf")
    if (
        isinstance(branches, list)
        and branches
        and not any(branch is True for branch in branches)
        and not any(_fits(branch, value) for branch in _schemas(branches))
    ):
        typed = [
            branch
            for branch in _schemas(branches)
            if any(_is_type(value, name) for name in _expected_types(branch.get("type")))
        ]
        if len(typed) == 1 and not isinstance(value, str):
            # Only one branch takes a number (or list, ...) and this one falls
            # short of it: say what it lacks. A string is left to the summary,
            # since a word that read as nothing else is a string too.
            _check(typed[0], value, path, problems)
            return
        options = " or ".join(describe_schema(branch) for branch in _schemas(branches))
        problems.append(f"{_where(path)} must be {options or 'valid'}, got {_show(value)}")
        return
    expected = _expected_types(schema.get("type"))
    if expected and not any(_is_type(value, name) for name in expected):
        problems.append(f"{_where(path)} must be {' or '.join(expected)}, got {_type_of(value)}")
        return
    enum = schema.get("enum")
    if isinstance(enum, list) and not any(_same(value, option) for option in enum):
        options = ", ".join(_show(option) for option in enum)
        problems.append(f"{_where(path)} must be one of {options}, got {_show(value)}")
        return
    minimum = schema.get("minimum")
    if (
        isinstance(minimum, (int, float))
        and not isinstance(minimum, bool)
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value < minimum
    ):
        problems.append(f"{_where(path)} must be at least {_show(minimum)}, got {_show(value)}")
        return
    pattern = schema.get("pattern")
    if isinstance(pattern, str) and isinstance(value, str) and not _matches(pattern, value):
        problems.append(f"{_where(path)} must match {pattern}, got {_show(value)}")
        return
    if isinstance(value, Mapping):
        _check_object(schema, value, path, problems)
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                _check(items, item, f"{path}[{index}]", problems)


def _check_object(
    schema: Mapping[str, object], value: Mapping[str, object], path: str, problems: list[str]
) -> None:
    required = schema.get("required")
    required_keys = (
        [key for key in required if isinstance(key, str)] if isinstance(required, list) else []
    )
    for key in required_keys:
        if key not in value:
            problems.append(f'missing required "{_join(path, key)}"')
    properties = schema.get("properties")
    declared = properties if isinstance(properties, Mapping) else {}
    extra = schema.get("additionalProperties", True)
    for key, item in value.items():
        if item is None and key not in required_keys:
            continue
        if key in declared:
            _check(declared[key], item, _join(path, key), problems)
        elif extra is False:
            problems.append(f'unknown argument "{_join(path, key)}"')
        elif isinstance(extra, Mapping):
            _check(extra, item, _join(path, key), problems)


def describe_schema(schema: Mapping[str, JSONValue]) -> str:
    """A short name for the values `schema` accepts, as a usage line shows it.

    Its `title` if it has one, else its `enum` values joined by `|`, else its
    `anyOf` branches joined so, else its type.
    """
    title = schema.get("title")
    if isinstance(title, str) and title:
        return title
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return "|".join(option if isinstance(option, str) else _show(option) for option in enum)
    branches = schema.get("anyOf")
    if isinstance(branches, list) and branches:
        return "|".join(describe_schema(branch) for branch in _schemas(branches))
    types = _expected_types(schema.get("type"))
    return "|".join(types) if types else "value"


def _fits(schema: Mapping[str, JSONValue], value: object) -> bool:
    problems: list[str] = []
    _check(schema, value, "", problems)
    return not problems


def _schemas(values: Sequence[object]) -> list[Mapping[str, JSONValue]]:
    return [value for value in values if isinstance(value, Mapping)]


def _matches(pattern: str, value: str) -> bool:
    # JSON Schema patterns are unanchored; a pattern that does not compile, or
    # that Python's `re` cannot run, checks nothing rather than failing every
    # call. The dialect is Python's, not ECMA 262's.
    try:
        return re.search(pattern, value) is not None
    except (re.error, OverflowError, RecursionError):
        return True


def _expected_types(declared: object) -> list[str]:
    names = declared if isinstance(declared, list) else [declared]
    return [name for name in names if isinstance(name, str) and name in _TYPE_NAMES]


def _is_type(value: object, name: str) -> bool:
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, Mapping)
    return value is None


def _type_of(value: object) -> str:
    for name in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _is_type(value, name):
            return name
    return type(value).__name__


def _same(value: object, option: object) -> bool:
    # JSON equality: true is not 1, and 1 is 1.0.
    if isinstance(value, bool) or isinstance(option, bool):
        return isinstance(value, bool) and isinstance(option, bool) and value == option
    return value == option


def _show(value: object) -> str:
    if isinstance(value, str):
        return f'"{value}"'
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return _type_of(value)


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _where(path: str) -> str:
    return f'"{path}"' if path else "the arguments"
