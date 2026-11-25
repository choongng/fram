"""What the built-in tools share in reading a call's arguments.

The messages here are written for the model: each says what was wrong with the
call and what to send instead.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath, PureWindowsPath

from tau_exec.errors import ToolInputError
from tau_exec.executor import ToolCallContext, ToolExecute, ToolOutcome, ToolSpec
from tau_exec.workspace import Workspace, WsPath


def refusing_cut_off_arguments(spec: ToolSpec, execute: ToolExecute) -> ToolExecute:
    """Return `execute`, refusing a call whose arguments are only unparsed text.

    A provider hands a call whose argument text is not valid JSON to the tool
    as `{"_raw_arguments": text}`. Such a call is answered with
    `cut_off_arguments_error` and the tool does not run.
    """
    required = spec.parameters.get("required")
    required_names = (
        [key for key in required if isinstance(key, str)] if isinstance(required, list) else []
    )

    async def checked(arguments: Mapping[str, object], ctx: ToolCallContext) -> ToolOutcome:
        if set(arguments) == {"_raw_arguments"}:
            raise ToolInputError(
                cut_off_arguments_error(spec.name, str(arguments["_raw_arguments"]), required_names)
            )
        return await execute(arguments, ctx)

    return checked


async def resolve_path(workspace: Workspace, path: str) -> WsPath:
    """Return `path` as the workspace names it: absolute, with ``~`` expanded.

    This is the name a tool shows the model for a file. A file that exists is
    named by the workspace itself. One that does not is named by joining the
    path to the workspace's root, or to the home directory it starts with. The
    workspace is asked where ``~name`` is, since only it knows its users; a
    home directory that is not there is left as written.
    """
    found = await workspace.stat(path)
    if found is not None:
        return found.path
    info = await workspace.info()
    flavour = PureWindowsPath if info.platform == "win32" else PurePosixPath
    pure = flavour(path)
    if pure.parts and pure.parts[0] == "~" and info.home is not None:
        pure = flavour(info.home, *pure.parts[1:])
    elif pure.parts and pure.parts[0].startswith("~"):
        home = await workspace.stat(pure.parts[0])
        if home is not None:
            pure = flavour(home.path, *pure.parts[1:])
    if not pure.is_absolute():
        pure = flavour(info.root) / pure
    return WsPath(str(pure))


def str_arg(arguments: Mapping[str, object], name: str) -> str:
    """`arguments[name]` as a string; an absent one is named as missing."""
    if name not in arguments:
        carried = ", ".join(f"`{key}`" for key in arguments) or "no arguments"
        raise ToolInputError(
            f"`{name}` is missing: the call carried {carried}, and this tool needs "
            f"`{name}` too; nothing was run. Send the call again with `{name}`."
        )
    value = arguments[name]
    if not isinstance(value, str):
        raise ToolInputError(f"{name} must be a string")
    return value


def optional_int_arg(arguments: Mapping[str, object], name: str) -> int | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, int):
        raise ToolInputError(f"{name} must be an integer")
    return value


def optional_float_arg(arguments: Mapping[str, object], name: str) -> float | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, int | float):
        raise ToolInputError(f"{name} must be a number")
    return float(value)


def cut_off_arguments_error(name: str, text: str, required: Sequence[str] = ()) -> str:
    """Why a call whose arguments are only unparsed text did not run.

    Providers hand a call whose argument text is not valid JSON to the tool as
    `{"_raw_arguments": text}`. Reporting the first argument the tool looks for
    as a wrong type sends the model back to repeat the same call, so the error
    says which arguments arrived, which string never closed and how it ends,
    which required arguments never came, and how to send less in one call. A
    call whose strings all closed but hold a bad escape is told that instead.
    """
    try:
        json.loads(text)
    except ValueError as exc:
        error = str(exc)
    else:
        error = "not an object of named arguments"
    outcome = f"the {name} tool did not run"
    if name == "write":
        outcome += " and nothing was written"
    if not text.lstrip().startswith("{") or "Extra data" in error:
        return (
            f"The {name} call's arguments are not one JSON object of named arguments "
            f"({error}), so {outcome}. Send the call again with a single JSON object."
        )
    closed, unclosed, length = _partial_arguments(text)
    arrived = ""
    if unclosed is not None and length == 0:
        arrived = f" `{unclosed}` has no value."
    elif unclosed is not None:
        tail = text[-CUT_OFF_TAIL:].lstrip()
        arrived = (
            f' `{unclosed}` opened and never closed: it ran {length} characters, ending "…{tail}".'
        )
    missing = [key for key in required if key not in closed and key != unclosed]
    if unclosed is None and not missing and closed and text.rstrip().endswith("}"):
        return (
            f"The {name} call's arguments are not valid JSON ({error}), so {outcome}. "
            f"Every argument arrived ({_names(closed)}), but a string holds a character "
            "JSON does not take as written: inside a string, a backslash is written "
            "`\\\\` (so `\\d` is `\\\\d`), a newline `\\n` and a tab `\\t`. Send the call "
            "again with those escaped."
        )
    if missing:
        arrived += f" {_names(missing)} never came."
    first = ""
    if missing:
        first = (
            f"Send {_names(missing)} first, then each string holding only its own text, "
            "with any reasoning before the call, not inside it. "
        )
    return (
        f"The {name} call's arguments are not valid JSON after {len(text)} characters "
        f"({error}), so {outcome}.{arrived} This is how a reply cut off at the output "
        f"limit ends. {first}Send less in one call: write a long file in parts (write "
        "the first part, then add the rest with edit or by appending through bash, "
        "since a second write replaces the file), or generate patterned "
        "data with a short script through bash."
    )


#: Characters of an unclosed argument string `cut_off_arguments_error` quotes.
CUT_OFF_TAIL = 80


def _names(keys: Sequence[str]) -> str:
    return " and ".join(f"`{key}`" for key in keys)


def _partial_arguments(text: str) -> tuple[list[str], str | None, int]:
    """The arguments in object text `text` whose values closed, the one whose value
    did not, and how many characters that value ran."""
    decoder = json.JSONDecoder()
    at = len(text) - len(text.lstrip())
    if not text.startswith("{", at):
        return [], None, 0
    at += 1
    closed: list[str] = []
    while True:
        while at < len(text) and text[at] in " \t\r\n,":
            at += 1
        if not text.startswith('"', at):
            return closed, None, 0
        try:
            key, at = decoder.raw_decode(text, at)
        except ValueError:
            return closed, None, 0
        while at < len(text) and text[at] in " \t\r\n:":
            at += 1
        try:
            _, at = decoder.raw_decode(text, at)
        except ValueError:
            # A string with a bad escape (`\d`) or a raw newline closed, though
            # it did not parse; only one with no closing quote ran on.
            end = _string_end(text, at)
            if end is None:
                return closed, str(key), len(text) - at
            at = end
        closed.append(str(key))


def _string_end(text: str, at: int) -> int | None:
    """Where the JSON string opening at `at` ends, past its closing quote, read
    leniently (any character after a backslash is skipped); None when it does
    not close or `at` opens no string."""
    if not text.startswith('"', at):
        return None
    index = at + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return index + 1
        index += 1
    return None


__all__ = [
    "CUT_OFF_TAIL",
    "cut_off_arguments_error",
    "optional_float_arg",
    "optional_int_arg",
    "refusing_cut_off_arguments",
    "resolve_path",
    "str_arg",
]
