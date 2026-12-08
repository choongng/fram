"""Set a provider's values in a catalog file, keeping everything else.

The user catalog is often written by hand, with comments explaining why a
model is set up the way it is. Rewriting the file from parsed data would drop
them, so these edits touch only what they set: the keys of the provider's
`[providers.context_windows]` table, or one of its own top-level keys, such
as `base_url` or `models`, whose line (or lines) is written again. A file
shaped some other way (an inline `context_windows`) is refused rather than
guessed at, and every result is parsed again to prove it says what was meant.

The comment at the end of a line that is written again is kept; one inside a
value that spans lines goes with the lines it was on. The file's line endings
are kept, as is a symbolic link to it.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tau_coding.catalog_loader import (
    read_user_catalog_text,
    user_catalog_path,
    write_user_catalog_text,
)
from tau_coding.paths import TauPaths

_HEADER = re.compile(r"^\s*(\[\[?)\s*([^\[\]]+?)\s*(\]\]?)\s*(#.*)?$")
_WINDOWS_HEADER = "providers.context_windows"
_WINDOW_VALUE = re.compile(r"(=\s*)[0-9][0-9_]*")


class CatalogEditError(ValueError):
    """The catalog cannot be changed in place as asked."""


@dataclass(frozen=True)
class _Block:
    """One `[[providers]]` block: its line range and where its subtables start."""

    start: int  # the [[providers]] header
    end: int  # one past its last line
    root_end: int  # one past its last top-level key: the first subtable header, or end


def set_context_windows(text: str, provider: str, windows: Mapping[str, int]) -> str:
    """Return `text` with `provider`'s windows for these models set.

    Raises `CatalogEditError` when the provider is not in `text` or is written
    in a shape this does not edit.
    """
    _provider_table(text, provider)
    text, crlf = _to_lf(text)
    lines = text.splitlines(keepends=True)
    if windows:
        lines = _set_windows(lines, _find_block(lines, provider), windows)
    edited = "".join(lines)
    _check(edited, provider, windows)
    return _from_lf(edited, crlf)


def save_served_window(
    provider: str, model: str, window: int, *, paths: TauPaths | None = None
) -> Path:
    """Write one window a provider's server reported into the user catalog.

    Raises `CatalogEditError` when the user catalog does not define `provider`
    or cannot be edited in place, and `CatalogError` when the result would not
    load.
    """
    return save_context_windows(provider, {model: window}, paths=paths)


def save_context_windows(
    provider: str, windows: Mapping[str, int], *, paths: TauPaths | None = None
) -> Path:
    """Write windows for some of a provider's models into the user catalog.

    Raises as `save_served_window` does.
    """
    path = user_catalog_path(paths)
    text = read_user_catalog_text(paths)
    try:
        edited = set_context_windows(text, provider, windows)
    except CatalogEditError as exc:
        raise CatalogEditError(f"{path}: {exc}") from exc
    return write_user_catalog_text(edited, paths)


type ProviderValue = str | Sequence[str]
"""A top-level key's value that `set_provider_values` writes: text or a list of it."""


def set_provider_values(text: str, provider: str, values: Mapping[str, ProviderValue]) -> str:
    """Return `text` with these top-level keys of `provider`'s block set.

    A key already there has its line, or the lines its value spans, written
    again: the comment ending a one-line value is kept, comments inside a
    value over several lines go with it. A key not there is added
    after the block's last top-level key. Raises `CatalogEditError` when the
    provider is not in `text`.
    """
    _provider_table(text, provider)
    text, crlf = _to_lf(text)
    lines = text.splitlines(keepends=True)
    for key, value in values.items():
        lines = _set_value(lines, _find_block(lines, provider), key, value)
    edited = "".join(lines)
    table = _provider_table(edited, provider)
    if any(table.get(key) != _plain(value) for key, value in values.items()):
        raise CatalogEditError("the edited catalog does not say what was meant; nothing written")
    return _from_lf(edited, crlf)


def save_provider_values(
    provider: str, values: Mapping[str, ProviderValue], *, paths: TauPaths | None = None
) -> Path:
    """Write `values` into `provider`'s block of the user catalog.

    Raises `CatalogEditError` when the user catalog does not define
    `provider`, and `CatalogError` when the result would not load.
    """
    path = user_catalog_path(paths)
    text = read_user_catalog_text(paths)
    try:
        edited = set_provider_values(text, provider, values)
    except CatalogEditError as exc:
        raise CatalogEditError(f"{path}: {exc}") from exc
    return write_user_catalog_text(edited, paths)


def _plain(value: ProviderValue) -> str | list[str]:
    return value if isinstance(value, str) else list(value)


def _set_value(lines: list[str], block: _Block, key: str, value: ProviderValue) -> list[str]:
    rendered = _toml_string(value) if isinstance(value, str) else _toml_list(value)
    name = re.escape(key)
    pattern = re.compile(rf"""\s*(?:{name}|"{name}"|'{name}')\s*=""")
    for index in range(block.start + 1, block.root_end):
        if not pattern.match(lines[index]):
            continue
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        end = _value_end(lines, index, block.root_end)
        comment = _trailing_comment(lines[index]) if end == index + 1 else ""
        return [*lines[:index], f"{indent}{key} = {rendered}{comment}\n", *lines[end:]]
    at = _before_trailing_notes(lines, block.start, block.root_end)
    lines = _ending_line(lines, at - 1)
    return [*lines[:at], f"{key} = {rendered}\n", *lines[at:]]


def _trailing_comment(line: str) -> str:
    """The comment that ends a one-line key-value pair, with the space before it."""
    body = line.rstrip("\n")
    for at, char in enumerate(body):
        # A `#` inside a string leaves the text before it unparsed.
        if char == "#" and _parse_line(body[:at]) is not None:
            spaces = len(body[:at]) - len(body[:at].rstrip())
            return body[at - spaces :]
    return ""


def _to_lf(text: str) -> tuple[str, bool]:
    """`text` with Windows line endings made `\\n`, and whether it had them."""
    return text.replace("\r\n", "\n"), "\r\n" in text


def _from_lf(text: str, crlf: bool) -> str:
    return text.replace("\n", "\r\n") if crlf else text


def _value_end(lines: Sequence[str], start: int, limit: int) -> int:
    """One past the last line of the key-value pair that starts at `start`."""
    for end in range(start + 1, limit + 1):
        if _parse_line("".join(lines[start:end])) is not None:
            return end
    raise CatalogEditError(f"the value on line {start + 1} does not parse; edit it by hand")


def _provider_table(text: str, provider: str) -> dict[str, Any]:
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise CatalogEditError(f"the catalog does not parse: {exc}") from exc
    for table in parsed.get("providers", []):
        if isinstance(table, dict) and table.get("name") == provider:
            return table
    raise CatalogEditError(f"no provider named {provider!r} in the catalog")


def _find_block(lines: list[str], provider: str) -> _Block:
    headers = [
        (index, header) for index, line in enumerate(lines) if (header := _header(line)) is not None
    ]
    for position, (start, header) in enumerate(headers):
        if header != "[[providers]]":
            continue
        later = [
            (index, other)
            for index, other in headers[position + 1 :]
            if not other.startswith(("[providers.", "[[providers."))
        ]
        end = later[0][0] if later else len(lines)
        if _block_name(lines[start + 1 : end]) != provider:
            continue
        subtables = [index for index, _ in headers[position + 1 :] if start < index < end]
        return _Block(start=start, end=end, root_end=subtables[0] if subtables else end)
    raise CatalogEditError(f"no [[providers]] block named {provider!r} in the catalog")


def _header(line: str) -> str | None:
    match = _HEADER.match(line)
    if match is None or len(match.group(1)) != len(match.group(3)):
        return None
    name = re.sub(r"\s+", "", match.group(2))
    return f"[[{name}]]" if match.group(1) == "[[" else f"[{name}]"


def _block_name(lines: Sequence[str]) -> str | None:
    for line in lines:
        if _header(line) is not None:
            return None
        parsed = _parse_line(line)
        name = parsed.get("name") if parsed is not None else None
        if isinstance(name, str):
            return name
    return None


def _parse_line(line: str) -> dict[str, Any] | None:
    try:
        return tomllib.loads(line)
    except tomllib.TOMLDecodeError:
        return None


def _set_windows(lines: list[str], block: _Block, windows: Mapping[str, int]) -> list[str]:
    for index in range(block.start + 1, block.root_end):
        if re.match(r"context_windows\s*=", lines[index].lstrip()):
            raise CatalogEditError(
                "the provider's context_windows is an inline table; edit it by hand"
            )
    table = next(
        (
            index
            for index in range(block.root_end, block.end)
            if _header(lines[index]) == f"[{_WINDOWS_HEADER}]"
        ),
        None,
    )
    if table is None:
        at = _before_trailing_notes(lines, block.start, block.root_end)
        new = ["\n", f"[{_WINDOWS_HEADER}]\n"]
        new += [f"{_toml_key(model)} = {window}\n" for model, window in windows.items()]
        return [*lines[:at], *new, *lines[at:]]
    table_end = next(
        (index for index in range(table + 1, block.end) if _header(lines[index]) is not None),
        block.end,
    )
    lines = list(lines)
    missing = dict(windows)
    last_key = table
    for index in range(table + 1, table_end):
        parsed = _parse_line(lines[index])
        if not parsed:
            continue
        last_key = index
        (model,) = parsed
        if model in missing:
            value = str(missing.pop(model))
            lines[index] = _WINDOW_VALUE.sub(rf"\g<1>{value}", lines[index], count=1)
    added = [f"{_toml_key(model)} = {window}\n" for model, window in missing.items()]
    if added:
        lines = _ending_line(lines, last_key)
    return [*lines[: last_key + 1], *added, *lines[last_key + 1 :]]


def _ending_line(lines: list[str], index: int) -> list[str]:
    """`lines` with line `index` ended, so a line can follow it: a file's last
    line may have no newline."""
    if 0 <= index < len(lines) and not lines[index].endswith("\n"):
        return [*lines[:index], lines[index] + "\n", *lines[index + 1 :]]
    return lines


def _before_trailing_notes(lines: Sequence[str], start: int, end: int) -> int:
    """Back up over the blank and comment lines that lead into the next table."""
    at = end
    while at > start + 1 and (not lines[at - 1].strip() or lines[at - 1].lstrip().startswith("#")):
        at -= 1
    return at


def _check(text: str, provider: str, windows: Mapping[str, int]) -> None:
    reported = _provider_table(text, provider).get("context_windows", {})
    if any(reported.get(model) != window for model, window in windows.items()):
        raise CatalogEditError("the edited catalog does not say what was meant; nothing written")


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_list(values: Sequence[str]) -> str:
    return "[" + ", ".join(_toml_string(value) for value in values) + "]"


def _toml_key(value: str) -> str:
    if value and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value):
        return value
    return _toml_string(value)


__all__ = [
    "CatalogEditError",
    "ProviderValue",
    "save_context_windows",
    "save_provider_values",
    "save_served_window",
    "set_context_windows",
    "set_provider_values",
]
