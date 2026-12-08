"""Refs: a tool takes material a session was shown by its id, not a copy.

A model is often asked to move material from where it saw it to somewhere
else: a search hit's link into a post, a file it read into a reply. Copied out
by hand, the material costs output tokens, sits in the transcript twice, and
can come back subtly wrong. A ref table is a session's record of what its tools
showed it, so a tool can take that material by id instead.

A tool that shows material lists it in its result's `details` under `refs`
(`ref_details`): each piece's id as the tool showed it, and its title, text and
link. A session keeps those in a `RefTable`, from each tool result as it comes
in and from its transcript when it is loaded, both through `record`. The
session, not the tool, says which source a result's items are from: a tool
cannot list items as another's. A ref is a snapshot of what the session was
shown.

`listing` wraps a tool so that what its results list goes into a table as it
comes in, for a session that keeps no other watch on its tool results.

`with_refs` wraps a tool that has an `attach` argument, a list of ids: before
the tool runs, each id is looked up in the table, and the tool gets the items
in their place, as JSON objects. If any id does not resolve, or the tool may
not take it, the call does not run.

This module is a library: the agent loop does not use it on its own. A
frontend or an extension that wants refs keeps a table per session, feeds it
with `listing` or `record`, and wraps the tools that take refs with
`with_refs`. The built-in `read`, `write` and `edit` tools list the file they
touched when created with `lists_refs=True`. See dev-notes/design/refs.md.
"""

from __future__ import annotations

import json
import ntpath
import re
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from inspect import isawaitable
from urllib.parse import urlsplit

from tau_agent.messages import AgentMessage, TextContent, ToolResultMessage
from tau_agent.tools import (
    AgentTool,
    AgentToolResult,
    ToolCancellationToken,
    ToolReportedError,
    ToolUpdateCallback,
)
from tau_agent.types import JSONValue

REFS = "refs"
"""The key of `details` under which a tool lists what it showed."""
ATTACHED = "attached"
"""The key of `details` under which a wrapped tool records what it attached."""
ATTACH = "attach"
"""The argument a wrapped tool takes refs in."""
MAX_ATTACH = 5
"""Refs one call may attach. Only `RefTable.resolve` enforces it: the loop's
argument check does not read the schema's `maxItems`."""
TEXT_CHARS = 2000
"""An item's text is cut to this, at a line's end where it can be. A tool may
list one character more, so the table knows the text was cut."""
TITLE_CHARS = 300
LINK_CHARS = 2000
PATH_CHARS = 1024
"""The longest file path, as a ref or in full, a table keeps."""
TABLE_SIZE = 500
"""Items a table keeps, the latest."""
RECENT = 8
"""Refs an error offers, to copy."""

ID = re.compile(r"[A-Za-z0-9](?:[\w.#@/+-]{0,78}[\w#@/+-])?\Z", re.ASCII)
"""What a ref or a source may be: an ASCII letter or digit, then letters,
digits and `_.#@/+-`, 80 characters at most, not ending in `.`. No spaces,
quotes, brackets, commas or colons, so an id can be picked out of whatever a
model wraps it in, or copied from the end of a sentence, and `source:ref` is
never ambiguous; nothing invisible. A file's ref, its path, is only held to
`PATH_CHARS` and printable characters: it is matched whole before it is ever
picked apart."""

ATTACH_SCHEMA: dict[str, JSONValue] = {
    "type": "array",
    "items": {"type": "string"},
    "maxItems": MAX_ATTACH,
    "description": (
        "Ids of things you were shown, such as search hits, or the paths of files "
        "you read, exactly as shown; each is added for you, so do not copy its "
        "text or link."
    ),
}
"""The schema of an `attach` argument, for a tool that takes refs."""

_SEPARATORS = re.compile(r"[\s,;]+")
_WRAPPING = " \t\r\n`'\"[](){}<>*“”‘’"


@dataclass(frozen=True, slots=True)
class RefItem:
    """One piece of material, as a session was shown it."""

    ref: str
    source: str
    title: str = ""
    text: str = ""
    link: str = ""
    code: bool = False
    """The text is code, a file's lines, to be shown as they are."""
    cut: bool = False
    """The text was cut to `TEXT_CHARS`."""
    path: str = ""
    """A file's absolute path, which names it as well as its ref does."""

    def as_json(self) -> dict[str, JSONValue]:
        return {
            "ref": self.ref,
            "source": self.source,
            "title": self.title,
            "text": self.text,
            "link": self.link,
            "code": self.code,
            "cut": self.cut,
            "path": self.path,
        }

    @classmethod
    def from_json(cls, value: object) -> RefItem:
        """The item `as_json` gave, as a wrapped tool gets it in `attach`;
        `ValueError` if `value` is not one."""
        if not isinstance(value, Mapping):
            raise ValueError("an attached item is an object")
        ref, source = value.get("ref"), value.get("source")
        if not isinstance(ref, str) or not isinstance(source, str):
            raise ValueError("an attached item has a string `ref` and `source`")
        strings = {key: value.get(key, "") for key in ("title", "text", "link", "path")}
        flags = {key: value.get(key, False) for key in ("code", "cut")}
        if not all(isinstance(each, str) for each in strings.values()):
            raise ValueError("an attached item's title, text, link and path are strings")
        if not all(isinstance(each, bool) for each in flags.values()):
            raise ValueError("an attached item's code and cut are booleans")
        return cls(ref, source, **strings, **flags)


def ref_details(items: Iterable[Mapping[str, JSONValue]]) -> dict[str, JSONValue]:
    """`details` for a result that showed `items`, each a mapping with `ref`
    and any of `title`, `text`, `link`, `code` and (for a file) `path`, to
    merge into the tool's own."""
    return {REFS: [dict(item) for item in items]}


class RefError(Exception):
    """Refs that cannot be attached, said so a model can act on it."""


Accept = Callable[[RefItem, Mapping[str, JSONValue]], str | None]
"""Says why an item may not be attached by a call with these arguments, or
None if it may."""
Filter = Callable[[RefItem], str | None]
"""An `Accept` for one call, its arguments given."""


class RefTable:
    """The material a session was shown, by id: the latest `size` items."""

    def __init__(self, size: int = TABLE_SIZE) -> None:
        self._size = size
        self._items: OrderedDict[tuple[str, str], RefItem] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def knows(self, ref: str) -> bool:
        """Whether some item is `ref`."""
        return any(item.ref == ref for item in self._items.values())

    def record(self, source: str | None, details: object, *, is_error: bool = False) -> None:
        """Keep the items `details` lists under `refs`, as `source`'s.

        `source` is the session's name for what showed them, None for a result
        it does not take refs from; an error's are not kept.
        """
        if source is None or is_error or not ID.match(source):
            return
        if not isinstance(details, Mapping):
            return
        listed = details.get(REFS)
        if not isinstance(listed, list):
            return
        for value in listed:
            item = _item(source, value)
            if item is None:
                continue
            key = (item.source, item.ref)
            self._items.pop(key, None)
            self._items[key] = item
        while len(self._items) > self._size:
            self._items.popitem(last=False)

    def rebuild(
        self, messages: Iterable[AgentMessage], source: Callable[[str], str | None]
    ) -> None:
        """Keep what a transcript's tool results listed, in order; `source`
        names each tool's source, as it does for results as they come in.
        What the table held before is forgotten.

        Give it the messages of the branch the session is on, as it will go
        on from them: a result a compaction took out of them is not among
        them, so what it listed is not kept, though a table kept live since
        before the compaction still holds it."""
        self._items.clear()
        for message in messages:
            if isinstance(message, ToolResultMessage):
                self.record(source(message.tool_name), message.details, is_error=message.is_error)

    def recent(self, count: int = RECENT, accept: Filter | None = None) -> list[str]:
        """The latest refs `accept` takes, newest first, each as it is to be written."""
        items = [i for i in reversed(self._items.values()) if accept is None or accept(i) is None]
        return [self._written(item) for item in items[:count]]

    def resolve(self, ids: Sequence[str], accept: Filter | None = None) -> list[RefItem]:
        """The items `ids` name, each once, in order; or `RefError`."""
        items: list[RefItem] = []
        for wanted in ids:
            item = self._find(wanted, accept)
            if item not in items:
                items.append(item)
        if len(items) > MAX_ATTACH:
            raise RefError(f"at most {MAX_ATTACH} at a time; you gave {len(items)}.")
        for item in items:
            reason = accept(item) if accept is not None else None
            if reason is not None:
                raise RefError(
                    f'"{item.ref}" cannot be attached here: {reason} {self._offer(accept)}'
                )
        return items

    def _find(self, wanted: str, accept: Filter | None) -> RefItem:
        found = [item for item in self._items.values() if item.ref == wanted]
        source, colon, ref = wanted.partition(":")
        if not found and colon:
            found = [i for i in self._items.values() if (i.source, i.ref) == (source, ref)]
        found = found or self._as_path(wanted)
        if not found:
            shown = wanted if len(wanted) <= 80 else wanted[:80] + "…"
            if "/" in wanted or "." in wanted:
                # Most likely a file it changed some other way, or never read:
                # told to leave attach out, a model types the file instead.
                recent = self.recent(accept=accept)
                also = f" Ids you can attach now: {', '.join(recent)}" if recent else ""
                raise RefError(
                    f'"{shown}" is not among what you were shown. If it is a file, '
                    f"read it first, then attach its path; or leave attach out.{also}"
                )
            raise RefError(f'"{shown}" is not among what you were shown. {self._offer(accept)}')
        if len(found) > 1 and accept is not None:
            # Only one of them could be attached here: that one is meant.
            taken = [item for item in found if accept(item) is None]
            if len(taken) == 1:
                return taken[0]
        if len(found) > 1:
            choices = ", ".join(f'"{item.source}:{item.ref}"' for item in found)
            raise RefError(f'"{wanted}" names more than one thing; give one of {choices}.')
        return found[0]

    def _as_path(self, wanted: str) -> list[RefItem]:
        """The files `wanted`, written as a path, names when no ref is
        `wanted` itself: `./a.py` names `a.py`, and an absolute path the file
        listed with that path, exactly. Only files are matched, so a path
        never names a hit whose id is a number."""
        code = [item for item in self._items.values() if item.code]
        if wanted.startswith("./"):
            return [item for item in code if item.ref == wanted[2:]]
        return [item for item in code if item.path and item.path == wanted]

    def _written(self, item: RefItem) -> str:
        written = item.ref
        if sum(other.ref == item.ref for other in self._items.values()) > 1:
            written = f"{item.source}:{item.ref}"
        if any(char in _WRAPPING or char in ",;" for char in written):
            return f"`{written}`"
        return written

    def _offer(self, accept: Filter | None) -> str:
        recent = self.recent(accept=accept)
        if not recent:
            return "You have been shown nothing to attach here; leave attach out."
        return "Ids you can attach, or leave attach out: " + ", ".join(recent)


def listing(tool: AgentTool, table: RefTable, source: str) -> AgentTool:
    """`tool`, whose results' refs `table` keeps as `source`'s as they come in.

    `source` must be an `ID`. A result `tool` reports as an error raises, and
    is not seen here.
    """
    if not ID.match(source):
        raise ValueError(f"{source!r} cannot name a source of refs")

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        result = await tool.execute(tool_call_id, arguments, signal, on_update)
        table.record(source, result.details)
        return result

    return replace(tool, execute_fn=execute)


def with_refs(tool: AgentTool, table: RefTable, accept: Accept | None = None) -> AgentTool:
    """`tool`, taking refs in its `attach` argument.

    Before `tool` runs, `attach` is read as a list of ids (a lone string, a
    list written as a string, or ids run together with commas, are taken as
    one), each is looked up in `table`, and `tool` gets the items as JSON
    objects in its place (`RefItem.from_json` reads one back): objects where
    its schema says strings, which nothing after this checks. If any does not
    resolve, or `accept` refuses one given the call's arguments, `tool` does
    not run. Its result gets a line naming what was attached, and
    `details["attached"]` their refs.

    An id is looked up when the call runs: what an earlier call in the same
    batch listed is in `table` only if it was recorded by then (`listing`
    records before its result is returned; a harness running calls in
    parallel gives no such order).
    """
    properties = tool.parameters.get("properties")
    schema = properties.get(ATTACH) if isinstance(properties, Mapping) else None
    if not isinstance(schema, Mapping) or schema.get("type") != "array":
        raise ValueError(f"tool {tool.name!r} has no `{ATTACH}` array to take refs in")
    inner_prepare = tool.prepare_arguments

    async def prepare(raw: object) -> Mapping[str, JSONValue]:
        arguments = _coerced(raw, table.knows)
        if inner_prepare is None:
            return arguments
        prepared = inner_prepare(arguments)
        return await prepared if isawaitable(prepared) else prepared

    async def execute(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: ToolCancellationToken | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        ids = arguments.get(ATTACH)
        if ids is None or ids == []:
            return await tool.execute(tool_call_id, arguments, signal, on_update)
        if not isinstance(ids, list) or not all(isinstance(each, str) for each in ids):
            raise _refused("Nothing was done: attach must be a list of ids.")
        bound: Filter | None = None
        if accept is not None:
            check = accept

            def bound(item: RefItem) -> str | None:
                return check(item, arguments)

        try:
            items = table.resolve([str(each) for each in ids], bound)
        except RefError as error:
            raise _refused(f"Nothing was done: attach: {error}") from None
        attached: list[JSONValue] = [item.as_json() for item in items]
        given: dict[str, JSONValue] = {**arguments, ATTACH: attached}
        result = await tool.execute(tool_call_id, given, signal, on_update)
        return _noted(result, items)

    return replace(tool, execute_fn=execute, prepare_arguments=prepare)


def _item(source: str, value: object) -> RefItem | None:
    """The item `value` describes, made safe to keep, or None if it is not one."""
    if not isinstance(value, Mapping):
        return None
    ref = value.get("ref")
    code = value.get("code") is True
    if not isinstance(ref, str) or not (_file_path(ref) if code else ID.match(ref)):
        return None
    title, text, link, path = (value.get(key) for key in ("title", "text", "link", "path"))
    text = _visible(text) if isinstance(text, str) else ""
    return RefItem(
        ref=ref,
        source=source,
        title=" ".join(_visible(title).split())[:TITLE_CHARS] if isinstance(title, str) else "",
        text=_cut(text),
        link=_web_link(link) if isinstance(link, str) else "",
        code=code,
        cut=len(text) > TEXT_CHARS,
        path=path if code and isinstance(path, str) and _absolute(path) else "",
    )


def _file_path(ref: str) -> bool:
    """Whether a file's ref can be kept: printable, not blank, not padded."""
    return 0 < len(ref) <= PATH_CHARS and ref.isprintable() and ref == ref.strip()


def _absolute(path: str) -> bool:
    return _file_path(path) and (path.startswith("/") or ntpath.isabs(path))


def _coerced(raw: object, known: Callable[[str], bool]) -> dict[str, JSONValue]:
    """`raw`'s arguments with `attach` made a list of ids, where it can be. A
    string `known` takes, once what wraps it is dropped, is one id, however
    it is written; any other is split at spaces, commas and semicolons."""
    arguments: dict[str, JSONValue] = dict(raw) if isinstance(raw, Mapping) else {}
    value: object = arguments.get(ATTACH)
    if isinstance(value, str) and value.strip().startswith("["):
        with suppress(ValueError):
            value = json.loads(value)
    if isinstance(value, (str, int, Mapping)) and not isinstance(value, bool):
        value = [value]
    if isinstance(value, list):
        ids: list[JSONValue] = []
        for each in value:
            if isinstance(each, int) and not isinstance(each, bool):
                each = str(each)
            if isinstance(each, Mapping) and isinstance(each.get("ref"), str):
                each = each["ref"]
            if not isinstance(each, str):
                ids.append(each)  # refused by the schema's check, as it should be
                continue
            whole = _unwrapped(each)
            if known(whole):
                ids.append(whole)
                continue
            ids += [_unwrapped(part) for part in _SEPARATORS.split(each)]
        value = [each for each in ids if each != ""]
    if value is None or value == []:
        arguments.pop(ATTACH, None)
    else:
        arguments[ATTACH] = value  # type: ignore[assignment]
    return arguments


def _unwrapped(text: str) -> str:
    return text.lstrip(_WRAPPING).rstrip(_WRAPPING + ".")


def _noted(result: AgentToolResult, items: list[RefItem]) -> AgentToolResult:
    note = TextContent(text="Attached: " + "; ".join(map(_attached, items)))
    details: dict[str, JSONValue]
    if isinstance(result.details, dict):
        details = dict(result.details)
    else:
        details = {} if result.details is None else {"details": result.details}
    details[ATTACHED] = [
        {"ref": item.ref, "source": item.source, "chars": len(item.text)} for item in items
    ]
    return result.model_copy(update={"content": [*result.content, note], "details": details})


def _attached(item: RefItem) -> str:
    if item.link:
        return f"{item.ref} ({item.link})"
    if item.cut:
        return f"{item.ref} (cut: only its first {len(item.text)} characters)"
    return item.ref


def _refused(text: str) -> ToolReportedError:
    return ToolReportedError(AgentToolResult(content=[TextContent(text=text)], details={}))


def _cut(text: str) -> str:
    if len(text) <= TEXT_CHARS:
        return text
    cut = text[:TEXT_CHARS]
    end = cut.rfind("\n")
    return (cut[:end] if end > TEXT_CHARS // 2 else cut).rstrip() + " …"


def _visible(text: str) -> str:
    """`text` without control or format characters, but for line breaks and tabs."""
    return "".join(
        char for char in text if char in "\n\t" or unicodedata.category(char) not in ("Cc", "Cf")
    )


def _web_link(link: str) -> str:
    link = link.strip()
    if len(link) > LINK_CHARS or not link.isprintable() or not link.isascii():
        return ""
    if any(char.isspace() or char == "\\" for char in link):
        return ""
    try:
        parts = urlsplit(link)
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        return ""
    return link


__all__ = [
    "ATTACH",
    "ATTACHED",
    "ATTACH_SCHEMA",
    "ID",
    "MAX_ATTACH",
    "PATH_CHARS",
    "REFS",
    "Accept",
    "Filter",
    "RefError",
    "RefItem",
    "RefTable",
    "TEXT_CHARS",
    "listing",
    "ref_details",
    "with_refs",
]
