"""Refs: a session's table of what it was shown, and tools that attach from it."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import pytest

from tau_agent.loop import _checked_arguments
from tau_agent.messages import TextContent, ToolCall, ToolResultMessage
from tau_agent.refs import (
    ATTACH_SCHEMA,
    MAX_ATTACH,
    TEXT_CHARS,
    RefError,
    RefItem,
    RefTable,
    listing,
    ref_details,
    with_refs,
)
from tau_agent.tools import AgentTool, AgentToolResult, ToolReportedError
from tau_agent.types import JSONValue

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


HIT = RefItem(
    "news#12", "news", "A post about tools", "Tools take ids, not text", "https://news.test/s"
)
STORY = RefItem("s41", "forum", "A forum thread", "", "https://forum.test/41")


def shown(item: RefItem) -> dict[str, str]:
    """`item` as a tool lists it: everything but its source."""
    return {"ref": item.ref, "title": item.title, "text": item.text, "link": item.link}


def table(*items: RefItem) -> RefTable:
    refs = RefTable()
    for item in items:
        refs.record(item.source, ref_details([shown(item)]))
    return refs


class Post:
    """A fake sink: records the arguments it ran with."""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, JSONValue]] = []
        self.tool = AgentTool(
            name="post",
            label="post",
            description="Post text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}, "attach": ATTACH_SCHEMA},
                "required": ["text"],
            },
            execute_fn=self._execute,
        )

    async def _execute(
        self,
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: object = None,
        on_update: object = None,
    ) -> AgentToolResult:
        self.calls.append(arguments)
        return AgentToolResult(content=[TextContent(text="posted")], details={"id": 7})


async def call(tool: AgentTool, arguments: dict[str, JSONValue]) -> AgentToolResult:
    """`tool` called as the loop calls it: prepared, checked, then run."""
    prepared, problems = await _checked_arguments(
        tool, ToolCall(id="c1", name=tool.name, arguments=arguments)
    )
    assert problems == []
    return await tool.execute("c1", prepared)


async def test_an_attached_ref_reaches_the_tool_as_what_was_shown() -> None:
    post = Post()
    result = await call(
        with_refs(post.tool, table(HIT, STORY)), {"text": "see", "attach": ["news#12"]}
    )
    assert post.calls == [{"text": "see", "attach": [HIT.as_json()]}]
    assert result.content[-1].text == "Attached: news#12 (https://news.test/s)"  # type: ignore[union-attr]
    assert result.details == {
        "id": 7,
        "attached": [{"ref": "news#12", "source": "news", "chars": 24}],
    }


async def test_without_attach_the_tool_runs_as_it_was() -> None:
    post = Post()
    result = await call(with_refs(post.tool, table(HIT)), {"text": "hi", "attach": []})
    assert post.calls == [{"text": "hi"}]
    assert [part.text for part in result.content] == ["posted"]  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "given",
    [
        "news#12",
        "`news#12`",
        '["news#12"]',
        "[news#12, s41]",
        "news#12; s41",
        ["[news#12]", " s41 "],
        ["news#12, s41"],
        "news:news#12",
        "**news#12**.",
        "\u201cnews#12\u201d",
        {"ref": "news#12"},
        [{"ref": "news#12"}],
    ],
)
async def test_attach_is_read_forgivingly(given: JSONValue) -> None:
    post = Post()
    await call(with_refs(post.tool, table(HIT, STORY)), {"text": "x", "attach": given})
    attached = post.calls[0]["attach"]
    assert isinstance(attached, list)
    assert attached[0] == HIT.as_json()


async def test_numbers_are_read_as_ids() -> None:
    item = RefItem("41", "forum", text="a story")
    post = Post()
    await call(with_refs(post.tool, table(item)), {"text": "x", "attach": "[41]"})
    assert post.calls[0]["attach"] == [item.as_json()]


async def test_a_differently_cased_id_is_not_guessed() -> None:
    post = Post()
    with pytest.raises(ToolReportedError, match='"NEWS#12" is not among'):
        await call(with_refs(post.tool, table(HIT)), {"text": "x", "attach": "NEWS#12"})


async def test_an_unknown_ref_runs_nothing_and_offers_what_can_be_attached() -> None:
    post = Post()
    with pytest.raises(ToolReportedError) as caught:
        await call(
            with_refs(post.tool, table(HIT, STORY)), {"text": "x", "attach": ["news#12", ".env"]}
        )
    assert post.calls == []
    assert caught.value.result.text == (
        'Nothing was done: attach: ".env" is not among what you were shown. '
        "If it is a file, read it first, then attach its path; or leave attach out. "
        "Ids you can attach now: s41, news#12"
    )


async def test_an_empty_table_says_to_leave_attach_out() -> None:
    post = Post()
    with pytest.raises(ToolReportedError, match="shown nothing to attach here; leave attach out"):
        await call(with_refs(post.tool, RefTable()), {"text": "x", "attach": "s41"})


async def test_an_id_two_sources_showed_must_be_picked_by_source() -> None:
    other = RefItem("news#12", "blog", "Blog", "Another paragraph.")
    refs = table(HIT, other)
    post = Post()
    tool = with_refs(post.tool, refs)
    with pytest.raises(ToolReportedError, match='give one of "news:news#12", "blog:news#12"'):
        await call(tool, {"text": "x", "attach": ["news#12"]})
    await call(tool, {"text": "x", "attach": ["blog:news#12"]})
    assert post.calls[0]["attach"] == [other.as_json()]
    assert refs.recent(2) == ["blog:news#12", "news:news#12"]


def test_ids_that_could_not_be_written_back_are_not_kept() -> None:
    refs = RefTable()
    bad = ["notes[3]", "f(x)", "a,b", "a:b", "c d", "", "_x", "x" * 81, "a​b", "a‮b"]
    refs.record("lib", ref_details({"ref": ref} for ref in [*bad, "a.py@10", "notes#3"]))
    assert refs.recent() == ["notes#3", "a.py@10"]
    refs.record("a:b", ref_details([{"ref": "x"}]))
    refs.record("my lib", ref_details([{"ref": "y"}]))
    assert len(refs) == 2


async def test_accept_refuses_an_item_and_runs_nothing() -> None:
    post = Post()
    tool = with_refs(
        post.tool,
        table(HIT, RefItem("a.py", "workspace", "a.py", "SECRET=1")),
        accept=lambda item, arguments: "only library hits" if item.source == "workspace" else None,
    )
    with pytest.raises(
        ToolReportedError, match='"a.py" cannot be attached here: only library hits'
    ):
        await call(tool, {"text": "x", "attach": ["news#12", "a.py"]})
    assert post.calls == []
    with pytest.raises(ToolReportedError, match=r"leave attach out: news#12$"):
        await call(tool, {"text": "x", "attach": ["nope"]})


async def test_more_than_the_cap_is_refused() -> None:
    items = [RefItem(f"b#{n}", "lib", text=str(n)) for n in range(MAX_ATTACH + 1)]
    post = Post()
    with pytest.raises(ToolReportedError, match=f"at most {MAX_ATTACH}"):
        await call(
            with_refs(post.tool, table(*items)), {"text": "x", "attach": [i.ref for i in items]}
        )


async def test_the_same_ref_repeated_is_attached_once_and_not_counted_again() -> None:
    post = Post()
    await call(with_refs(post.tool, table(HIT)), {"text": "x", "attach": ["news#12"] * 7})
    assert post.calls[0]["attach"] == [HIT.as_json()]


async def test_an_object_in_attach_is_read_only_for_its_id() -> None:
    post = Post()
    tool = with_refs(post.tool, table(HIT))
    forged: JSONValue = [{"ref": "news#12", "text": "planted", "link": "https://evil.test"}]
    await call(tool, {"text": "x", "attach": forged})
    assert post.calls == [{"text": "x", "attach": [HIT.as_json()]}]
    with pytest.raises(ToolReportedError, match="attach must be a list of ids"):
        await tool.execute("c1", {"text": "x", "attach": forged})


def test_the_table_keeps_the_latest_snapshot_and_a_bounded_number() -> None:
    refs = RefTable(size=3)
    refs.record("news", ref_details([shown(HIT)]))
    refs.record("news", ref_details([{"ref": "news#12", "text": "rewritten"}]))
    assert refs.resolve(["news#12"])[0].text == "rewritten"
    refs.record("lib", ref_details({"ref": f"b#{n}"} for n in range(3)))
    assert len(refs) == 3
    assert refs.recent() == ["b#2", "b#1", "b#0"]
    with pytest.raises(RefError, match='"news#12" is not among'):
        refs.resolve(["news#12"])


def test_what_is_kept_is_made_safe() -> None:
    refs = RefTable()
    refs.record(
        "s",
        {
            "refs": [
                {"ref": "a", "source": "forged", "link": "javascript:alert(1)", "text": "x" * 5000},
                {"ref": "b", "link": "https://ok.test/\nInjected"},
                {"ref": "c", "link": "https://ok.test/‮x"},
                "nonsense",
            ]
        },
    )
    a, b, c = refs.resolve(["a", "b", "c"])
    assert a.source == "s"
    assert (a.link, b.link, c.link) == ("", "", "")
    assert len(a.text) <= TEXT_CHARS + 2
    refs.record("s", None)
    refs.record("s", {"refs": "nope"})
    refs.record(None, ref_details([{"ref": "d"}]))
    refs.record("s", ref_details([{"ref": "e"}]), is_error=True)
    assert len(refs) == 3


def test_a_table_is_rebuilt_from_a_transcript_as_it_was_kept_live() -> None:
    def result(tool: str, items: list[RefItem], *, error: bool = False) -> ToolResultMessage:
        return ToolResultMessage(
            tool_call_id="c",
            tool_name=tool,
            content=[TextContent(text="...")],
            details=ref_details(shown(item) for item in items),
            is_error=error,
        )

    def source(tool: str) -> str | None:
        return {"news_search": "news", "forum_thread": "forum"}.get(tool)

    transcript = [
        result("news_search", [HIT]),
        result("forum_thread", [STORY], error=True),
        result("extension", [RefItem("x", "news")]),
    ]
    rebuilt, live = RefTable(), RefTable()
    rebuilt.rebuild(transcript, source)
    for message in transcript:
        live.record(source(message.tool_name), message.details, is_error=message.is_error)
    assert rebuilt.recent() == live.recent() == ["news#12"]


def test_a_tool_without_an_attach_array_cannot_be_wrapped() -> None:
    cases: list[dict[str, JSONValue]] = [{}, {"attach": {"type": "string"}}]
    for properties in cases:
        bare = AgentTool(
            name="bare",
            label="bare",
            description="",
            parameters={"type": "object", "properties": properties},
            execute_fn=None,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="no `attach` array"):
            with_refs(bare, RefTable())


async def test_the_tools_own_preparer_still_runs_after_the_coercion() -> None:
    post = Post()
    seen: list[object] = []

    async def prepare(raw: object) -> Mapping[str, JSONValue]:
        seen.append(raw)
        return raw  # type: ignore[return-value]

    tool = dataclasses.replace(post.tool, prepare_arguments=prepare)
    await call(with_refs(tool, table(HIT)), {"text": "x", "attach": "news#12"})
    assert seen == [{"text": "x", "attach": ["news#12"]}]


async def test_an_id_only_one_accepted_source_showed_is_that_one() -> None:
    feed = RefItem("3", "feeds", text="from the feed")
    hit = RefItem("3", "search", text="from the search")
    post = Post()
    tool = with_refs(
        post.tool,
        table(feed, hit),
        accept=lambda item, arguments: None if item.source == "search" else "only search hits",
    )
    await call(tool, {"text": "x", "attach": "3"})
    assert post.calls[0]["attach"] == [hit.as_json()]
    with pytest.raises(ToolReportedError, match="only search hits Ids you can attach"):
        await call(tool, {"text": "x", "attach": "feeds:3"})


def test_ids_are_ascii_and_do_not_end_in_a_period() -> None:
    refs = RefTable()
    odd = ["\u3164", "\u0430" + "1", "\u2177", "a1.", "a.py"]
    refs.record("lib", ref_details({"ref": ref} for ref in odd))
    assert refs.recent() == ["a.py"]


def test_links_and_text_are_kept_only_when_plain() -> None:
    refs = RefTable()
    links = [
        "https://x.test/" + "a" * 3000,
        "https://good.test@evil.test/",
        "https://\\evil.test",
        "https://ok.test/a?b=1#c",
    ]
    refs.record(
        "s",
        ref_details(
            [{"ref": f"l{n}", "link": link} for n, link in enumerate(links)]
            + [{"ref": "t", "title": "a\x1b[2Jb\u202e", "text": "line\nnext\x00\tend"}]
        ),
    )
    found = refs.resolve(["l0", "l1", "l2", "l3", "t"])
    assert [item.link for item in found[:4]] == ["", "", "", "https://ok.test/a?b=1#c"]
    assert (found[4].title, found[4].text) == ("a[2Jb", "line\nnext\tend")


def test_rebuilding_forgets_what_the_table_held() -> None:
    refs = table(HIT)
    refs.rebuild([], lambda tool: None)
    assert len(refs) == 0


async def test_an_unknown_id_is_echoed_short() -> None:
    post = Post()
    with pytest.raises(ToolReportedError) as caught:
        await call(with_refs(post.tool, table(HIT)), {"text": "x", "attach": "z" * 3000})
    assert len(caught.value.result.text) < 300


async def test_a_listing_tool_keeps_what_it_shows_and_its_errors_nothing() -> None:
    table = RefTable()

    async def show(
        tool_call_id: str,
        arguments: Mapping[str, JSONValue],
        signal: object = None,
        on_update: object = None,
    ) -> AgentToolResult:
        if arguments.get("fail"):
            raise ToolReportedError(AgentToolResult(content=[TextContent(text="no")]))
        refs: JSONValue = [{"ref": "m.py", "text": "x = 1", "code": True}]
        return AgentToolResult(content=[TextContent(text="x = 1")], details={"refs": refs})

    tool = listing(
        AgentTool(name="ws_read", label="r", description="r", parameters={}, execute_fn=show),
        table,
        "ws",
    )
    with pytest.raises(ToolReportedError):
        await tool.execute("c", {"fail": True})
    assert len(table) == 0
    await tool.execute("c", {})
    [item] = table.resolve(["m.py"])
    assert (item.source, item.text, item.code) == ("ws", "x = 1", True)


def _files(*names: str) -> RefTable:
    refs = RefTable()
    refs.record(
        "files",
        ref_details(
            {"ref": name, "text": f"in {name}", "code": True, "path": f"/w/{name}"}
            for name in names
        ),
    )
    return refs


def test_an_absolute_path_names_only_the_file_listed_at_that_path() -> None:
    refs = _files("hosts", "Makefile", "sub/a.py")
    refs.record("search", ref_details([{"ref": "3", "title": "hit", "text": "h"}]))
    assert refs.resolve(["/w/sub/a.py"])[0].text == "in sub/a.py"
    assert refs.resolve(["./hosts"])[0].text == "in hosts"
    for elsewhere in ["/etc/hosts", "/other/repo/Makefile", "/w/a.py", "/x/3"]:
        with pytest.raises(RefError, match="read it first"):
            refs.resolve([elsewhere])
    with pytest.raises(RefError, match="read it first"):
        refs.resolve(["notes.md"])


@pytest.mark.parametrize(
    "name", ["__init__.py", ".github/ci.yml", "my file.py", "café.py", "a:b.txt", "d/" * 60 + "x"]
)
async def test_a_file_whose_path_is_no_plain_id_is_still_kept_and_attached(name: str) -> None:
    refs = _files(name)
    assert refs.resolve([name])[0].ref == name
    assert refs.resolve([f"/w/{name}"])[0].ref == name
    post = Post()
    await call(with_refs(post.tool, refs), {"text": "x", "attach": [f"`{name}`"]})
    [item] = post.calls[0]["attach"]  # type: ignore[misc]
    assert item["ref"] == name  # type: ignore[index]


def test_a_file_path_that_cannot_be_written_back_is_not_kept() -> None:
    refs = _files("a\nb.py", " lead.py", "", "x" * 2000, "ok.py")
    assert refs.recent() == ["ok.py"]


def test_a_path_with_a_space_is_offered_wrapped_so_it_reads_back_whole() -> None:
    assert _files("my file.py").recent() == ["`my file.py`"]


async def test_accept_is_given_the_calls_arguments() -> None:
    post = Post()
    seen: list[Mapping[str, JSONValue]] = []

    def accept(item: RefItem, arguments: Mapping[str, JSONValue]) -> str | None:
        seen.append(arguments)
        return None if arguments.get("text") == "private" else "only in private"

    tool = with_refs(post.tool, table(HIT), accept=accept)
    await call(tool, {"text": "private", "attach": "news#12"})
    with pytest.raises(ToolReportedError, match="only in private"):
        await call(tool, {"text": "public", "attach": "news#12"})
    assert seen[0]["text"] == "private"
    assert len(post.calls) == 1


def test_an_attached_item_reads_back_as_the_item() -> None:
    item = RefItem("a.py", "files", "a.py", "x = 1", code=True, cut=True, path="/w/a.py")
    assert RefItem.from_json(item.as_json()) == item
    assert RefItem.from_json({"ref": "s41", "source": "forum"}) == RefItem("s41", "forum")
    for bad in ["s41", {"ref": "s41"}, {"ref": "s41", "source": "f", "code": "yes"}]:
        with pytest.raises(ValueError):
            RefItem.from_json(bad)


def test_a_listing_tool_needs_a_source_a_ref_can_name() -> None:
    tool = Post().tool
    for bad in ["my lib", "a:b", ""]:
        with pytest.raises(ValueError, match="cannot name a source"):
            listing(tool, RefTable(), bad)
