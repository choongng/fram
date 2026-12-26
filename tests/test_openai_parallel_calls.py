"""Several tool calls in one chat-completions reply, however the server numbers them."""

import json

import pytest

from tau_ai._provider_events import ProviderResponseEndEvent
from tau_ai.openai_compatible import _ChatStreamParser

ABSENT = object()


def _piece(
    index: object = ABSENT, call_id: str | None = None, name: str | None = None, arguments: str = ""
) -> dict[str, object]:
    function: dict[str, object] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    piece: dict[str, object] = {"function": function}
    if index is not ABSENT:
        piece["index"] = index
    if call_id is not None:
        piece["id"] = call_id
    return piece


def _calls(*pieces: dict[str, object]) -> list[tuple[str, str, object]]:
    parser = _ChatStreamParser()
    for piece in pieces:
        parser.feed(json.dumps({"choices": [{"delta": {"tool_calls": [piece]}}]}))
    end = parser.finalize()[-1]
    assert isinstance(end, ProviderResponseEndEvent)
    return [(call.id, call.name, call.arguments) for call in end.message.tool_calls]


TWO = [("a", "read", {"path": "x"}), ("b", "read", {"path": "y"})]


@pytest.mark.parametrize(("first", "second"), [(0, 1), ("0", "1"), (1, 0)])
def test_numbered_calls_may_interleave(first: object, second: object) -> None:
    calls = _calls(
        _piece(first, "a", "read", '{"path":'),
        _piece(second, "b", "read", '{"path":'),
        _piece(first, arguments='"x"}'),
        _piece(second, arguments='"y"}'),
    )
    assert calls == (TWO if first != 1 else TWO[::-1])


@pytest.mark.parametrize("index", [0, None, ABSENT])
def test_calls_that_share_an_index_or_have_none_stay_apart(index: object) -> None:
    calls = _calls(
        _piece(index, "a", "read"),
        _piece(index, arguments='{"path":'),
        _piece(index, arguments='"x"}'),
        _piece(index, "b", "read"),
        _piece(index, arguments='{"path":"y"}'),
    )
    assert calls == TWO


def test_calls_with_no_index_are_joined_by_id() -> None:
    calls = _calls(
        _piece(ABSENT, "a", "read", '{"path":"x"}'),
        _piece(ABSENT, "b", "read", '{"path":'),
        _piece(ABSENT, "a"),
        _piece(ABSENT, "b", arguments='"y"}'),
    )
    assert calls == TWO


def test_a_call_with_no_arguments_ends_where_another_tool_is_named() -> None:
    calls = _calls(_piece(0, "a", "list"), _piece(0, "b", "read", '{"path":"y"}'))
    assert calls == [("a", "list", {}), TWO[1]]


@pytest.mark.parametrize("name", [None, "read"])
def test_a_fresh_id_with_every_piece_is_still_one_call(name: str | None) -> None:
    calls = _calls(
        _piece(0, "a", "read"),
        _piece(0, "b", name, '{"path":'),
        _piece(0, "c", name, '"x"}'),
    )
    assert calls == [("c", "read", {"path": "x"})]
