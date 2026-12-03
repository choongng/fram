"""Slash-command arguments are parsed, checked and described by their declaration."""

import pytest

from tau_agent.types import JSONValue
from tau_coding.command_args import (
    ON_OFF,
    CommandArgs,
    CommandArgsError,
    CommandParam,
    args_from_json,
    args_to_json,
    enum_values,
    format_usage,
    parse_args,
    usage_lines,
)

THRESHOLD: dict[str, JSONValue] = {
    "anyOf": [
        {"type": "integer", "minimum": 1, "title": "tokens"},
        {"type": "string", "pattern": "^[0-9]+%$", "title": "percent%"},
        {"enum": ["off"]},
    ]
}
AUTOCOMPACT = CommandArgs(
    params=(CommandParam("threshold", THRESHOLD),),
    subcommands={"timed": CommandArgs(params=(CommandParam("state", ON_OFF),))},
)


def test_words_become_values_by_schema() -> None:
    assert parse_args(AUTOCOMPACT, "5000").values == {"threshold": 5000}
    assert parse_args(AUTOCOMPACT, " 80% ").values == {"threshold": "80%"}
    assert parse_args(AUTOCOMPACT, "OFF").values == {"threshold": "off"}
    assert parse_args(AUTOCOMPACT, "").values == {}


def test_a_subcommand_parses_the_rest_by_its_own_declaration() -> None:
    parsed = parse_args(AUTOCOMPACT, "Timed On")
    assert parsed.subcommand == "timed"
    assert parsed.values == {"state": "on"}
    assert parse_args(AUTOCOMPACT, "timed").values == {}


def test_a_bad_word_names_the_values_that_would_do() -> None:
    with pytest.raises(CommandArgsError, match='"threshold" must be tokens or percent% or off'):
        parse_args(AUTOCOMPACT, "lots")
    with pytest.raises(CommandArgsError, match="Unexpected argument 'extra'"):
        parse_args(AUTOCOMPACT, "5000 extra")
    with pytest.raises(CommandArgsError, match="Unexpected argument"):
        parse_args(CommandArgs(), "anything")


def test_rest_many_required_and_options() -> None:
    args = CommandArgs(
        params=(CommandParam("name", required=True), CommandParam("text", rest=True)),
        options=(CommandParam("format", {"enum": ["html", "jsonl"]}),),
    )
    assert parse_args(args, "a  b  c").values == {"name": "a", "text": "b  c"}
    assert parse_args(args, "--format html a").values == {"format": "html", "name": "a"}
    assert parse_args(args, "a --format=JSONL").values == {"name": "a", "format": "jsonl"}
    with pytest.raises(CommandArgsError, match="Missing <name>"):
        parse_args(args, "--format html")
    with pytest.raises(CommandArgsError, match="Unknown option --size"):
        parse_args(args, "--size 3")
    with pytest.raises(CommandArgsError, match="--format needs a value"):
        parse_args(args, "--format")
    many = CommandArgs(params=(CommandParam("names", many=True),))
    assert parse_args(many, "a b").values == {"names": ["a", "b"]}


def test_usage_lines_are_derived() -> None:
    lines = usage_lines("autocompact", AUTOCOMPACT)
    assert lines == ("/autocompact [tokens|percent%|off]", "/autocompact timed [on|off]")
    assert format_usage(lines) == (
        "Usage: /autocompact [tokens|percent%|off]\n       /autocompact timed [on|off]"
    )
    assert usage_lines("tree", CommandArgs()) == ("/tree",)
    assert enum_values(THRESHOLD) == ("off",)


def test_the_declaration_round_trips_through_json() -> None:
    assert args_from_json(args_to_json(AUTOCOMPACT)) == AUTOCOMPACT
    assert args_from_json({}) == CommandArgs()


def test_numbers_are_read_from_ascii_digits_only() -> None:
    for word in ("+5", "4_000", "\u0663", "1e3"):
        with pytest.raises(CommandArgsError, match="must be tokens or percent% or off"):
            parse_args(AUTOCOMPACT, word)
    with pytest.raises(CommandArgsError, match="must be at least 1, got 0"):
        parse_args(AUTOCOMPACT, "0")
    number = CommandArgs(params=(CommandParam("n", {"type": "number"}),))
    assert parse_args(number, "-1.5").values == {"n": -1.5}
    with pytest.raises(CommandArgsError):
        parse_args(number, "nan")


def test_a_dash_word_is_an_option_where_options_are_declared() -> None:
    args = CommandArgs(
        params=(CommandParam("to"),),
        options=(CommandParam("format", {"enum": ["html", "jsonl"]}),),
    )
    with pytest.raises(CommandArgsError, match="Unknown option -x"):
        parse_args(args, "-x")
    with pytest.raises(CommandArgsError, match="--format needs a value"):
        parse_args(args, "--format --to")
    assert parse_args(args, "--FORMAT html out").values == {"format": "html", "to": "out"}
    # Without options a dash word is an ordinary value.
    assert parse_args(CommandArgs(params=(CommandParam("to"),)), "-x").values == {"to": "-x"}
