"""Reasoning that goes round one sentence under a running counter is a loop."""

from __future__ import annotations

import pytest

from tau_coding.reasoning_guard import ReasoningLoopDetector


def _loops(lines: list[str]) -> bool:
    detector = ReasoningLoopDetector()
    return any(detector.feed(f"{line}\n") for line in lines)


@pytest.mark.parametrize(
    "counter", ["Turn {}: ", "{}. ", "{}) ", "- {}: ", "**{}.** ", "Step #{}: "]
)
def test_a_sentence_repeated_under_a_counter_is_a_loop(counter: str) -> None:
    assert _loops([counter.format(n) + "I looked at the note and saved it." for n in range(120)])


def test_two_sentences_taken_in_turn_under_a_counter_are_a_loop() -> None:
    said = ["I looked at the note and saved it.", "Now I will look at the note again."]
    assert _loops([f"Turn {n}: {said[n % 2]}" for n in range(120)])


def test_a_counted_sentence_with_a_filler_line_after_it_is_a_loop() -> None:
    lines = []
    for n in range(80):
        lines += [f"Turn {n}: I looked at the note and saved it.", "Nothing has changed."]
    assert _loops(lines)


def test_a_check_that_finds_the_same_for_every_item_is_not_a_loop() -> None:
    assert not _loops([f"File {n}: nothing here needs to change." for n in range(90)])


def test_a_check_of_many_items_with_a_few_verdicts_is_not_a_loop() -> None:
    verdicts = [
        "this one passes on both of the branches.",
        "this one is skipped without a server.",
        "this one fails and needs a closer look.",
    ]
    assert not _loops([f"Test {n}: {verdicts[n % 3]}" for n in range(200)])


def test_numbered_items_with_their_own_notes_between_them_are_not_a_loop() -> None:
    lines = []
    for n in range(100):
        lines += [f"{n}. This one is fine as it stands.", f"It calls helper_{n * 7} once."]
    assert not _loops(lines)


def test_a_long_numbered_list_of_different_items_is_not_a_loop() -> None:
    names = [f"{a}{b}" for a in "abcdefghij" for b in "klmnopqrst"]
    assert not _loops([f"{n}. Check that {name} is read once." for n, name in enumerate(names)])


@pytest.mark.parametrize(
    "line",
    [
        "| {} | {} | ok |",
        "{} + 1 = {}",
        "Test {}: passed",
        "{}: yes",
        "line {} has {} chars left in it",
    ],
)
def test_rows_that_differ_in_their_numbers_are_not_a_loop(line: str) -> None:
    assert not _loops([line.format(n, n * 7) for n in range(200)])
