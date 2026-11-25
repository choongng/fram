"""The payload codec and the declared types: bounds, strictness, and fuzzing.

The corpus at the bottom is the fixed part of the fuzz suite: truncated,
oversized, deeply nested and tag-laden inputs, each of which must be refused
with a `ProtocolError`. The randomized tests run from fixed seeds.
"""

from __future__ import annotations

import datetime
import decimal
import math
import random
import struct
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NewType

import cbor2
import pytest

from tau_wire.errors import ProtocolError
from tau_wire.payload import (
    TAG_HOSTED,
    TAG_YOURS,
    Hosted,
    Limits,
    Yours,
    check_structure,
    decode_payload,
    encode_payload,
    hosted_in,
    hosted_tag,
    read_capability_tag,
    too_many_items,
    yours_tag,
)
from tau_wire.schema import (
    Capability,
    EncodeError,
    ValidationError,
    check_declarable,
    declare_wire_form,
    from_wire,
    to_wire,
)

Name = NewType("Name", str)
type Json = str | int | float | bool | None | list[Json] | dict[str, Json]


@dataclass(frozen=True, slots=True)
class Leaf:
    name: Name
    kind: Literal["file", "dir"]
    size: int


@dataclass(frozen=True, slots=True)
class Text:
    text: str


@dataclass(frozen=True, slots=True)
class Tree:
    leaves: Sequence[Leaf]
    data: bytes
    ratio: float
    labels: frozenset[str]
    extra: Mapping[str, object]
    pair: tuple[int, str]
    many: tuple[str, ...]
    part: Text | Leaf | None
    details: Json = None
    flag: bool = False


@dataclass(frozen=True, slots=True)
class Positive:
    value: int

    def __post_init__(self) -> None:
        if self.value <= 0:
            raise ValueError("must be positive")


TREE = Tree(
    leaves=[Leaf(Name("a"), "file", 3), Leaf(Name("b"), "dir", 2**64 - 1)],
    data=b"\x00\xff",
    ratio=0.5,
    labels=frozenset({"x", "y"}),
    extra={"n": [1, 2.5, None, {"k": b"v"}], "t": True},
    pair=(-(2**63), "p"),
    many=("m", "n"),
    part=Text("hello"),
    details={"a": [1, "b", None]},
)


def round_trip(value: object, declared: object) -> Any:
    return from_wire(decode_payload(encode_payload(to_wire(value, declared))), declared)


# -- declared types -----------------------------------------------------------


def test_a_value_of_every_supported_shape_survives_the_round_trip() -> None:
    assert round_trip(TREE, Tree) == TREE
    assert round_trip(None, None) is None
    assert round_trip([Leaf(Name("a"), "dir", 0)], list[Leaf]) == [Leaf(Name("a"), "dir", 0)]


def test_a_dataclass_travels_as_a_map_of_all_its_fields() -> None:
    assert to_wire(Leaf(Name("a"), "file", 3), Leaf) == {"name": "a", "kind": "file", "size": 3}


def test_an_int_is_sent_as_a_float_where_a_float_is_declared() -> None:
    sent = to_wire(2, float)

    assert type(sent) is float
    assert round_trip(2, float) == 2.0


@pytest.mark.parametrize(
    ("value", "declared"),
    [
        (True, int),
        (1, bool),
        (1, str),
        ("x", bytes),
        (2**64, int),
        (-(2**63) - 1, int),
        (1.5, int),
        ("other", Literal["file", "dir"]),
        ("abc", Sequence[str]),
        ([1], Sequence[str]),
        ({1: "x"}, Mapping[str, str]),
        ((1,), tuple[int, str]),
        (Text("x"), Leaf),
        ({"a": object()}, object),
        ({"a": {1, 2}}, object),
        (2**70, object),
        (None, int),
    ],
)
def test_a_value_not_of_its_declared_type_cannot_be_sent(value: object, declared: object) -> None:
    with pytest.raises(EncodeError):
        to_wire(value, declared)


@pytest.mark.parametrize(
    ("decoded", "declared"),
    [
        (True, int),
        (1, bool),
        (1, float),
        (2**64, int),
        (-(2**63) - 1, int),
        ("x", bytes),
        (b"x", str),
        ("other", Literal["file", "dir"]),
        ({"name": "a", "kind": "file"}, Leaf),
        ({"name": "a", "kind": "file", "size": 1, "more": 2}, Leaf),
        ({"name": "a", "kind": "file", "sizes": 1}, Leaf),
        ({"name": "a", "kind": "socket", "size": 1}, Leaf),
        ({"name": 1, "kind": "file", "size": 1}, Leaf),
        (["a", 1], Leaf),
        ("abc", Sequence[str]),
        ({"a": 1}, Sequence[int]),
        ([1, "p", 2], tuple[int, str]),
        ([[1]], frozenset[list[int]]),
        ({"value": 0}, Positive),
        (datetime.datetime(2026, 1, 1), object),
        (decimal.Decimal("1.5"), object),
        ({1, 2}, object),
        ((1, 2), object),
        (2**70, object),
        ({"a": [{"b": 2**64}]}, Mapping[str, object]),
        (cbor2.CBORTag(TAG_YOURS, 5), object),
        (cbor2.CBORTag(TAG_YOURS, 5), int),
        (5, Capability),
    ],
)
def test_a_decoded_value_not_of_its_declared_type_is_rejected(
    decoded: object, declared: object
) -> None:
    with pytest.raises(ValidationError):
        from_wire(decoded, declared)


def test_validation_names_the_field_that_failed() -> None:
    with pytest.raises(ValidationError, match=r"Leaf\.size: expected int, got str"):
        from_wire({"name": "a", "kind": "file", "size": "big"}, Leaf)


def test_a_capability_needs_a_connection_in_both_directions() -> None:
    with pytest.raises(EncodeError):
        to_wire(object(), Capability)
    with pytest.raises(ValidationError):
        from_wire(cbor2.CBORTag(TAG_YOURS, 5), Capability)


def test_a_type_the_wire_cannot_carry_is_refused_when_declared() -> None:
    @dataclass
    class Holder:
        when: datetime.datetime

    for declared in (set, complex, dict[int, str], Holder, Sequence[Holder]):
        with pytest.raises(TypeError):
            check_declarable(declared)
    check_declarable(Tree)
    check_declarable(Json)


# -- capability tags ----------------------------------------------------------


def test_capability_tags_carry_an_id_an_interface_and_for_a_sink_a_window() -> None:
    assert (TAG_HOSTED, TAG_YOURS) == (0x74617501, 0x74617502)
    decoded = decode_payload(
        encode_payload([hosted_tag(7, "Process"), hosted_tag(8, "Sink", 4096), yours_tag(9)])
    )

    assert isinstance(decoded, list)
    assert [read_capability_tag(tag) for tag in decoded] == [
        Hosted(7, "Process"),
        Hosted(8, "Sink", 4096),
        Yours(9),
    ]
    assert hosted_in({"a": [decoded, 1]}) == [Hosted(8, "Sink", 4096), Hosted(7, "Process")]


@pytest.mark.parametrize(
    "tag",
    [
        cbor2.CBORTag(TAG_HOSTED, 7),
        cbor2.CBORTag(TAG_HOSTED, [7]),
        cbor2.CBORTag(TAG_HOSTED, [7, "X", 1, 2]),
        cbor2.CBORTag(TAG_HOSTED, ["7", "X"]),
        cbor2.CBORTag(TAG_HOSTED, [7, b"X"]),
        cbor2.CBORTag(TAG_HOSTED, [-1, "X"]),
        cbor2.CBORTag(TAG_HOSTED, [True, "X"]),
        cbor2.CBORTag(TAG_HOSTED, [7, "X", -1]),
        cbor2.CBORTag(TAG_YOURS, "7"),
        cbor2.CBORTag(TAG_YOURS, 2**64),
        cbor2.CBORTag(TAG_YOURS, [7]),
    ],
)
def test_a_malformed_capability_tag_is_refused(tag: cbor2.CBORTag) -> None:
    with pytest.raises(ProtocolError):
        read_capability_tag(tag)
    assert hosted_in([tag]) == []


# -- bounds -------------------------------------------------------------------


def nested_arrays(depth: int) -> bytes:
    return b"\x81" * depth + b"\x00"


def test_nesting_is_bounded() -> None:
    limits = Limits(max_nesting=8)

    assert decode_payload(nested_arrays(8), limits) == [[[[[[[[0]]]]]]]]
    with pytest.raises(ProtocolError, match="nested too deeply"):
        decode_payload(nested_arrays(9), limits)
    with pytest.raises(ProtocolError, match="nested too deeply"):
        decode_payload(b"\xa1\x61a" * 9 + b"\x00", limits)
    with pytest.raises(ProtocolError):
        decode_payload(nested_arrays(1_000_000))


def test_collection_size_is_bounded() -> None:
    limits = Limits(max_collection=4)

    assert decode_payload(encode_payload([1, 2, 3, 4]), limits) == [1, 2, 3, 4]
    with pytest.raises(ProtocolError, match="size bound"):
        decode_payload(encode_payload([1, 2, 3, 4, 5]), limits)
    with pytest.raises(ProtocolError, match="size bound"):
        decode_payload(encode_payload({str(n): n for n in range(5)}), limits)


def test_a_claimed_length_the_payload_cannot_hold_is_refused_without_allocating() -> None:
    hostile = [
        b"\x9b" + struct.pack(">Q", 2**64 - 1),  # an array of 2**64 - 1 items
        b"\x9a" + struct.pack(">I", 900_000) + b"\x00" * 16,
        b"\xbb" + struct.pack(">Q", 2**40),  # a map of 2**40 pairs
        b"\x5b" + struct.pack(">Q", 2**62) + b"abc",  # a byte string of 2**62 bytes
        b"\x7a" + struct.pack(">I", 2**31) + b"abc",
    ]
    tracemalloc.start()
    try:
        for data in hostile:
            with pytest.raises(ProtocolError):
                decode_payload(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1_000_000


DENSE = {"integers": b"\x00", "empty arrays": b"\x80", "empty maps": b"\xa0"}


@pytest.mark.parametrize("item", sorted(DENSE))
def test_decoding_allocates_within_a_fixed_multiple_of_the_payload(item: str) -> None:
    # The densest payloads there are: one byte an item, and an item that is a
    # container of its own costs the decoder the most.
    count = 200_000
    data = b"\x9a" + struct.pack(">I", count) + DENSE[item] * count
    tracemalloc.start()
    try:
        decoded = decode_payload(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert decoded == cbor2.loads(data)
    assert len(decoded) == count  # type: ignore[arg-type]
    assert peak < 160 * len(data)


def groups_of(item: bytes, total: int, each: int = 999_999) -> bytes:
    """An array of arrays, `each` one-byte items in each, `total` bytes of them."""
    group = b"\x9a" + struct.pack(">I", each) + item * each
    count = total // len(group)
    return b"\x9a" + struct.pack(">I", count) + group * count


def test_the_items_of_one_payload_are_bounded_in_all() -> None:
    limits = Limits(max_items=10)

    assert decode_payload(encode_payload([[1, 2], {"a": [3]}, 4, 5]), limits) is not None
    for over in ([[1, 2], {"a": [3]}, 4, 5, 6], [[[[[[[[[[[]]]]]]]]]]], [{"a": 1}] * 4):
        with pytest.raises(ProtocolError, match="too many items"):
            decode_payload(encode_payload(over), limits)
    # No one collection here is over its own bound.
    with pytest.raises(ProtocolError, match="too many items"):
        decode_payload(encode_payload([[0] * 600_000, [0] * 600_000]))


@pytest.mark.parametrize("item", [b"\x80", b"\xa0"])
def test_a_full_frame_of_empty_containers_is_refused_cheaply(item: bytes) -> None:
    # Sixteen million empty containers in groups each under the collection
    # bound: without a bound on the whole they cost a gigabyte to decode.
    data = groups_of(item, 16 * 1024 * 1024)
    tracemalloc.start()
    started = time.perf_counter()
    try:
        with pytest.raises(ProtocolError, match="too many items"):
            decode_payload(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1_000_000
    assert time.perf_counter() - started < 30


@pytest.mark.parametrize("item", [b"\x80", b"\xa0"])
def test_the_most_a_payload_within_the_bounds_costs_to_decode(item: bytes) -> None:
    # As many empty containers as one payload may hold.
    count = Limits().max_items - 1
    data = b"\x9a" + struct.pack(">I", count) + item * count
    tracemalloc.start()
    try:
        decoded = decode_payload(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(decoded) == count  # type: ignore[arg-type]
    assert peak < 160 * 1024 * 1024


def test_a_sender_can_ask_whether_a_payload_has_too_many_items() -> None:
    limits = Limits(max_items=10)

    assert not too_many_items(encode_payload([1, 2, 3]), limits)
    assert not too_many_items(encode_payload(b"x" * 100), limits)
    assert too_many_items(encode_payload([0] * 10), limits)
    assert not too_many_items(encode_payload([0] * 9), limits)


@pytest.mark.parametrize(
    "data",
    [
        b"\xa2\x61a\x01\x61a\x02",
        b"\xa3\x61a\x01\x61b\x02\x61a\x03",
        b"\xa2\x60\x01\x60\x02",
        # The same key in two encodings of its length.
        b"\xa2\x61a\x01\x78\x01a\x02",
        b"\x81\xa2\x61k\x80\x61k\x80",
    ],
)
def test_a_map_with_the_same_key_twice_is_refused(data: bytes) -> None:
    with pytest.raises(ProtocolError, match="same key twice"):
        decode_payload(data)


def test_equal_keys_in_different_maps_are_not_duplicates() -> None:
    value = {"a": {"a": 1, "b": {"a": 2}}, "b": [{"a": 3}, {"a": 4}]}

    assert decode_payload(encode_payload(value)) == value


def test_a_set_with_the_same_member_twice_is_refused() -> None:
    assert from_wire(["a", "b"], frozenset[str]) == frozenset({"a", "b"})
    with pytest.raises(ValidationError, match="same member twice"):
        from_wire(["a", "b", "a"], frozenset[str])


NON_FINITE = [
    b"\xf9\x7c\x00",  # half-precision infinity
    b"\xf9\xfc\x00",
    b"\xf9\x7e\x00",  # half-precision NaN
    b"\xfa\x7f\x80\x00\x00",
    b"\xfa\xff\x80\x00\x00",
    b"\xfa\x7f\xc0\x00\x00",
    b"\xfb\x7f\xf0\x00\x00\x00\x00\x00\x00",
    b"\xfb\xff\xf0\x00\x00\x00\x00\x00\x00",
    b"\xfb\x7f\xf8\x00\x00\x00\x00\x00\x00",
    b"\xfb\x7f\xf0\x00\x00\x00\x00\x00\x01",  # a signalling NaN
    encode_payload([1.5, float("inf")]),
    encode_payload({"a": float("nan")}),
]


@pytest.mark.parametrize("data", NON_FINITE)
def test_a_float_that_is_not_finite_is_refused(data: bytes) -> None:
    with pytest.raises(ProtocolError, match="finite"):
        decode_payload(data)


def test_the_largest_and_smallest_finite_floats_are_accepted() -> None:
    for value in (1.7976931348623157e308, -1.7976931348623157e308, 5e-324, 0.0, -0.0, 65504.0):
        assert decode_payload(encode_payload(value)) == value
    # The largest finite half and single, as bytes: `cbor2` writes doubles.
    assert decode_payload(b"\xf9\x7b\xff") == 65504.0
    assert decode_payload(b"\xfa\x7f\x7f\xff\xff") == pytest.approx(3.4028234663852886e38)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_a_float_that_is_not_finite_cannot_be_sent(value: float) -> None:
    cases: list[tuple[object, object]] = [
        (value, float),
        (value, object),
        ([value], Sequence[float]),
        ({"k": [value]}, Mapping[str, object]),
    ]
    for wrapped, declared in cases:
        with pytest.raises(EncodeError, match="finite"):
            to_wire(wrapped, declared)
    assert math.isfinite(to_wire(1.5, float))  # type: ignore[arg-type]


def test_an_int_too_large_for_a_float_cannot_be_sent() -> None:
    with pytest.raises(EncodeError, match="too large for a float"):
        to_wire(10**400, float)
    with pytest.raises(EncodeError, match="too large for a float"):
        to_wire([1, 10**400], Sequence[float])


@dataclass(frozen=True, slots=True)
class Picky:
    value: int

    def __post_init__(self) -> None:
        if self.value == 1:
            raise KeyError("one")
        if self.value == 2:
            raise ZeroDivisionError
        if self.value == 3:
            raise RuntimeError("three")
        if self.value == 4:
            raise AssertionError("four")


@pytest.mark.parametrize("value", [1, 2, 3, 4])
def test_whatever_a_dataclass_raises_when_built_is_a_validation_error(value: int) -> None:
    assert from_wire({"value": 0}, Picky) == Picky(0)
    with pytest.raises(ValidationError, match="Picky"):
        from_wire({"value": value}, Picky)


def test_an_item_need_not_be_in_its_shortest_encoding() -> None:
    # Five, as one byte and as nine; a one-byte text with a four-byte length.
    assert decode_payload(b"\x1b" + struct.pack(">Q", 5)) == decode_payload(b"\x05") == 5
    assert decode_payload(b"\x7a" + struct.pack(">I", 1) + b"a") == "a"
    assert decode_payload(b"\x99\x00\x01\x00") == [0]


# -- the corpus ---------------------------------------------------------------

VALID = encode_payload(to_wire(TREE, Tree))

CORPUS: dict[str, bytes] = {
    "empty": b"",
    "truncated header argument": b"\x19\x01",
    "truncated text": b"\x65abc",
    "truncated array": b"\x83\x01\x02",
    "truncated map": b"\xa2\x61a\x01\x61b",
    "truncated valid message": VALID[:-1],
    "valid message cut in half": VALID[: len(VALID) // 2],
    "trailing byte": VALID + b"\x00",
    "two items": b"\x01\x02",
    "oversized array claim": b"\x9b" + b"\xff" * 8,
    "oversized map claim": b"\xbb" + b"\xff" * 8,
    "oversized bytes claim": b"\x5b" + b"\xff" * 8,
    "oversized text claim": b"\x7b" + b"\xff" * 8,
    "deeply nested arrays": nested_arrays(100_000),
    "deeply nested maps": b"\xa1\x61a" * 50_000 + b"\x00",
    "deeply nested tags": b"\xda\x74\x61\x75\x02" * 1000 + b"\x00",
    "indefinite array": b"\x9f\x01\xff",
    "indefinite map": b"\xbf\x61a\x01\xff",
    "indefinite bytes": b"\x5f\x41a\xff",
    "indefinite text": b"\x7f\x61a\xff",
    "stray break": b"\xff",
    "reserved additional info": b"\x1c",
    "datetime tag": cbor2.dumps(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)),
    "epoch tag": b"\xc1\x1a\x51\x4b\x67\xb0",
    "bignum tag": cbor2.dumps(2**70),
    "negative bignum tag": cbor2.dumps(-(2**70)),
    "decimal tag": cbor2.dumps(decimal.Decimal("1.5")),
    "set tag": cbor2.dumps({1, 2}),
    "shared reference tags": b"\xd8\x1c\x81\xd8\x1d\x00",
    "self-describing tag": b"\xd9\xd9\xf7\x00",
    "unknown tag": b"\xda\x74\x61\x75\x03\x00",
    "tag chain around a capability": b"\xc6\xc6\xda\x74\x61\x75\x02\x05",
    "undefined": b"\xf7",
    "simple value": b"\xf0",
    "two-byte simple value": b"\xf8\xff",
    "integer map key": b"\xa1\x01\x02",
    "bytes map key": b"\xa1\x41a\x02",
    "array map key": b"\xa1\x80\x02",
    "capability map key": b"\xa1\xda\x74\x61\x75\x02\x05\x02",
    "text that is not UTF-8": b"\x62\xff\xfe",
    "map key that is not UTF-8": b"\xa1\x62\xff\xfe\x00",
}


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_every_corpus_input_is_refused_with_a_protocol_error(name: str) -> None:
    with pytest.raises(ProtocolError):
        decode_payload(CORPUS[name])


def test_structure_check_accepts_what_the_encoder_produces() -> None:
    check_structure(VALID)
    for value in (None, True, 0, -1, 2**64 - 1, -(2**63), 1.5, -0.0, "", b"", [], {}):
        check_structure(encode_payload(value))
        assert decode_payload(encode_payload(value)) == value


# -- fuzzing ------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_arbitrary_bytes_raise_only_protocol_errors(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(2000):
        data = rng.randbytes(rng.randrange(64))
        try:
            decoded = decode_payload(data)
        except ProtocolError:
            continue
        for declared in (Tree, object, Sequence[Leaf], Mapping[str, int]):
            try:
                from_wire(decoded, declared)
            except ValidationError:
                continue


def mutate(rng: random.Random, data: bytes) -> bytes:
    changed = bytearray(data)
    for _ in range(rng.randrange(1, 4)):
        choice = rng.randrange(4)
        at = rng.randrange(len(changed)) if changed else 0
        if choice == 0 and changed:
            changed[at] = rng.randrange(256)
        elif choice == 1 and changed:
            del changed[at : at + rng.randrange(1, 8)]
        elif choice == 2:
            changed[at:at] = rng.randbytes(rng.randrange(1, 8))
        elif changed:
            changed[at] ^= 1 << rng.randrange(8)
    return bytes(changed)


@pytest.mark.parametrize("seed", range(10))
def test_mutated_messages_decode_to_the_declared_type_or_are_refused(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(1500):
        data = mutate(rng, VALID)
        try:
            value = from_wire(decode_payload(data), Tree)
        except ProtocolError:
            continue
        # What passed is a `Tree` in every part, so it can be sent again.
        assert isinstance(value, Tree)
        assert from_wire(decode_payload(encode_payload(to_wire(value, Tree))), Tree) == value


# -- a type with a form of its own --------------------------------------------

OddName = NewType("OddName", str)
declare_wire_form(
    OddName,
    bytes,
    encode=lambda name: name.encode("utf-8", "surrogateescape"),
    decode=lambda data: data.decode("utf-8", "surrogateescape"),
)

Strict = NewType("Strict", str)
declare_wire_form(Strict, bytes, encode=str.encode, decode=bytes.decode)


@dataclass(frozen=True)
class Named:
    name: OddName
    others: tuple[OddName, ...]
    maybe: OddName | None = None


def test_a_declared_form_carries_what_its_base_type_cannot() -> None:
    odd = OddName("caf\udce9")
    # Refused as any value the wire cannot carry is, and not by the codec's own error.
    with pytest.raises(EncodeError, match="not Unicode") as refused:
        encode_payload(to_wire(odd, str))
    assert not isinstance(refused.value, UnicodeError)

    value = Named(odd, (OddName("plain"), odd))
    sent = to_wire(value, Named)
    assert sent == {"name": b"caf\xe9", "others": [b"plain", b"caf\xe9"], "maybe": None}
    assert from_wire(decode_payload(encode_payload(sent)), Named) == value
    check_declarable(Named)
    check_declarable(Mapping[str, OddName | None])


def test_a_declared_form_refuses_what_it_cannot_convert() -> None:
    with pytest.raises(EncodeError):
        to_wire(5, OddName)
    with pytest.raises(EncodeError):
        to_wire("caf\udce9", Strict)
    # The text the base type would have been is not the form.
    with pytest.raises(ValidationError):
        from_wire("plain", OddName)
    with pytest.raises(ValidationError):
        from_wire(b"caf\xe9", Strict)
    with pytest.raises(ValidationError):
        from_wire(5, OddName)
    with pytest.raises(TypeError):
        declare_wire_form(NewType("Bad", str), complex, encode=str, decode=str)
