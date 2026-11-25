"""The payload codec: CBOR through `cbor2`, behind a bounded structural check.

A payload is one CBOR item. `decode_payload` checks its structure before
`cbor2` is given it, so that what a hostile peer can make the decoder do is
bounded by the frame, not by the claims inside it:

- the item is exactly the payload, with nothing after it;
- nesting is at most `Limits.max_nesting` deep and no array or map claims more
  entries than `Limits.max_collection`, or more than the bytes left could hold;
- the payload holds at most `Limits.max_items` items in all, counting every
  array, map, tag, key and value, because the smallest items (an empty array
  is one byte) cost the decoder far more memory than they cost the sender;
- strings, arrays and maps have definite lengths;
- map keys are text strings, and no map has the same key twice;
- the only tags are the two capability tags;
- the only simple values are false, true and null;
- floats are finite.

An item need not be in its shortest encoding: the length 5 written in nine
bytes is accepted, and decodes as the same value.

The check walks the bytes once and builds no values. What it allocates is its
nesting stack and, for each map still open, the keys seen so far, which is
less than the payload. What passes is a subset of
CBOR that `cbor2` decodes into `None`, `bool`, `int`, `float`, `str`, `bytes`,
`list`, `dict` with `str` keys, and `cbor2.CBORTag` for a capability. It is the
declared types (`tau_wire.schema`) that say whether those values are the right
ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import cbor2

from tau_wire.errors import ProtocolError
from tau_wire.schema import EncodeError

TAG_HOSTED = 0x74617501
"""``[id, interface]``: "I host this object; you may call it." A sink adds its window."""
TAG_YOURS = 0x74617502
"""``id``: "This is one of yours that I hold." """
CAPABILITY_TAGS = frozenset({TAG_HOSTED, TAG_YOURS})


@dataclass(frozen=True, slots=True)
class Limits:
    """Bounds on what one payload may hold."""

    max_nesting: int = 64
    """Arrays, maps and tags inside one another."""
    max_collection: int = 1_000_000
    """Entries in one array, or pairs in one map."""
    max_items: int = 1_000_000
    """Items in one payload, of every kind and at every depth."""


DEFAULT_LIMITS = Limits()

_ARRAY, _MAP, _TAG = 4, 5, 6
_FALSE, _TRUE, _NULL = 20, 21, 22
# By the additional information of a float: its fraction bits and exponent mask.
_FLOATS = {25: (10, 0x1F), 26: (23, 0xFF), 27: (52, 0x7FF)}


def check_structure(data: bytes, limits: Limits = DEFAULT_LIMITS) -> None:
    """Raise `ProtocolError` unless `data` is one item of the accepted subset."""
    size = len(data)
    position = 0
    # One entry per open container: the items it still needs, and whether it is
    # a map, whose items alternate key and value.
    remaining: list[int] = []
    keys: list[set[bytes] | None] = []
    budget = limits.max_items
    while True:
        if position >= size:
            raise ProtocolError("payload ends inside an item")
        if budget <= 0:
            raise ProtocolError("payload has too many items")
        budget -= 1
        initial = data[position]
        position += 1
        major, info = initial >> 5, initial & 0x1F
        if info < 24:
            argument = info
        elif info < 28:
            width = 1 << (info - 24)
            if position + width > size:
                raise ProtocolError("payload ends inside an item")
            argument = int.from_bytes(data[position : position + width], "big")
            position += width
        elif info == 31:
            raise ProtocolError("indefinite lengths are not accepted")
        else:
            raise ProtocolError("reserved CBOR encoding")

        seen = keys[-1] if remaining and remaining[-1] % 2 == 0 else None
        if seen is not None and major != 3:
            raise ProtocolError("map keys must be text strings")

        opened = 0
        if major in (2, 3):
            if argument > size - position:
                raise ProtocolError("string runs past the end of the payload")
            if seen is not None:
                key = data[position : position + argument]
                if key in seen:
                    raise ProtocolError("map has the same key twice")
                seen.add(key)
            position += argument
        elif major in (_ARRAY, _MAP):
            entries = argument * 2 if major == _MAP else argument
            if argument > limits.max_collection:
                raise ProtocolError("collection is over the size bound")
            # Every entry takes at least a byte, so a claim the remaining bytes
            # cannot hold is refused before anything is built for it.
            if entries > size - position:
                raise ProtocolError("collection runs past the end of the payload")
            opened = entries
            if entries:
                remaining.append(entries)
                keys.append(set() if major == _MAP else None)
        elif major == _TAG:
            if argument not in CAPABILITY_TAGS:
                raise ProtocolError(f"tag {argument} is not accepted")
            opened = 1
            remaining.append(1)
            keys.append(None)
        elif major == 7:
            if info < 24 and info not in (_FALSE, _TRUE, _NULL) or info == 24:
                raise ProtocolError("simple value is not accepted")
            if info >= 25:
                # A float, whose bytes were read as the argument. Infinities
                # and NaNs are the ones with every exponent bit set.
                fraction_bits, exponent = _FLOATS[info]
                if (argument >> fraction_bits) & exponent == exponent:
                    raise ProtocolError("floats must be finite")

        if opened:
            if len(remaining) > limits.max_nesting:
                raise ProtocolError("payload is nested too deeply")
            continue
        while remaining:
            remaining[-1] -= 1
            if remaining[-1]:
                break
            remaining.pop()
            keys.pop()
        if not remaining:
            break
    if position != size:
        raise ProtocolError("payload has bytes after its item")


def decode_payload(data: bytes, limits: Limits = DEFAULT_LIMITS) -> object:
    """Decode one payload into plain values, raising only `ProtocolError`."""
    check_structure(data, limits)
    try:
        return cbor2.loads(data)
    except Exception as error:
        # Whatever `cbor2` makes of bytes that passed the check (text that is
        # not UTF-8 is the known case), the peer sent them.
        raise ProtocolError(f"payload does not decode: {type(error).__name__}") from None


def too_many_items(data: bytes, limits: Limits = DEFAULT_LIMITS) -> bool:
    """Whether a payload this side encoded holds more items than a peer takes.

    A sender asks before it sends, so that a result with too many items is an
    error for one call and not the end of the connection.
    """
    if len(data) <= limits.max_items:
        # Every item takes at least a byte.
        return False
    try:
        check_structure(data, limits)
    except ProtocolError:
        return True
    return False


def encode_payload(value: object) -> bytes:
    """Encode values the schema layer produced. Anything else is a bug here.

    Raises `EncodeError` for text that is not Unicode, such as a file name
    Python could not decode: CBOR text is UTF-8, and has no way to carry it.
    """
    try:
        return cbor2.dumps(value)
    except UnicodeEncodeError as error:
        raise EncodeError(f"text that is not Unicode cannot be sent: {error}") from None


def hosted_tag(capability_id: int, interface: str, window: int | None = None) -> cbor2.CBORTag:
    """The tag for an object this side hosts."""
    content: list[object] = [capability_id, interface]
    if window is not None:
        content.append(window)
    return cbor2.CBORTag(TAG_HOSTED, content)


def yours_tag(capability_id: int) -> cbor2.CBORTag:
    """The tag for an object the receiver hosts."""
    return cbor2.CBORTag(TAG_YOURS, capability_id)


@dataclass(frozen=True, slots=True)
class Hosted:
    """A decoded `TAG_HOSTED`: the sender hosts this, and granted one reference."""

    capability_id: int
    interface: str
    window: int | None = None


@dataclass(frozen=True, slots=True)
class Yours:
    """A decoded `TAG_YOURS`: one of the receiver's own objects."""

    capability_id: int


_U64_MAX = 2**64 - 1


def _is_id(value: object) -> bool:
    return type(value) is int and 0 <= value <= _U64_MAX


def read_capability_tag(tag: cbor2.CBORTag) -> Hosted | Yours:
    """Check the content of a capability tag and return what it says."""
    value = tag.value
    if tag.tag == TAG_YOURS:
        if not _is_id(value):
            raise ProtocolError("malformed capability reference")
        return Yours(value)
    if tag.tag != TAG_HOSTED or not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
        raise ProtocolError("malformed capability descriptor")
    capability_id, interface = value[0], value[1]
    window = value[2] if len(value) == 3 else None
    if (
        not _is_id(capability_id)
        or type(interface) is not str
        or not (window is None or _is_id(window))
    ):
        raise ProtocolError("malformed capability descriptor")
    return Hosted(capability_id, interface, window)


def hosted_in(value: object) -> list[Hosted]:
    """Every well-formed `TAG_HOSTED` in a decoded payload.

    A receiver that rejects a message still owes the sender a release for each
    reference the message granted, and this is how it finds them.
    """
    found: list[Hosted] = []
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, cbor2.CBORTag):
            try:
                read = read_capability_tag(item)
            except ProtocolError:
                continue
            if isinstance(read, Hosted):
                found.append(read)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
    return found


__all__ = [
    "CAPABILITY_TAGS",
    "DEFAULT_LIMITS",
    "TAG_HOSTED",
    "TAG_YOURS",
    "Hosted",
    "Limits",
    "Yours",
    "check_structure",
    "decode_payload",
    "encode_payload",
    "hosted_in",
    "hosted_tag",
    "read_capability_tag",
    "too_many_items",
    "yours_tag",
]
