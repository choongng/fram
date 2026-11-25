"""Declared types, and the conversion of values to and from what travels.

A message is plain data shaped by a declared type: the parameter types of a
method, its return type, the item type of a stream. `to_wire` turns a value of
a declared type into what the payload codec encodes, and `from_wire` checks a
decoded payload against the type and builds the value. Both are strict by
exact type. `from_wire` rejects what the type does not describe: a `bool`
where an `int` is declared, an integer outside 64 bits, a map with a key the
dataclass does not have or without one it has, a capability where data is
declared.

What a declared type may be:

- ``None``, `bool`, `int`, `float`, `str`, `bytes`. A float is finite: there
  is no infinity and no NaN on the wire, in either direction;
- a `Literal` of strings, integers or booleans, and a `NewType` of any of these;
- a `NewType` given a form of its own with `declare_wire_form`, for values
  the type it is made from cannot carry;
- a dataclass, which travels as a map from field name to value, every field
  present;
- ``Sequence[T]`` and ``list[T]`` (an array, decoded as a list),
  ``tuple[T, ...]`` and ``tuple[A, B]`` (an array, decoded as a tuple),
  ``frozenset[T]`` (an array with no member twice, decoded as a frozenset);
- ``Mapping[str, T]`` and ``dict[str, T]``;
- a union of these, tried in the order written;
- `object` or `Any`: any plain data, which is the JSON values and `bytes`;
- a capability type: an interface, a sink, or `Capability`. These are handed to
  the `CapabilityCodec` the caller supplies, because what they turn into
  depends on the connection.
"""

from __future__ import annotations

import dataclasses
import math
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any, Literal, Protocol, Union, get_args, get_origin

import cbor2

from tau_wire.errors import ProtocolError, WireError

INT_MIN = -(2**63)
INT_MAX = 2**64 - 1


class EncodeError(WireError, TypeError):
    """A value given to the wire is not of its declared type. The caller's bug."""


class ValidationError(ProtocolError):
    """A decoded message is not of its declared type. The peer's fault."""


class Capability:
    """Declares "a capability of any interface", as `Welcome.root` is.

    It is sent as `Served(obj, spec)` and decodes to a `RemoteRef`, for the
    receiver to bind to the interface it asked for with `spec.stub(ref)`.
    """


class CapabilityCodec(Protocol):
    """What a connection does with the capability positions of a message."""

    def encode_capability(self, value: object, declared: object) -> cbor2.CBORTag: ...

    def decode_capability(self, tag: cbor2.CBORTag, declared: object) -> object: ...


_capability_types: set[object] = {Capability}


def declare_capability_type(cls: object) -> None:
    """Make a class, or the origin of a generic one, a capability position."""
    _capability_types.add(cls)
    _shape.cache_clear()


_wire_forms: dict[object, tuple[object, Any, Any]] = {}


def declare_wire_form(
    declared: object,
    wire_type: object,
    *,
    encode: Callable[[Any], object],
    decode: Callable[[Any], object],
) -> None:
    """Have values of `declared`, a `NewType`, travel as `wire_type`.

    `encode` turns a value into one of `wire_type`, and `decode` turns that
    back. Either may raise for a value it cannot take: from `encode` that is
    an `EncodeError`, and from `decode` a `ValidationError`. Both ends must
    make the same declaration, before the type is first used.
    """
    _shape(wire_type)
    _wire_forms[declared] = (wire_type, encode, decode)
    _shape.cache_clear()


def is_capability_type(declared: object) -> bool:
    return declared in _capability_types or get_origin(declared) in _capability_types


@dataclasses.dataclass(frozen=True, slots=True)
class _Shape:
    kind: str
    declared: object = None
    parts: tuple[Any, ...] = ()


@cache
def _shape(declared: Any) -> _Shape:
    """Work out, once per type, how values of it are converted."""
    if declared is None or declared is type(None):
        return _Shape("none")
    if declared in (bool, int, float, str, bytes):
        return _Shape("primitive", declared)
    if declared is object or declared is Any:
        return _Shape("plain")
    if is_capability_type(declared):
        return _Shape("capability", declared)
    if isinstance(declared, typing.TypeAliasType):
        # Resolved when used, so that an alias may name itself.
        return _Shape("alias", declared)
    if declared in _wire_forms:
        return _Shape("form", declared, _wire_forms[declared])
    if isinstance(declared, typing.NewType):
        return _shape(declared.__supertype__)
    origin = get_origin(declared)
    arguments = get_args(declared)
    if origin is Literal:
        if not all(type(value) in (str, int, bool) for value in arguments):
            raise TypeError(f"unsupported Literal on the wire: {declared!r}")
        return _Shape("literal", declared, arguments)
    if origin is Union or origin is types.UnionType:
        return _Shape("union", declared, arguments)
    if dataclasses.is_dataclass(declared) and isinstance(declared, type):
        hints = typing.get_type_hints(declared)
        fields = tuple((field.name, hints[field.name]) for field in dataclasses.fields(declared))
        return _Shape("dataclass", declared, fields)
    if origin in (list, Sequence) and len(arguments) == 1:
        return _Shape("list", declared, arguments)
    if origin is tuple and len(arguments) == 2 and arguments[1] is Ellipsis:
        return _Shape("tuple_of", declared, arguments[:1])
    if origin is tuple and arguments:
        return _Shape("tuple", declared, arguments)
    if origin is frozenset and len(arguments) == 1:
        return _Shape("frozenset", declared, arguments)
    if origin in (dict, Mapping) and len(arguments) == 2 and arguments[0] is str:
        return _Shape("map", declared, arguments[1:])
    raise TypeError(f"type cannot be declared on the wire: {declared!r}")


def check_declarable(declared: object) -> None:
    """Raise `TypeError` unless `declared`, and all it is made of, can travel."""
    seen: set[object] = set()
    pending = [declared]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        shape = _shape(current)
        if shape.kind == "alias":
            pending.append(typing.cast(typing.TypeAliasType, current).__value__)
        elif shape.kind == "dataclass":
            pending.extend(field_type for _, field_type in shape.parts)
        elif shape.kind in ("union", "list", "tuple_of", "tuple", "frozenset", "map"):
            pending.extend(shape.parts)


def _name(declared: object) -> str:
    return getattr(declared, "__name__", None) or repr(declared)


def _is_int(value: object) -> bool:
    return type(value) is int and INT_MIN <= value <= INT_MAX


# -- encoding -----------------------------------------------------------------


def to_wire(value: object, declared: object, capabilities: CapabilityCodec | None = None) -> object:
    """Turn `value` into what the payload codec encodes, or raise `EncodeError`."""
    shape = _shape(declared)
    kind = shape.kind
    if kind == "none":
        if value is None:
            return None
    elif kind == "primitive":
        expected = shape.declared
        if expected is float and type(value) is int:
            try:
                return float(value)
            except OverflowError:
                raise EncodeError("integer is too large for a float") from None
        if expected is bytes and isinstance(value, (bytearray, memoryview)):
            return bytes(value)
        if expected is int:
            if _is_int(value):
                return value
        elif expected is float:
            if type(value) is float:
                return _finite(value)
        elif type(value) is expected:
            return value
    elif kind == "literal":
        if any(value == allowed and type(value) is type(allowed) for allowed in shape.parts):
            return value
    elif kind == "plain":
        return _plain_to_wire(value)
    elif kind == "alias":
        return to_wire(value, typing.cast(Any, declared).__value__, capabilities)
    elif kind == "form":
        wire_type, encode, _ = shape.parts
        try:
            carried = encode(value)
        except Exception as error:
            raise EncodeError(f"cannot send {type(value).__name__} as {_name(declared)}") from error
        return to_wire(carried, wire_type, capabilities)
    elif kind == "capability":
        if capabilities is None:
            raise EncodeError("a capability cannot be sent without a connection")
        return capabilities.encode_capability(value, declared)
    elif kind == "union":
        for arm in shape.parts:
            try:
                return to_wire(value, arm, capabilities)
            except EncodeError:
                continue
    elif kind == "dataclass":
        if type(value) is shape.declared:
            encoded = {}
            for name, field_type in shape.parts:
                try:
                    encoded[name] = to_wire(getattr(value, name), field_type, capabilities)
                except EncodeError as error:
                    raise EncodeError(f"{_name(declared)}.{name}: {error}") from None
            return encoded
    elif kind in ("list", "tuple_of", "frozenset"):
        accepted: tuple[type, ...] = (
            (frozenset, set) if kind == "frozenset" else (list, tuple, Sequence)
        )
        if isinstance(value, accepted) and not isinstance(value, (str, bytes, bytearray)):
            members: Any = value
            items = [to_wire(item, shape.parts[0], capabilities) for item in members]
            if kind == "frozenset":
                # Sets have no order of their own; a stable one keeps equal
                # values equal on the wire.
                items.sort(key=repr)
            return items
    elif kind == "tuple":
        if isinstance(value, tuple) and len(value) == len(shape.parts):
            return [
                to_wire(item, part, capabilities)
                for item, part in zip(value, shape.parts, strict=True)
            ]
    elif kind == "map" and isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {key: to_wire(item, shape.parts[0], capabilities) for key, item in value.items()}
    raise EncodeError(f"expected {_name(declared)}, got {type(value).__name__}")


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise EncodeError("a float on the wire must be finite")
    return value


def _plain_to_wire(value: object) -> object:
    if value is None or type(value) in (bool, str, bytes):
        return value
    if type(value) is float:
        return _finite(value)
    if type(value) is int:
        if _is_int(value):
            return value
        raise EncodeError("integer does not fit in 64 bits")
    if isinstance(value, (list, tuple)):
        return [_plain_to_wire(item) for item in value]
    if isinstance(value, Mapping):
        if not all(type(key) is str for key in value):
            raise EncodeError("plain data maps must have text keys")
        return {key: _plain_to_wire(item) for key, item in value.items()}
    raise EncodeError(f"not plain data: {type(value).__name__}")


# -- decoding -----------------------------------------------------------------


def from_wire(value: object, declared: object, capabilities: CapabilityCodec | None = None) -> Any:
    """Check a decoded payload against `declared` and build the value.

    Raises `ValidationError`, and nothing else, for a payload that does not fit.
    """
    shape = _shape(declared)
    kind = shape.kind
    if kind == "none":
        if value is None:
            return None
    elif kind == "primitive":
        if shape.declared is int:
            if _is_int(value):
                return value
        elif type(value) is shape.declared:
            return value
    elif kind == "literal":
        if any(value == allowed and type(value) is type(allowed) for allowed in shape.parts):
            return value
    elif kind == "plain":
        _check_plain(value)
        return value
    elif kind == "alias":
        return from_wire(value, typing.cast(Any, declared).__value__, capabilities)
    elif kind == "form":
        wire_type, _, decode = shape.parts
        carried = from_wire(value, wire_type, capabilities)
        try:
            return decode(carried)
        except Exception:
            raise ValidationError(f"not a {_name(declared)}") from None
    elif kind == "capability":
        if isinstance(value, cbor2.CBORTag):
            if capabilities is None:
                raise ValidationError("a capability arrived where there is no connection")
            return capabilities.decode_capability(value, declared)
    elif kind == "union":
        for arm in shape.parts:
            try:
                return from_wire(value, arm, capabilities)
            except ValidationError:
                continue
    elif kind == "dataclass":
        if type(value) is dict:
            return _dataclass_from_wire(value, shape, capabilities)
    elif kind in ("list", "tuple_of", "frozenset"):
        if type(value) is list:
            items = [from_wire(item, shape.parts[0], capabilities) for item in value]
            if kind == "list":
                return items
            if kind == "tuple_of":
                return tuple(items)
            try:
                members = frozenset(items)
            except TypeError:
                raise ValidationError("set members must be hashable") from None
            if len(members) != len(items):
                raise ValidationError("a set has the same member twice")
            return members
    elif kind == "tuple":
        if type(value) is list and len(value) == len(shape.parts):
            return tuple(
                from_wire(item, part, capabilities)
                for item, part in zip(value, shape.parts, strict=True)
            )
    elif kind == "map" and type(value) is dict:
        return {key: from_wire(item, shape.parts[0], capabilities) for key, item in value.items()}
    raise ValidationError(f"expected {_name(declared)}, got {type(value).__name__}")


def _dataclass_from_wire(
    value: dict[str, object], shape: _Shape, capabilities: CapabilityCodec | None
) -> object:
    cls = typing.cast(type, shape.declared)
    if len(value) != len(shape.parts):
        raise ValidationError(f"{cls.__name__}: wrong set of fields")
    built = {}
    for name, field_type in shape.parts:
        if name not in value:
            raise ValidationError(f"{cls.__name__}: wrong set of fields")
        try:
            built[name] = from_wire(value[name], field_type, capabilities)
        except ValidationError as error:
            raise ValidationError(f"{cls.__name__}.{name}: {error}") from None
    try:
        return cls(**built)
    except Exception as error:
        # A dataclass that checks itself, as `ExecSpec` does, has the last word,
        # whatever it raises: the peer chose the values it was built from.
        raise ValidationError(f"{cls.__name__}: {type(error).__name__}: {error}") from None


def _check_plain(value: object) -> None:
    """Accept the JSON values and `bytes`; the nesting was bounded at decoding."""
    pending = [value]
    while pending:
        item = pending.pop()
        if item is None or type(item) in (bool, float, str, bytes):
            continue
        if type(item) is int:
            if not _is_int(item):
                raise ValidationError("integer does not fit in 64 bits")
        elif type(item) is list:
            pending.extend(item)
        elif type(item) is dict:
            pending.extend(item.values())
        else:
            raise ValidationError(f"not plain data: {type(item).__name__}")


__all__ = [
    "Capability",
    "CapabilityCodec",
    "EncodeError",
    "ValidationError",
    "check_declarable",
    "declare_capability_type",
    "from_wire",
    "is_capability_type",
    "to_wire",
]
