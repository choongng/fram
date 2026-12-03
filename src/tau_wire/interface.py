"""Interfaces: a `Protocol` declared once, served on one side and called on the other.

`interface(SomeProtocol, methods=...)` reads the named methods' signatures
and gives back an `InterfaceSpec`. From it come the two halves:

- `spec.serve(obj)` is a `Target`: it checks a call's arguments against the
  declared types, runs the method, and encodes the result;
- `spec.stub(ref)` is an object with the same methods, each of which sends
  the call and decodes the reply.

Both halves use the declared types and nothing else. A peer cannot name a
type, and a value that does not fit its declared type is refused before any
of the served object's code runs.

A parameter or result declared as an interface is a capability position: the
object passed there is exported, and the far side receives a stub for it.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast, get_args, get_origin, overload

import cbor2

from tau_wire.connection import Connection, InboundCall, PendingCall, Target
from tau_wire.errors import ProtocolError, RemoteError
from tau_wire.exports import BOOTSTRAP_ID, RemoteRef
from tau_wire.payload import Hosted, Yours, hosted_tag, read_capability_tag, yours_tag
from tau_wire.schema import (
    Capability,
    EncodeError,
    ValidationError,
    check_declarable,
    declare_capability_type,
    from_wire,
    to_wire,
)
from tau_wire.streams import (
    MAX_WINDOW,
    SINK_INTERFACE,
    CallStreams,
    RemoteSink,
    SinkReceiver,
    is_sink_type,
)

_REQUIRED: Any = inspect.Parameter.empty


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    declared: object
    default: object = _REQUIRED


@dataclass(frozen=True, slots=True)
class MethodSpec:
    name: str
    parameters: tuple[Parameter, ...]
    result: object
    signature: inspect.Signature


@dataclass(frozen=True, eq=False)
class InterfaceSpec[P]:
    """A declared interface. Make one with `interface`."""

    name: str
    protocol: type[P]
    methods: Mapping[str, MethodSpec]
    to_error: Callable[[Exception], RemoteError | None] | None = None
    from_error: Callable[[RemoteError], BaseException | None] | None = None
    _stub_class: type[Stub] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_stub_class", _make_stub_class(self))

    def serve(self, obj: P) -> Target:
        """The target that answers calls by running `obj`'s methods."""
        return Dispatcher(obj, self)

    def stub(self, ref: RemoteRef) -> P:
        """An object whose methods call the capability `ref` refers to."""
        if ref.interface != self.name:
            raise ValidationError(f"expected a {self.name}, got a {ref.interface[:40]}")
        return cast(P, self._stub_class(ref, self))

    def bootstrap(self, connection: Connection) -> P:
        """A stub for the peer's bootstrap capability."""
        return self.stub(RemoteRef(connection, BOOTSTRAP_ID, self.name))


_specs: dict[object, InterfaceSpec[Any]] = {}

_RESERVED_METHODS = frozenset({"release"})
"""Names a stub keeps for itself. So are all that begin with an underscore."""


# A `Protocol` is not a concrete class, and a type checker will not take one
# where `type[P]` is declared. The second signature is for those: annotate
# what it returns, as in ``SPEC: InterfaceSpec[Thing] = interface(Thing, ...)``.
@overload
def interface[P](
    protocol: type[P],
    *,
    methods: Iterable[str],
    name: str | None = None,
    to_error: Callable[[Exception], RemoteError | None] | None = None,
    from_error: Callable[[RemoteError], BaseException | None] | None = None,
    parameter_types: Mapping[str, object] | None = None,
) -> InterfaceSpec[P]: ...
@overload
def interface(
    protocol: Any,
    *,
    methods: Iterable[str],
    name: str | None = None,
    to_error: Callable[[Exception], RemoteError | None] | None = None,
    from_error: Callable[[RemoteError], BaseException | None] | None = None,
    parameter_types: Mapping[str, object] | None = None,
) -> InterfaceSpec[Any]: ...
def interface(
    protocol: Any,
    *,
    methods: Iterable[str],
    name: str | None = None,
    to_error: Callable[[Exception], RemoteError | None] | None = None,
    from_error: Callable[[RemoteError], BaseException | None] | None = None,
    parameter_types: Mapping[str, object] | None = None,
) -> InterfaceSpec[Any]:
    """Declare `protocol` as an interface with the named methods.

    The methods are listed, not discovered, so that adding a method to the
    protocol does not put it on the wire unasked. `to_error` chooses the
    error reply for an exception a served method raised; `from_error` turns
    an error reply back into the exception the stub's caller should see.
    Either may return None to leave the default in place, which for an
    exception is a reply that names its type and says nothing else: what an
    exception says is not shown to the peer unless `to_error` chose to.

    `parameter_types` gives, by parameter name, the type a parameter travels
    as in every method that has one of that name, in place of the type the
    protocol declares for it. It is for a protocol that takes a plain type
    where the wire needs a more exact one.

    A method's parameters are passed by name, so none may be positional
    only. `release`, and any name that begins with an underscore, belongs to
    the stub and cannot be a method.

    From then on `protocol`, as a declared parameter or result type, is a
    capability position.
    """
    if protocol in _specs:
        raise ValueError(f"{protocol.__name__} is already declared as an interface")
    declare_capability_type(protocol)
    specs: dict[str, MethodSpec] = {}
    for method in methods:
        if method.startswith("_") or method in _RESERVED_METHODS:
            raise TypeError(f"{protocol.__name__}.{method}: the name is kept for the stub")
        function = inspect.getattr_static(protocol, method, None)
        if function is None or not inspect.iscoroutinefunction(function):
            raise TypeError(f"{protocol.__name__}.{method} is not an async method")
        specs[method] = _method_spec(protocol, method, function, parameter_types or {})
    spec = InterfaceSpec(name or protocol.__name__, protocol, specs, to_error, from_error)
    _specs[protocol] = spec
    return spec


def spec_of(declared: object) -> InterfaceSpec[Any] | None:
    """The interface a declared type names, if it is one."""
    return _specs.get(declared) or _specs.get(get_origin(declared))


def _method_spec(
    protocol: type, name: str, function: Any, parameter_types: Mapping[str, object]
) -> MethodSpec:
    hints = {**typing.get_type_hints(function)}
    for parameter_name, declared in parameter_types.items():
        if parameter_name in hints and parameter_name != "return":
            hints[parameter_name] = declared
    signature = inspect.signature(function)
    parameters: list[Parameter] = []
    for parameter in list(signature.parameters.values())[1:]:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(f"{protocol.__name__}.{name} takes a variable number of arguments")
        if parameter.kind is parameter.POSITIONAL_ONLY:
            # Arguments travel by name, and the method is called with them so.
            raise TypeError(f"{protocol.__name__}.{name}: {parameter.name} is positional only")
        if parameter.name not in hints:
            raise TypeError(f"{protocol.__name__}.{name}: {parameter.name} has no declared type")
        check_declarable(hints[parameter.name])
        parameters.append(Parameter(parameter.name, hints[parameter.name], parameter.default))
    if "return" not in hints:
        raise TypeError(f"{protocol.__name__}.{name} has no declared result type")
    result = hints["return"]
    if result is not type(None):
        check_declarable(result)
    bound = signature.replace(parameters=list(signature.parameters.values())[1:])
    return MethodSpec(name, tuple(parameters), result, bound)


@dataclass(frozen=True, slots=True)
class Served[P]:
    """An object with the interface to export it as, for a `Capability` position."""

    obj: P
    spec: InterfaceSpec[P]


class MessageCodec:
    """The capability positions of one message, on one connection.

    It records what encoding exported and what decoding adopted, so that a
    message that fails part way can be undone.
    """

    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.adopted: list[RemoteRef] = []
        self.exported: list[int] = []
        self.receivers: list[SinkReceiver] = []
        # Set on a call's arguments: the stream cap its sinks share.
        self.call_streams: CallStreams | None = None

    def encode_capability(self, value: object, declared: object) -> cbor2.CBORTag:
        connection = self.connection
        if is_sink_type(get_origin(declared) or declared):
            return self._encode_sink(value, declared)
        ref = value._ref if isinstance(value, Stub) else value
        if isinstance(ref, RemoteRef):
            if ref.connection is not connection:
                raise EncodeError("a capability cannot be passed on to another connection")
            if ref.released:
                raise EncodeError("the capability was already released")
            return yours_tag(ref.capability_id)
        if isinstance(value, Served):
            spec, obj = value.spec, value.obj
        else:
            found = spec_of(declared)
            if found is None:
                raise EncodeError("a capability of any interface is sent as Served(obj, spec)")
            spec, obj = found, value
        if obj is None:
            # Not an object to call. An optional position takes it as nothing.
            raise EncodeError("None is not a capability")
        return hosted_tag(self.export(obj, spec.name, lambda: Dispatcher(obj, spec)), spec.name)

    def export(self, key: object, interface: str, make: Callable[[], Target]) -> int:
        try:
            capability_id = self.connection.exports.add(key, interface, make)
        except (OverflowError, ValueError) as error:
            raise EncodeError(str(error)) from None
        self.exported.append(capability_id)
        return capability_id

    def decode_capability(self, tag: cbor2.CBORTag, declared: object) -> object:
        try:
            read = read_capability_tag(tag)
        except ProtocolError as error:
            # A value that does not fit its declared type, as any other is.
            raise ValidationError(str(error)) from None
        if is_sink_type(get_origin(declared) or declared):
            return self._decode_sink(read, declared)
        spec = spec_of(declared)
        if isinstance(read, Hosted) and read.window is not None:
            raise ValidationError("a sink arrived where an interface was declared")
        if isinstance(read, Hosted):
            if spec is None:
                return self.adopt(read)
            if read.interface != spec.name:
                raise ValidationError(f"expected a {spec.name}, got a {read.interface[:40]}")
            return spec.stub(self.adopt(read))
        export = self.connection.exports.get(read.capability_id)
        if export is None:
            raise ValidationError("reference to a capability that is not exported")
        if spec is not None and export.interface != spec.name:
            raise ValidationError(f"expected a {spec.name}, got a {export.interface}")
        return export.key

    def _encode_sink(self, value: object, declared: object) -> cbor2.CBORTag:
        if not callable(getattr(value, "put", None)) or not callable(getattr(value, "end", None)):
            raise EncodeError(f"expected a sink, got {type(value).__name__}")
        if isinstance(value, RemoteSink):
            raise EncodeError("a sink the peer hosts cannot be passed on")
        connection = self.connection
        item_type = _item_type(declared)
        receiver = SinkReceiver(
            connection,
            cast(Any, value),
            lambda item: from_wire(item, item_type, MessageCodec(connection)),
            connection.stream_window,
            self.call_streams,
        )
        receiver.capability_id = self.export(receiver, SINK_INTERFACE, lambda: receiver)
        self.receivers.append(receiver)
        return hosted_tag(receiver.capability_id, SINK_INTERFACE, receiver.window)

    def _decode_sink(self, read: Hosted | Yours, declared: object) -> object:
        if (
            not isinstance(read, Hosted)
            or read.interface != SINK_INTERFACE
            or read.window is None
            or not 0 < read.window <= MAX_WINDOW
        ):
            raise ValidationError("expected a sink with its window")
        connection = self.connection
        item_type = _item_type(declared)
        sink: RemoteSink[Any] = RemoteSink(
            connection,
            self.adopt(read),
            lambda item: to_wire(item, item_type, MessageCodec(connection)),
            read.window,
        )
        connection._senders[read.capability_id] = sink
        return sink

    def adopt(self, hosted: Hosted) -> RemoteRef:
        ref = self.connection.adopt(hosted)
        self.adopted.append(ref)
        return ref

    def undo_exports(self) -> None:
        """Take back the references of a message that was never sent."""
        for capability_id in self.exported:
            self.connection.retract(capability_id)
        self.exported.clear()

    def refuse(self, message: object) -> None:
        """Give back every reference a received message carried."""
        adopted = tuple(self.adopted)
        self.connection.discard(message, adopted=adopted)
        for ref in adopted:
            ref.release()
        self.adopted.clear()


def _item_type(declared: object) -> object:
    arguments = get_args(declared)
    return arguments[0] if arguments else object


class Dispatcher[P]:
    """The serving half of an interface: a `Target` over one object."""

    def __init__(self, obj: P, spec: InterfaceSpec[P]) -> None:
        self.obj = obj
        self.spec = spec

    async def invoke(self, method: str, arguments: dict[str, object], call: InboundCall) -> object:
        codec = MessageCodec(call.connection)
        method_spec = self.spec.methods.get(method)
        if method_spec is None:
            codec.refuse(arguments)
            raise RemoteError("no_such_method", method[:80])
        try:
            decoded = _decode_arguments(method_spec, arguments, codec)
        except ValidationError:
            codec.refuse(arguments)
            raise
        try:
            result = await getattr(self.obj, method)(**decoded)
        except RemoteError:
            raise
        except Exception as error:
            mapped = self.spec.to_error(error) if self.spec.to_error is not None else None
            if mapped is None:
                raise
            raise mapped from None
        codec = MessageCodec(call.connection)
        try:
            return to_wire(result, method_spec.result, codec)
        except Exception:
            codec.undo_exports()
            raise

    async def aclose(self) -> None:
        close = getattr(self.obj, "aclose", None)
        if close is not None:
            await close()


def _decode_arguments(
    method: MethodSpec, arguments: dict[str, object], codec: MessageCodec
) -> dict[str, object]:
    names = {parameter.name for parameter in method.parameters}
    if arguments.keys() != names:
        unknown = sorted(str(key)[:40] for key in arguments.keys() - names)
        missing = sorted(names - arguments.keys())
        raise ValidationError(f"{method.name}: missing {missing}, unknown {unknown}")
    decoded: dict[str, object] = {}
    for parameter in method.parameters:
        try:
            decoded[parameter.name] = from_wire(
                arguments[parameter.name], parameter.declared, codec
            )
        except ValidationError as error:
            raise ValidationError(f"{method.name}: {parameter.name}: {error}") from None
    return decoded


class Stub:
    """The calling half of an interface. Its methods are added per interface."""

    __slots__ = ("__weakref__", "_ref", "_spec")

    def __init__(self, ref: RemoteRef, spec: InterfaceSpec[Any]) -> None:
        self._ref = ref
        self._spec = spec

    def __repr__(self) -> str:
        return f"<stub of {self._ref!r}>"

    def release(self) -> None:
        """Give the capability back. The stub is of no use afterwards."""
        self._ref.release()

    async def aclose(self) -> None:
        self._ref.release()

    async def _call(self, method: MethodSpec, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        return await (await self._begin(method, args, kwargs)).result()

    async def _begin(
        self, method: MethodSpec, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> StubCall:
        ref = self._ref
        if ref.released:
            raise RuntimeError(f"the reference to {ref.interface} was released")
        bound = method.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        codec = MessageCodec(ref.connection)
        codec.call_streams = CallStreams()
        try:
            arguments = {
                parameter.name: to_wire(bound.arguments[parameter.name], parameter.declared, codec)
                for parameter in method.parameters
            }
            pending = await ref.connection.start_call(ref.capability_id, method.name, arguments)
        except BaseException:
            codec.undo_exports()
            raise
        for receiver in codec.receivers:
            # A sink of the caller's that fails takes the call down with it.
            receiver.carried_by(pending)
        return StubCall(self._spec, method, pending)


class StubCall:
    """A call made through a stub, for a caller that wants more than its result.

    Get one from `begin_call`. `cancel` asks the peer to stop and leaves the
    call to be waited for, which is how a caller collects a partial result.
    """

    __slots__ = ("_method", "_pending", "_spec")

    def __init__(self, spec: InterfaceSpec[Any], method: MethodSpec, pending: PendingCall) -> None:
        self._spec = spec
        self._method = method
        self._pending = pending

    def cancel(self) -> None:
        self._pending.cancel()

    async def result(self, *, timeout: float | None = None) -> Any:
        method = self._method
        connection = self._pending.connection
        try:
            reply = await self._pending.wait(timeout=timeout)
        except RemoteError as error:
            from_error = self._spec.from_error
            mapped = from_error(error) if from_error is not None else None
            if mapped is None:
                raise
            raise mapped from None
        if method.result is type(None):
            if reply is not None:
                connection.discard(reply)
                raise ValidationError(f"{method.name}: expected no result")
            return None
        codec = MessageCodec(connection)
        try:
            return from_wire(reply, method.result, codec)
        except ValidationError as error:
            codec.refuse(reply)
            raise ValidationError(f"{method.name}: result: {error}") from None


async def begin_call(stub: object, method: str, /, *args: Any, **kwargs: Any) -> StubCall:
    """Send a call through a stub and return its handle, without waiting for the reply."""
    if not isinstance(stub, Stub):
        raise TypeError(f"{type(stub).__name__} is not a stub")
    return await stub._begin(stub._spec.methods[method], args, kwargs)


def _make_stub_class(spec: InterfaceSpec[Any]) -> type[Stub]:
    namespace: dict[str, Any] = {"__slots__": (), "__doc__": f"Stub of {spec.name}."}
    for method in spec.methods.values():
        namespace[method.name] = _stub_method(method, closes=method.name == "aclose")
    return type(f"{spec.name}Stub", (Stub,), namespace)


def _stub_method(method: MethodSpec, *, closes: bool) -> Callable[..., Awaitable[Any]]:
    async def call(self: Stub, /, *args: Any, **kwargs: Any) -> Any:
        if not closes:
            return await self._call(method, args, kwargs)
        # Closing is a call and then the release of the reference, once.
        if self._ref.released:
            return None
        try:
            return await self._call(method, args, kwargs)
        finally:
            self._ref.release()

    call.__name__ = method.name
    call.__qualname__ = f"Stub.{method.name}"
    return call


def ref_of(stub: object) -> RemoteRef:
    """The reference behind a stub."""
    if not isinstance(stub, Stub):
        raise TypeError(f"{type(stub).__name__} is not a stub")
    return stub._ref


__all__ = [
    "Capability",
    "Dispatcher",
    "InterfaceSpec",
    "MessageCodec",
    "MethodSpec",
    "Parameter",
    "Served",
    "Stub",
    "StubCall",
    "begin_call",
    "interface",
    "ref_of",
    "spec_of",
]
