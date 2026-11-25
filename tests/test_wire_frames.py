"""The frame codec: layout, bounds, and what arbitrary bytes do to it.

The property tests are randomized from fixed seeds, so a failure names a seed
that reproduces it.
"""

from __future__ import annotations

import random
import struct

import pytest

from tau_wire import (
    HEADER_SIZE,
    PREAMBLE,
    Frame,
    FrameDecoder,
    Kind,
    ProtocolError,
    check_preamble,
    pack_frame,
    unpack_header,
)

SEEDS = range(20)


def random_frame(rng: random.Random, *, max_payload: int = 300) -> Frame:
    kind = rng.choice(list(Kind))
    payload = rng.randbytes(rng.randrange(max_payload))
    if kind in (Kind.ACK, Kind.RESUME):
        # About the link, not about a capability or a call.
        return Frame(kind, 0, 0, payload)
    return Frame(kind, rng.getrandbits(64), rng.getrandbits(64), payload)


def chunks(rng: random.Random, data: bytes) -> list[bytes]:
    pieces = []
    start = 0
    while start < len(data):
        size = rng.choice((1, 2, 7, 24, 25, 100, 1000))
        pieces.append(data[start : start + size])
        start += size
    return pieces


def test_the_header_is_24_big_endian_bytes_in_the_documented_order() -> None:
    packed = pack_frame(Frame(Kind.CALL, 0x0102030405060708, 0x1112131415161718, b"abc"))

    assert packed == (
        bytes.fromhex("0102030405060708")
        + bytes.fromhex("1112131415161718")
        + bytes.fromhex("00000003")
        + bytes([1, 0, 0, 0])
        + b"abc"
    )
    assert HEADER_SIZE == 24


def test_the_kinds_have_their_documented_numbers() -> None:
    assert [(kind.name, kind.value) for kind in Kind] == [
        ("CALL", 1),
        ("RETURN", 2),
        ("ERROR", 3),
        ("ITEM", 4),
        ("END", 5),
        ("CANCEL", 6),
        ("RELEASE", 7),
        ("CREDIT", 8),
        ("ACK", 9),
        ("RESUME", 10),
    ]
    assert [kind for kind in Kind if not kind.counted] == [Kind.ACK, Kind.RESUME]


def test_the_preamble_is_checked_exactly() -> None:
    assert PREAMBLE == b"TAUWIRE\x01"
    check_preamble(PREAMBLE)
    for wrong in (b"", b"TAUWIRE\x02", b"GET / HT", PREAMBLE + b"x"):
        with pytest.raises(ProtocolError):
            check_preamble(wrong)


@pytest.mark.parametrize("seed", SEEDS)
def test_frames_survive_packing_and_any_cutting_of_the_stream(seed: int) -> None:
    rng = random.Random(seed)
    frames = [random_frame(rng) for _ in range(rng.randrange(1, 30))]
    stream = b"".join(pack_frame(frame) for frame in frames)
    decoder = FrameDecoder()

    decoded = [frame for piece in chunks(rng, stream) for frame in decoder.feed(piece)]

    assert decoded == frames
    assert decoder.buffered == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_arbitrary_bytes_raise_only_protocol_errors_and_stay_within_the_bound(seed: int) -> None:
    rng = random.Random(seed)
    max_frame = 512
    decoder = FrameDecoder(max_frame=max_frame)

    try:
        for _ in range(200):
            frames = decoder.feed(rng.randbytes(rng.randrange(1, 4096)))
            assert decoder.buffered <= max_frame
            assert all(len(frame.payload) <= max_frame for frame in frames)
    except ProtocolError:
        assert decoder.buffered == 0
        with pytest.raises(ProtocolError):
            decoder.feed(b"")


def header(
    *,
    kind: int = 1,
    length: int = 0,
    flags: int = 0,
    reserved: int = 0,
    capability_id: int = 7,
    correlation_id: int = 9,
) -> bytes:
    return struct.pack(">QQIBBH", capability_id, correlation_id, length, kind, flags, reserved)


@pytest.mark.parametrize(
    "bad",
    [
        header(kind=0),
        header(kind=11),
        header(kind=255),
        header(flags=1),
        header(reserved=1),
        header(length=1025),
        header(length=2**32 - 1),
        header(kind=Kind.ACK, capability_id=0, correlation_id=1),
        header(kind=Kind.ACK, capability_id=1, correlation_id=0),
        header(kind=Kind.RESUME, capability_id=0, correlation_id=1),
        header(kind=Kind.RESUME, capability_id=1, correlation_id=0),
    ],
)
def test_a_bad_header_is_refused_before_any_payload_is_read(bad: bytes) -> None:
    with pytest.raises(ProtocolError):
        unpack_header(bad, max_frame=1024)
    decoder = FrameDecoder(max_frame=1024)
    with pytest.raises(ProtocolError):
        decoder.feed(bad + b"x" * 5000)
    assert decoder.buffered == 0


def test_a_header_of_the_wrong_size_is_refused() -> None:
    with pytest.raises(ProtocolError):
        unpack_header(header()[:-1], max_frame=1024)


def test_a_truncated_frame_yields_nothing_until_the_rest_arrives() -> None:
    packed = pack_frame(Frame(Kind.ITEM, 3, 0, b"payload"))
    decoder = FrameDecoder()

    assert decoder.feed(packed[:-1]) == []
    assert decoder.feed(packed[-1:]) == [Frame(Kind.ITEM, 3, 0, b"payload")]


def test_a_frame_exactly_at_the_bound_is_accepted() -> None:
    decoder = FrameDecoder(max_frame=16)

    assert decoder.feed(pack_frame(Frame(Kind.RETURN, 0, 1, b"x" * 16))) == [
        Frame(Kind.RETURN, 0, 1, b"x" * 16)
    ]


def test_the_bound_can_change_between_frames() -> None:
    decoder = FrameDecoder(max_frame=64)
    decoder.feed(pack_frame(Frame(Kind.RETURN, 0, 1, b"x" * 64)))
    decoder.max_frame = 8

    with pytest.raises(ProtocolError):
        decoder.feed(pack_frame(Frame(Kind.RETURN, 0, 2, b"x" * 9)))


def test_packing_refuses_what_cannot_be_sent() -> None:
    with pytest.raises(ValueError):
        pack_frame(Frame(Kind.CALL, 2**64, 0))
    with pytest.raises(ValueError):
        pack_frame(Frame(Kind.CALL, 0, -1))
    with pytest.raises(ValueError):
        pack_frame(Frame(Kind.CALL, 0, 0, b"xx"), max_frame=1)


def test_packing_refuses_a_kind_there_is_not() -> None:
    for kind in (0, 11, "CALL", None):
        with pytest.raises(ValueError, match="unknown frame kind"):
            pack_frame(Frame(kind, 0, 0))  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", [Kind.ACK, Kind.RESUME])
def test_a_frame_about_the_link_carries_no_ids(kind: Kind) -> None:
    assert unpack_header(pack_frame(Frame(kind, 0, 0)), max_frame=16).kind is kind
    for capability_id, correlation_id in ((1, 0), (0, 1)):
        with pytest.raises(ValueError, match="carry no IDs"):
            pack_frame(Frame(kind, capability_id, correlation_id))
