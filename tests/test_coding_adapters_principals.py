"""Principals, the audience rule and memory per audience."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from tau_coding.adapters import (
    MemoryStore,
    Principal,
    PrincipalTable,
    PrincipalTableError,
    ReachRefused,
    check_reach,
)
from tau_exec.adapters import Audience, Grant, Reach, ScopeRef, ScopeTools

TABLE = """
[[principal]]
id = "owner"
roles = ["owner"]
links = [{ adapter = "chat", user = "U0" }]

[[principal]]
id = "alice"
roles = ["admin"]
links = [
  { adapter = "chat", user = "U1" },
  { adapter = "github", user = "alice-gh" },
]

[[principal]]
id = "bob"
links = [{ adapter = "chat", user = "U2" }, { adapter = "github", user = "shared" }]

[[principal]]
id = "carol"
links = [{ adapter = "github", user = "shared" }]
"""


def _table(tmp_path: Path, text: str = TABLE) -> PrincipalTable:
    path = tmp_path / "principals.toml"
    path.write_text(text, encoding="utf-8")
    return PrincipalTable.load(path)


def test_links_correlate_identities_across_adapters(tmp_path: Path) -> None:
    table = _table(tmp_path)

    alice = table.lookup("github", "alice-gh")
    assert alice is not None and alice.id == "alice" and alice.roles == {"admin"}
    assert table.lookup("chat", "U1") == alice
    # An id belongs to its adapter: the same id on another adapter is no one.
    assert table.lookup("github", "U1") is None
    assert table.lookup("chat", "alice") is None


def test_an_audience_maps_to_principals_only_when_all_are_known(tmp_path: Path) -> None:
    table = _table(tmp_path)

    assert table.audience("chat", frozenset({"U1", "U2"})) == frozenset({"alice", "bob"})
    assert table.audience("github", frozenset({"alice-gh"})) == frozenset({"alice"})
    assert table.audience("chat", frozenset({"U1", "U9"})) is None
    assert table.audience("github", frozenset({"shared"})) is None
    assert table.audience("chat", None) is None


def test_an_identity_under_two_principals_matches_neither(tmp_path: Path) -> None:
    table = _table(tmp_path)

    assert table.conflicts == {("github", "shared")}
    assert table.lookup("github", "shared") is None
    bob = table.lookup("chat", "U2")
    assert bob is not None and bob.id == "bob"


def test_a_missing_table_is_empty(tmp_path: Path) -> None:
    assert PrincipalTable.load(tmp_path / "absent.toml").principals == {}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('[[principal]]\nid = "a"\nroles = ["root"]\n', "unknown roles"),
        ('[[principal]]\nid = "a"\n[[principal]]\nid = "a"\n', "listed twice"),
        ("[[principal]]\nroles = []\n", "needs an id"),
        ('[[principal]]\nid = "a"\nlinks = [{ adapter = "chat" }]\n', "adapter and a user"),
        ("principal = 3\n", "list of tables"),
        ("[[principal]\n", "principals.toml"),
        (
            '[[principal]]\nid = "a"\nworkspce = "/w"\n',
            r"a: unknown keys \['workspce'\]",
        ),
        ('[[principals]]\nid = "a"\n', r"unknown tables \['principals'\]"),
        (
            '[[principal]]\nid = "a"\nlinks = [{ adapter = "c", user = "u", role = "x" }]\n',
            "no more",
        ),
    ],
)
def test_a_bad_table_is_refused(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(PrincipalTableError, match=match):
        _table(tmp_path, text)


@dataclass
class _Case:
    asked: Reach
    granted: Reach
    members: frozenset[str] | None
    """Chat user ids."""


def _check(table: PrincipalTable, case: _Case) -> None:
    host = ScopeTools(ScopeRef("chat", "x"), Audience("a", case.members), case.granted)
    check_reach(Grant(read=case.asked), host, table)


@pytest.mark.parametrize(
    "case",
    [
        _Case("scope", "scope", None),
        _Case("container", "container", frozenset({"U1", "U2"})),
        _Case("requester", "requester", frozenset({"U1"})),
        _Case("requester", "scope", frozenset({"U1", "U2"})),
        _Case("all", "all", frozenset({"U0"})),
    ],
)
def test_the_audience_rule_allows(tmp_path: Path, case: _Case) -> None:
    _check(_table(tmp_path), case)


@pytest.mark.parametrize(
    "case",
    [
        # A shared channel cannot read what one of its members can see.
        _Case("requester", "requester", frozenset({"U1", "U2"})),
        _Case("requester", "requester", None),
        # Someone the table does not know, or a principal id, not a chat id.
        _Case("requester", "requester", frozenset({"U9"})),
        _Case("requester", "requester", frozenset({"alice"})),
        _Case("requester", "requester", frozenset()),
        _Case("all", "all", frozenset({"U1"})),
        _Case("all", "all", frozenset({"U0", "U9"})),
        _Case("all", "all", None),
        # An adapter may narrow a grant, never widen it.
        _Case("scope", "container", None),
    ],
)
def test_the_audience_rule_refuses(tmp_path: Path, case: _Case) -> None:
    with pytest.raises(ReachRefused):
        _check(_table(tmp_path), case)


def test_all_reach_needs_exactly_one_owner() -> None:
    owners = PrincipalTable.from_principals(
        [Principal("a", frozenset({"owner"})), Principal("b", frozenset({"owner"}))]
    )
    with pytest.raises(ReachRefused):
        _check(owners, _Case("all", "all", frozenset({"a"})))


def test_memory_is_kept_apart_per_audience(tmp_path: Path) -> None:
    alice = MemoryStore(tmp_path, "chat", Audience("dm:U1", frozenset({"U1"})))
    channel = MemoryStore(tmp_path, "chat", Audience("channel:general"))

    alice.remember("prefers tea\nover   coffee")
    channel.remember("standup is at ten")

    assert alice.read() == "- prefers tea over coffee\n"
    assert channel.read() == "- standup is at ten\n"
    assert MemoryStore(tmp_path, "chat", Audience("dm:U1")).read() == alice.read()
    assert "alice" not in alice.path.name
    # Another adapter's audience with the same key is someone else.
    assert MemoryStore(tmp_path, "mail", Audience("dm:U1")).read() == ""


def test_memory_has_a_limit(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path, "chat", Audience("dm:U1"), limit=40)
    store.remember("one fact")
    with pytest.raises(ValueError, match="full"):
        store.remember("a much longer fact that will not fit in the store")
    with pytest.raises(ValueError, match="nothing"):
        store.remember("   ")


GROUPS = """
[[principal]]
id = "sam"

[[principal]]
id = "pat"

[[principal]]
id = "lee"

[[group]]
id = "data-team"
members = ["sam", "analysts"]

[[group]]
id = "analysts"
members = ["pat"]
"""


def test_groups_expand_to_their_principals(tmp_path: Path) -> None:
    table = _table(tmp_path, GROUPS)

    assert table.knows("data-team") and table.knows("sam") and not table.knows("owner")
    assert table.expand(["data-team"]) == {"sam", "pat"}
    assert table.expand(["analysts", "lee", "everyone"]) == {"pat", "lee", "everyone"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[[group]]\nid = "g"\nmembers = ["nobody"]\n', "unknown members"),
        ('[[group]]\nid = "a"\nmembers = ["b"]\n[[group]]\nid = "b"\nmembers = ["a"]\n', "itself"),
        ('[[group]]\nid = "everyone"\n', "reserved"),
        ('[[group]]\nid = "owner"\n', "reserved"),
        ('[[principal]]\nid = "everyone"\n', "reserved"),
        ('[[principal]]\nid = "sam"\n[[group]]\nid = "sam"\n', "principal's id"),
        ('[[group]]\nid = "g"\n[[group]]\nid = "g"\n', "twice"),
        ('[[group]]\nid = "g"\nrole = "x"\n', "unknown keys"),
    ],
)
def test_bad_groups_are_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(PrincipalTableError, match=message):
        _table(tmp_path, text)


def test_within_reads_groups_owner_and_everyone() -> None:
    table = PrincipalTable.from_principals(
        [
            Principal(id="sam", roles=frozenset({"member"})),
            Principal(id="me", roles=frozenset({"owner"})),
        ],
        {"team": frozenset({"sam"})},
    )
    assert table.within({"sam"}, {"team"})
    assert not table.within({"sam", "pat"}, {"team"})
    # A principal with the owner role is `owner`.
    assert table.within({"me"}, {"owner"})
    assert not table.within({"sam"}, {"owner"})
    assert table.within({"anyone", "everyone"}, {"everyone"})
    assert not table.within({"everyone"}, {"team", "owner"})
