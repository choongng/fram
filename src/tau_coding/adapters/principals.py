"""People known across adapters, from a table the owner keeps by hand.

```toml
[[principal]]
id = "alice"
roles = ["admin"]
workspace = "~/robot/alice"
links = [
  { adapter = "slack", user = "U012ABC" },
  { adapter = "github", user = "alice-gh" },
]
```

Every link is trusted, because only the owner writes the file. Nothing else
makes links. An adapter only ever reports its own users' ids; the host pairs
each with the adapter's name, so the same id on two adapters is two identities,
and the table is what says two identities are one person. An identity listed
under two principals belongs to neither; the table reports it in `conflicts`.

A `workspace` is a directory the person's own scope may work in, which the
owner grants by listing it; see `workspace.py`.

A principal's id names what is theirs, such as that workspace, so it must stay
the same: renaming a principal leaves its workspace behind and starts an empty
one. Links match on ids the platform gives a user and the user cannot choose
(a Discord user id, not a name), and no id here should be one the person
controls. Unknown keys are refused, so a misspelt grant is not silently none.

A group names a set of principals, for a launch config's `members` and
`visible_to` (`dev-notes/design/launch-config.md`):

```toml
[[group]]
id = "data-team"
members = ["sam", "pat"]            # principal ids, or other groups
```

`owner` and `everyone` are reserved: the person at a frontend, and anyone at
all. No group may take either, and no principal `everyone`; a principal with
the id `owner` is that person.
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

_logger = logging.getLogger(__name__)

ROLES = frozenset({"owner", "admin", "member"})
RESERVED = frozenset({"owner", "everyone"})
"""Names no group may take. A principal may be `owner`, never `everyone`."""


class PrincipalTableError(ValueError):
    """The table cannot be read."""


@dataclass(frozen=True, slots=True)
class Principal:
    id: str
    roles: frozenset[str] = frozenset()
    links: frozenset[tuple[str, str]] = frozenset()
    """(adapter, platform user) pairs."""
    workspace: Path | None = None
    """The directory the person's own scope may work in, if the owner gave one."""

    @property
    def is_owner(self) -> bool:
        return "owner" in self.roles


@dataclass(frozen=True, slots=True)
class PrincipalTable:
    principals: Mapping[str, Principal]
    conflicts: frozenset[tuple[str, str]] = frozenset()
    """Identities listed under more than one principal, which match none."""
    groups: Mapping[str, frozenset[str]] = field(default_factory=dict)
    """Each group's members as written: principal ids and other groups."""

    @classmethod
    def empty(cls) -> PrincipalTable:
        return cls({})

    @classmethod
    def from_principals(
        cls,
        principals: Iterable[Principal],
        groups: Mapping[str, Iterable[str]] | None = None,
    ) -> PrincipalTable:
        by_id: dict[str, Principal] = {}
        owners: dict[tuple[str, str], set[str]] = {}
        for principal in principals:
            if principal.id == "everyone":
                raise PrincipalTableError(
                    f"{principal.id!r} is reserved; a principal cannot take it"
                )
            if principal.id in by_id:
                raise PrincipalTableError(f"principal {principal.id!r} is listed twice")
            unknown = principal.roles - ROLES
            if unknown:
                raise PrincipalTableError(
                    f"principal {principal.id!r} has unknown roles: {sorted(unknown)}"
                )
            by_id[principal.id] = principal
            for link in principal.links:
                owners.setdefault(link, set()).add(principal.id)
        conflicts = frozenset(link for link, ids in owners.items() if len(ids) > 1)
        for adapter, user in sorted(conflicts):
            _logger.warning(
                "%s user %r is linked to %s; it matches none of them",
                adapter,
                user,
                ", ".join(sorted(owners[(adapter, user)])),
            )
        table = cls(by_id, conflicts)
        return table.with_groups(groups or {})

    def with_groups(self, groups: Mapping[str, Iterable[str]]) -> PrincipalTable:
        """This table with `groups`, each checked: known members and no cycle."""
        written = {group: frozenset(members) for group, members in groups.items()}
        for group, members in written.items():
            if group in RESERVED:
                raise PrincipalTableError(f"{group!r} is reserved; a group cannot take it")
            if group in self.principals:
                raise PrincipalTableError(f"group {group!r} has a principal's id")
            unknown = sorted(
                name for name in members if name not in self.principals and name not in written
            )
            if unknown:
                raise PrincipalTableError(f"group {group!r} names unknown members: {unknown}")
        table = replace(self, groups=written)
        for group in written:
            table._expand_group(group, ())
        return table

    def _expand_group(self, group: str, within: tuple[str, ...]) -> frozenset[str]:
        if group in within:
            raise PrincipalTableError(
                f"group {group!r} contains itself: {' > '.join((*within, group))}"
            )
        found: set[str] = set()
        for name in self.groups[group]:
            if name in self.groups:
                found |= self._expand_group(name, (*within, group))
            else:
                found.add(name)
        return frozenset(found)

    def knows(self, name: str) -> bool:
        """Whether `name` is a principal or a group of this table."""
        return name in self.principals or name in self.groups

    def expand(self, names: Iterable[str]) -> frozenset[str]:
        """The principal ids `names` stand for, groups replaced by their members.

        A name that is neither a principal nor a group, such as `owner` or
        `everyone`, is kept as it is.
        """
        found: set[str] = set()
        for name in names:
            if name in self.groups:
                found |= self._expand_group(name, ())
            else:
                found.add(name)
        return frozenset(found)

    def within(self, names: Iterable[str], members: Iterable[str]) -> bool:
        """Whether everyone `names` stands for is among `members`.

        `everyone` in `members` admits anyone, and in `names` is admitted only
        by it. A principal with the owner role is `owner` too.
        """
        allowed = self.expand(members)
        if "everyone" in allowed:
            return True
        for name in self.expand(names):
            if name in allowed:
                continue
            principal = self.get(name)
            if name == "everyone" or not (
                "owner" in allowed and principal is not None and principal.is_owner
            ):
                return False
        return True

    @classmethod
    def load(cls, path: Path) -> PrincipalTable:
        """Read the table at `path`; a missing file is an empty table."""
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls.empty()
        except tomllib.TOMLDecodeError as error:
            raise PrincipalTableError(f"{path}: {error}") from error
        unknown = sorted(set(data) - {"principal", "group"})
        if unknown:
            raise PrincipalTableError(f"{path}: unknown tables {unknown}")
        entries = data.get("principal", [])
        if not isinstance(entries, list):
            raise PrincipalTableError(f"{path}: [[principal]] must be a list of tables")
        group_entries = data.get("group", [])
        if not isinstance(group_entries, list):
            raise PrincipalTableError(f"{path}: [[group]] must be a list of tables")
        groups: dict[str, frozenset[str]] = {}
        for entry in group_entries:
            group, members = _group(path, entry)
            if group in groups:
                raise PrincipalTableError(f"{path}: group {group!r} is listed twice")
            groups[group] = members
        try:
            return cls.from_principals((_principal(path, entry) for entry in entries), groups)
        except PrincipalTableError as error:
            if str(error).startswith(f"{path}:"):
                raise
            raise PrincipalTableError(f"{path}: {error}") from error

    def lookup(self, adapter: str, user: str) -> Principal | None:
        link = (adapter, user)
        if link in self.conflicts:
            return None
        for principal in self.principals.values():
            if link in principal.links:
                return principal
        return None

    def audience(self, adapter: str, members: frozenset[str] | None) -> frozenset[str] | None:
        """The principals of `adapter`'s users `members`; None unless all are known."""
        if members is None:
            return None
        found = [self.lookup(adapter, user) for user in members]
        if any(principal is None for principal in found):
            return None
        return frozenset(principal.id for principal in found if principal is not None)

    def get(self, principal_id: str) -> Principal | None:
        return self.principals.get(principal_id)


def _group(path: Path, entry: object) -> tuple[str, frozenset[str]]:
    if not isinstance(entry, dict):
        raise PrincipalTableError(f"{path}: each [[group]] must be a table")
    group = entry.get("id")
    if not isinstance(group, str) or not group:
        raise PrincipalTableError(f"{path}: a group needs an id")
    members = entry.get("members", [])
    if not isinstance(members, list) or not all(isinstance(name, str) for name in members):
        raise PrincipalTableError(f"{path}: group {group}: members must be a list of strings")
    unknown = sorted(set(entry) - {"id", "members"})
    if unknown:
        raise PrincipalTableError(f"{path}: group {group}: unknown keys {unknown}")
    return group, frozenset(members)


def _principal(path: Path, entry: object) -> Principal:
    if not isinstance(entry, dict):
        raise PrincipalTableError(f"{path}: each [[principal]] must be a table")
    principal_id = entry.get("id")
    if not isinstance(principal_id, str) or not principal_id:
        raise PrincipalTableError(f"{path}: a principal needs an id")
    roles = entry.get("roles", [])
    if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
        raise PrincipalTableError(f"{path}: {principal_id}: roles must be a list of strings")
    links: set[tuple[str, str]] = set()
    for link in entry.get("links", []):
        if not (
            isinstance(link, dict)
            and isinstance(link.get("adapter"), str)
            and isinstance(link.get("user"), str)
            and set(link) == {"adapter", "user"}
        ):
            raise PrincipalTableError(
                f"{path}: {principal_id}: each link needs an adapter and a user, and no more"
            )
        links.add((link["adapter"], link["user"]))
    unknown = sorted(set(entry) - {"id", "roles", "links", "workspace"})
    if unknown:
        raise PrincipalTableError(f"{path}: {principal_id}: unknown keys {unknown}")
    workspace = entry.get("workspace")
    if workspace is not None and (not isinstance(workspace, str) or not workspace):
        raise PrincipalTableError(f"{path}: {principal_id}: workspace must be a path")
    if workspace is not None and not Path(workspace).expanduser().is_absolute():
        raise PrincipalTableError(f"{path}: {principal_id}: workspace must be an absolute path")
    return Principal(
        principal_id,
        frozenset(roles),
        frozenset(links),
        Path(workspace).expanduser() if workspace else None,
    )


__all__ = [
    "RESERVED",
    "ROLES",
    "Principal",
    "PrincipalTable",
    "PrincipalTableError",
]
