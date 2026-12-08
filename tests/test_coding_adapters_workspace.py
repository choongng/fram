"""A person's workspace: confined file tools for their own scope alone."""

from __future__ import annotations

import os
from pathlib import Path
from time import monotonic

import pytest

from tau_agent.provider_events import AssistantMessageEvent
from tau_agent.tools import ToolReportedError
from tau_ai.fake import FakeProvider
from tau_coding.adapters import (
    AdapterHost,
    Route,
    ScopeState,
    ScopeStore,
    SessionPlan,
    Wake,
    WakeMode,
)
from tau_coding.adapters.instances import CodingInstances
from tau_coding.adapters.principals import PrincipalTable, PrincipalTableError
from tau_coding.adapters.workspace import ConfinedWorkspace, WorkspaceRefused, workspace_tools
from tau_exec.adapters import AdapterRegistry, Audience, InboundEvent
from test_coding_adapters_host import FakeChat, _call, _say, _tool_text

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    return workspace


def test_a_workspace_reads_writes_and_edits_inside_its_root(root: Path) -> None:
    workspace = ConfinedWorkspace(root)

    assert workspace.read("src/app.py") == "x = 1\n"
    workspace.write("src/new/fix.py", "y = 2\n")
    workspace.edit("src/app.py", "x = 1", "x = 3")

    assert (root / "src" / "new" / "fix.py").read_text(encoding="utf-8") == "y = 2\n"
    assert (root / "src" / "app.py").read_text(encoding="utf-8") == "x = 3\n"
    assert workspace.list(".") == ["src/"]


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "src/../../secret.txt", "/etc/passwd", ".git/config", "src/../.GIT/config"],
)
def test_a_path_out_of_the_workspace_or_into_git_is_refused(root: Path, path: str) -> None:
    workspace = ConfinedWorkspace(root)

    with pytest.raises(WorkspaceRefused):
        workspace.read(path)
    with pytest.raises(WorkspaceRefused):
        workspace.write(path, "pwned")
    assert (root.parent / "secret.txt").read_text(encoding="utf-8") == "secret"


def test_a_symlink_out_of_the_workspace_or_into_git_is_refused(root: Path) -> None:
    (root / "out").symlink_to(root.parent / "secret.txt")
    (root / "hooks").symlink_to(root / ".git")
    (root / "outdir").symlink_to(root.parent)
    workspace = ConfinedWorkspace(root)

    for path in ("out", "hooks/config", "outdir/secret.txt"):
        with pytest.raises(WorkspaceRefused):
            workspace.read(path)
        with pytest.raises(WorkspaceRefused):
            workspace.write(path, "pwned")
    assert (root.parent / "secret.txt").read_text(encoding="utf-8") == "secret"


def test_only_regular_files_are_read_or_written(root: Path) -> None:
    os.mkfifo(root / "pipe")
    workspace = ConfinedWorkspace(root)

    with pytest.raises(WorkspaceRefused):
        workspace.read("pipe")
    with pytest.raises(WorkspaceRefused):
        workspace.write("pipe", "x")
    with pytest.raises(WorkspaceRefused):
        workspace.read("src")


def test_a_workspace_overlapping_a_forbidden_directory_is_refused(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / "inner").mkdir(parents=True)

    with pytest.raises(WorkspaceRefused):
        ConfinedWorkspace(home / "inner", forbidden=[home])
    with pytest.raises(WorkspaceRefused):
        ConfinedWorkspace(tmp_path, forbidden=[home])
    with pytest.raises(WorkspaceRefused):
        ConfinedWorkspace(tmp_path / "missing")
    assert (
        ConfinedWorkspace(home / "inner", forbidden=[tmp_path / "other"]).root
        == (home / "inner").resolve()
    )


def test_the_table_reads_a_workspace(tmp_path: Path) -> None:
    path = tmp_path / "principals.toml"
    path.write_text('[[principal]]\nid = "alice"\nworkspace = "~/robot/alice"\n', encoding="utf-8")
    alice = PrincipalTable.load(path).get("alice")
    assert alice is not None and alice.workspace == Path("~/robot/alice").expanduser()

    path.write_text('[[principal]]\nid = "alice"\nworkspace = 3\n', encoding="utf-8")
    with pytest.raises(PrincipalTableError):
        PrincipalTable.load(path)


class WorkspacePolicy:
    def route(self, event: InboundEvent, scope: ScopeState) -> Route:
        return Wake("engaged")

    def plan(self, scope: ScopeState, mode: WakeMode) -> SessionPlan:
        return SessionPlan(system="work", decisions=(), workspace=True)


def _host(
    tmp_path: Path, chat: FakeChat, root: Path, streams: list[list[AssistantMessageEvent]]
) -> tuple[AdapterHost, FakeProvider]:
    registry = AdapterRegistry(allow_credentialed=False)
    registry.add(chat)
    provider = FakeProvider(streams)
    store = ScopeStore(tmp_path / "home")
    store.root.mkdir()
    (store.root / "principals.toml").write_text(
        f'[[principal]]\nid = "alice"\nworkspace = "{root}"\n'
        'links = [{ adapter = "chat", user = "U1" }]\n\n'
        '[[principal]]\nid = "bob"\nlinks = [{ adapter = "chat", user = "U2" }]\n',
        encoding="utf-8",
    )
    host = AdapterHost(
        registry, {"chat": WorkspacePolicy()}, store, instances=CodingInstances(provider, "f")
    )
    return host, provider


async def test_a_direct_message_works_in_its_person_s_workspace(tmp_path: Path, root: Path) -> None:
    chat = FakeChat(audiences={"dm-alice": Audience("dm:U1", frozenset({"U1"}))})
    host, provider = _host(
        tmp_path,
        chat,
        root,
        [_call("ws_write", {"path": "src/fix.py", "text": "ok\n"}), _say("drafted")],
    )
    chat.say("dm-alice", "please draft a fix in my workspace", user="U1")

    await host.poll_once()
    await host.wait_idle()

    names = sorted(tool.name for tool in provider.calls[0][3])
    assert names == ["reply", "ws_edit", "ws_list", "ws_read", "ws_write"]
    assert _tool_text(provider, 1) == "written"
    assert (root / "src" / "fix.py").read_text(encoding="utf-8") == "ok\n"
    assert host.failures == []


@pytest.mark.parametrize("case", ["shared", "no-workspace", "inside-home"])
async def test_a_workspace_run_is_refused_unless_one_person_has_one(
    tmp_path: Path, root: Path, case: str
) -> None:
    audiences = {
        "shared": Audience("channel:general", frozenset({"U1", "U2"})),
        "no-workspace": Audience("dm:U2", frozenset({"U2"})),
        "inside-home": Audience("dm:U1", frozenset({"U1"})),
    }
    chat = FakeChat(audiences={"t": audiences[case]})
    if case == "inside-home":
        root = tmp_path / "home" / "ws"
    host, provider = _host(tmp_path, chat, root, [_say("never")])
    if case == "inside-home":
        root.mkdir()
    chat.say("t", "draft a fix", user="U2" if case == "no-workspace" else "U1")

    await host.poll_once()
    await host.wait_idle()

    assert provider.calls == []
    assert [type(failure.error).__name__ for failure in host.failures] == ["WorkspaceRefused"]


@pytest.mark.parametrize("path", ["e2/HEAD", "e2/head", "src/HEAD."])
def test_a_file_named_head_is_not_written(root: Path, path: str) -> None:
    with pytest.raises(WorkspaceRefused):
        ConfinedWorkspace(root).write(path, "ref: refs/heads/main\n")


def test_nothing_is_written_beside_a_head(root: Path) -> None:
    # A directory holding `HEAD`, `objects` and `refs` is a bare repository
    # to git, which runs the commands its `config` names.
    (root / "e2").mkdir()
    (root / "e2" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    workspace = ConfinedWorkspace(root)

    for path in ("e2/config", "e2/objects/x", "e2/refs/x"):
        with pytest.raises(WorkspaceRefused):
            workspace.write(path, "[core]\n\tfsmonitor = touch pwned\n")
    assert sorted(p.name for p in (root / "e2").iterdir()) == ["HEAD"]


@pytest.mark.parametrize("path", [".git./config", ".GIT /config", "git~1/config", "src/"])
def test_git_aliases_and_a_trailing_slash_are_refused(root: Path, path: str) -> None:
    with pytest.raises(WorkspaceRefused):
        ConfinedWorkspace(root).write(path, "x")


def test_a_failed_write_leaves_the_file_whole(root: Path) -> None:
    workspace = ConfinedWorkspace(root)

    with pytest.raises(UnicodeEncodeError):
        workspace.write("src/app.py", "x = '\ud800'\n")

    assert (root / "src" / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert sorted(p.name for p in (root / "src").iterdir()) == ["app.py"]


def test_a_write_replaces_a_hard_link_and_a_read_refuses_one(root: Path) -> None:
    os.link(root.parent / "secret.txt", root / "linked")
    workspace = ConfinedWorkspace(root)

    with pytest.raises(WorkspaceRefused):
        workspace.read("linked")
    workspace.write("linked", "mine")

    assert (root.parent / "secret.txt").read_text(encoding="utf-8") == "secret"


def test_an_edit_whose_old_text_overlaps_itself_is_not_unique(root: Path) -> None:
    (root / "braces.txt").write_text("}\n}\n}\n", encoding="utf-8")

    with pytest.raises(WorkspaceRefused, match="occurs 2 times"):
        ConfinedWorkspace(root).edit("braces.txt", "}\n}", "")
    assert (root / "braces.txt").read_text(encoding="utf-8") == "}\n}\n}\n"


def test_the_uniqueness_check_stays_fast_on_a_repetitive_file(root: Path) -> None:
    # Walking every overlapping match costs matches x old-text length, minutes
    # here, and an adapter's edit runs on the event loop.
    (root / "a.txt").write_text("a" * 400_000, encoding="utf-8")
    started = monotonic()

    with pytest.raises(WorkspaceRefused, match="occurs 2 times"):
        ConfinedWorkspace(root).edit("a.txt", "a" * 200_000, "")
    assert monotonic() - started < 5


def test_an_edit_keeps_line_endings(root: Path) -> None:
    (root / "crlf.txt").write_bytes(b"a\r\nb\r\n")

    ConfinedWorkspace(root).edit("crlf.txt", "b", "B")

    assert (root / "crlf.txt").read_bytes() == b"a\r\nB\r\n"


async def test_a_tool_error_names_no_path_outside_the_workspace(root: Path) -> None:
    (root / "bin").write_bytes(b"\xff\xfe")
    tools = {tool.name: tool for tool in workspace_tools(ConfinedWorkspace(root))}

    messages = []
    for name, arguments in [
        ("ws_write", {"path": "src/app.py/inner.py", "text": "x"}),
        ("ws_edit", {"path": "bin", "old": "a", "new": "b"}),
        ("ws_write", {"path": "x" * 300, "text": "x"}),
    ]:
        with pytest.raises(ToolReportedError) as raised:
            await tools[name].execute_fn("c", arguments)
        messages.append(str(raised.value.result.content[0].text))  # type: ignore[union-attr]

    assert all(str(root.parent) not in message for message in messages), messages


def test_the_table_wants_an_absolute_workspace(tmp_path: Path) -> None:
    path = tmp_path / "principals.toml"
    path.write_text('[[principal]]\nid = "alice"\nworkspace = "robot/alice"\n', encoding="utf-8")

    with pytest.raises(PrincipalTableError):
        PrincipalTable.load(path)


@pytest.mark.parametrize("where", ["tau-home", "project"])
async def test_a_workspace_in_fram_s_home_or_source_is_refused(
    tmp_path: Path, root: Path, where: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "tau"
    (home / "extensions").mkdir(parents=True)
    monkeypatch.setenv("TAU_HOME", str(home))
    workspace = home / "extensions" if where == "tau-home" else Path(__file__).parent
    chat = FakeChat(audiences={"t": Audience("dm:U1", frozenset({"U1"}))})
    host, provider = _host(tmp_path, chat, workspace, [_say("never")])
    chat.say("t", "draft a fix", user="U1")

    await host.poll_once()
    await host.wait_idle()

    assert provider.calls == []
    assert [type(failure.error).__name__ for failure in host.failures] == ["WorkspaceRefused"]


async def test_the_operator_may_grant_an_adapter_a_workspace(tmp_path: Path, root: Path) -> None:
    # A board's audience is unknown; its every writer is the operator's to trust.
    chat = FakeChat(audiences={"card": Audience("board", frozenset())})
    registry = AdapterRegistry(allow_credentialed=False)
    registry.add(chat)
    provider = FakeProvider(
        [_call("ws_write", {"path": "src/fix.py", "text": "ok\n"}), _say("drafted")]
    )
    host = AdapterHost(
        registry,
        {"chat": WorkspacePolicy()},
        ScopeStore(tmp_path / "home"),
        instances=CodingInstances(provider, "f"),
        workspaces={"chat": root},
    )
    chat.say("card", "draft a fix", user="U9")

    await host.poll_once()
    await host.wait_idle()

    assert (root / "src" / "fix.py").read_text(encoding="utf-8") == "ok\n"
    assert host.failures == []
    with pytest.raises(ValueError, match="no adapter"):
        AdapterHost(
            registry,
            {"chat": WorkspacePolicy()},
            ScopeStore(tmp_path / "home"),
            instances=CodingInstances(provider, "f"),
            workspaces={"mail": root},
        )
    with pytest.raises(WorkspaceRefused):
        AdapterHost(
            registry,
            {"chat": WorkspacePolicy()},
            ScopeStore(tmp_path / "home"),
            instances=CodingInstances(provider, "f"),
            workspaces={"chat": Path(__file__).parent},
        )


def test_a_workspace_may_sit_beside_the_principals_file(tmp_path: Path) -> None:
    # The table is forbidden, not the directory it is in.
    conf = tmp_path / "conf"
    (conf / "ws").mkdir(parents=True)
    principals = conf / "principals.toml"
    principals.write_text("", encoding="utf-8")
    registry = AdapterRegistry(allow_credentialed=False)
    registry.add(FakeChat())

    def host(workspace: Path) -> AdapterHost:
        return AdapterHost(
            registry,
            {"chat": WorkspacePolicy()},
            ScopeStore(tmp_path / "state"),
            instances=CodingInstances(FakeProvider([]), "f"),
            principals_path=principals,
            workspaces={"chat": workspace},
        )

    host(conf / "ws")
    with pytest.raises(WorkspaceRefused, match="overlaps"):
        host(conf)
