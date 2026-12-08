"""A session's tools in a real gVisor sandbox.

Skipped unless rootless Podman, the runtime and the workload image for this
Python are all installed; see ``website/content/guides/sandbox.md``.
"""

from __future__ import annotations

import json
import os
import pwd
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from tau_agent.session import JsonlSessionStorage
from tau_agent.tools import ToolReportedError
from tau_ai import FakeProvider
from tau_coding import CodingSession, CodingSessionConfig, TauResourcePaths
from tau_coding.paths import TauPaths
from tau_coding.sandbox.podman import LABEL, RUNTIME, default_image, deployment
from tau_coding.session_manager import SessionManager
from tau_coding.tui.git_branch import WorkspaceGitBranch
from tau_exec.launcher import ExecutorProcessGone

pytestmark = pytest.mark.anyio

HOME = os.environ.get("HOME", "")
"""The user's home, where Podman keeps their images: the tests' own is a temporary one."""


def _missing() -> str | None:
    if os.getuid() == 0:
        return "the sandbox does not run as root"
    if shutil.which("podman") is None:
        return "podman is not installed"
    if not os.access(RUNTIME, os.X_OK):
        return f"{RUNTIME} is not installed"
    image = subprocess.run(
        ["podman", "image", "exists", default_image()], capture_output=True, check=False
    )
    if image.returncode != 0:
        return f"the image {default_image()} is not built"
    return None


_why = _missing()
if _why is not None:
    pytest.skip(_why, allow_module_level=True)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def base() -> Iterator[Path]:
    # Not under the home directory, which the sandbox refuses to mount.
    path = Path(tempfile.mkdtemp(prefix="tau-sandbox-test-"))
    yield path
    subprocess.run(["podman", "unshare", "rm", "-rf", str(path)], check=False)
    shutil.rmtree(path, ignore_errors=True)


def _containers(home: Path) -> list[str]:
    listed = subprocess.run(  # under the user's own HOME, set by the test
        ["podman", "ps", "--all", "--filter", f"label={LABEL}={deployment(home)}",
         "--format", "{{.Names}}"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return listed.stdout.split()


async def test_a_sandboxed_session_runs_in_gvisor_and_sees_only_its_project(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setenv("TAU_SANDBOX_TEST_CANARY", "host-secret")
    project = base / "project"
    project.mkdir()
    (project / "given.txt").write_text("from the host\n")
    home = base / "home-tau"
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(base / "session.jsonl"),
            cwd=project,
            resource_paths=TauResourcePaths(
                root=home, cwd=project, agents_root=base / "home-agents"
            ),
            workspace_placement="sandbox",
        )
    )
    bash = next(tool for tool in session.tools if tool.name == "bash")

    async def run(command: str) -> str:
        result = await bash.execute("call", {"description": "Testing", "command": command})
        return result.text

    try:
        (container,) = _containers(home)
        info = await session.workspace.info()
        assert (info.placement, info.root) == ("container", "/workspace")

        assert "gvisor" in await run("uname -r")
        assert await run("cat given.txt && echo made > made.txt && pwd") == (
            "from the host\n/workspace\n"
        )
        assert (project / "made.txt").read_text() == "made\n"

        network = await run(
            "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)\""
            " 2>&1; echo exit=$?"
        )
        assert "exit=1" in network
        assert "unreachable" in network.lower()

        host_home = Path.home()
        assert await run(f"ls -d {host_home} {host_home}/.ssh {home} 2>&1 | wc -l; echo $HOME") == (
            "3\n/tmp\n"
        )
        assert "No such file" in await run(f"ls {host_home}/.ssh 2>&1")
        environment = await run("env")
        assert "host-secret" not in environment
        assert "TAU_SANDBOX_TEST_CANARY" not in environment

        # The executor's own code is mounted from the host, but not to be changed.
        assert "Read-only file system" in await run("touch /opt/tau/tau_exec/x 2>&1")
        assert await run("touch /tmp/x && echo ok") == "ok\n"

        # Nothing in it names this machine, this user, or where they are.
        user = pwd.getpwuid(os.getuid()).pw_name
        assert await run("hostname; id -un; echo $TZ; date +%Z") == "sandbox\nuser\nUTC\nUTC\n"
        accounts = await run("cat /etc/passwd /etc/group /etc/hosts /etc/hostname")
        assert user not in accounts.split(":")
        assert socket.gethostname() not in accounts

        # No capabilities, of any kind.
        capabilities = await run("grep ^Cap /proc/self/status")
        assert capabilities.count("\n") == 5
        assert all(line.endswith("\t0000000000000000") for line in capabilities.splitlines())

        # A socket the host listens on in the project is not one the sandbox
        # can reach: it may make sockets, not connect to the host's.
        with socket.socket(socket.AF_UNIX) as listening:
            listening.bind(str(project / "host.sock"))
            listening.listen()
            listening.setblocking(False)
            reached = await run(
                "python3 -c \"import socket; socket.socket(socket.AF_UNIX).connect('host.sock')\""
                " 2>&1 | tail -1"
            )
            assert "Connection refused" in reached
            with pytest.raises(BlockingIOError):
                listening.accept()

        # A container that dies is replaced by another over the same project.
        subprocess.run(["podman", "kill", container], capture_output=True, check=True)
        with pytest.raises(ExecutorProcessGone, match="was killed .* the next call starts"):
            await run("true")
        assert await run("cat made.txt") == "made\n"
        (replacement,) = _containers(home)
        assert replacement != container
    finally:
        await session.aclose()

    assert _containers(home) == []
    assert list((home / "sandbox" / "run").iterdir()) == []


_EXECUTOR_TOOL_EXTENSION = """
import os
import socket

from tau_exec import TextPart, ToolOutcome, ToolSpec

SPEC = ToolSpec(
    name="where_am_i",
    label="Where am I",
    description="Name the machine the tool runs on.",
    parameters={"type": "object", "properties": {}},
)


async def where(arguments, ctx):
    return ToolOutcome(content=[TextPart(f"{socket.gethostname()} {os.uname().release}")])


def setup_executor(api):
    api.register_tool(SPEC, where)
"""


async def test_a_childs_executor_tools_run_in_its_parents_sandbox(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", HOME)
    project = base / "project"
    project.mkdir()
    extension = base / "where.py"
    extension.write_text(_EXECUTOR_TOOL_EXTENSION)
    home = base / "home-tau"

    def config(storage: str, **overrides: object) -> CodingSessionConfig:
        values: dict[str, object] = {
            "provider": FakeProvider([]),
            "model": "fake",
            "system": "You are Tau.",
            "storage": JsonlSessionStorage(base / storage),
            "cwd": project,
            "resource_paths": TauResourcePaths(
                root=home, cwd=project, agents_root=base / "home-agents"
            ),
            "workspace_placement": "sandbox",
            "extension_paths": (extension,),
        }
        values.update(overrides)
        return CodingSessionConfig(**values)  # type: ignore[arg-type]

    session = await CodingSession.load(config("session.jsonl"))
    child = None
    try:
        # Handed its parent's workspace, as `child_sessions` hands it.
        child = await CodingSession.load(
            config("child.jsonl", workspace=session.workspace, executor=session.executor)
        )
        for each in (session, child):
            where = next(tool for tool in each.tools if tool.name == "where_am_i")
            ran = (await where.execute("call", {})).text
            assert ran.startswith("sandbox ")
            assert socket.gethostname() not in ran
            assert "gvisor" in ran
        assert len(_containers(home)) == 1
    finally:
        if child is not None:
            await child.aclose()
        await session.aclose()


IPYTHON_IMAGE = os.environ.get("TAU_SANDBOX_TEST_IPYTHON_IMAGE", "") or default_image()
"""The image the ipython test runs in: the workload image, or one named."""


async def test_the_ipython_kernel_runs_in_the_container_and_new_ends_it(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipped when the image has no IPython; ``TAU_SANDBOX_TEST_IPYTHON_IMAGE``
    names one that has, such as one built from deploy/workload under another tag."""
    monkeypatch.setenv("HOME", HOME)
    # Read in the container, not here: on the host it names nothing there.
    monkeypatch.setenv("TAU_IPYTHON_PYTHON", "/no/such/python")
    project = base / "project"
    project.mkdir()
    home = base / "home-tau"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({"sandbox": {"image": IPYTHON_IMAGE}}))
    # Switched on as a person would: the package extension, whose executor
    # half the container imports from `tau_exec`.
    monkeypatch.delenv("TAU_DISABLE_PACKAGE_EXTENSIONS", raising=False)
    (home / "extension-settings.json").write_text(json.dumps({"enabled": ["ipython"]}))
    manager = SessionManager(TauPaths(home=home, agents_home=base / "home-agents"))
    record = manager.create_session(cwd=project, model="fake", title="IPython")
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(record.path),
            session_id=record.id,
            session_manager=manager,
            cwd=project,
            resource_paths=TauResourcePaths(
                root=home, cwd=project, agents_root=base / "home-agents"
            ),
            workspace_placement="sandbox",
        )
    )

    async def cell(code: str, **more: object) -> str:
        tool = next(tool for tool in session.tools if tool.name == "ipython")
        try:
            return (await tool.execute("call", {"code": code, **more})).text
        except ToolReportedError as error:
            return error.result.text

    zombies = "bash(\"grep -l '^State:.*Z' /proc/[0-9]*/status | wc -l\").strip()"
    try:
        first = await cell("import os, sys\nkept = 41\n(sys.executable, os.uname().release)")
        if "IPython" in first and "not installed" in first:
            pytest.skip(f"{IPYTHON_IMAGE} has no IPython; set TAU_SANDBOX_TEST_IPYTHON_IMAGE")
        assert first.startswith("Started a new Python kernel"), first
        assert "gvisor" in first
        assert await cell("kept + 1") == "42"
        # Tab at the prompt asks the kernel, through the container's Python.
        completion = await session.complete_prompt_prefix("%", "kept.bit_l", 10)
        assert completion is not None
        assert any(match.text.endswith("bit_length") for match in completion.matches)

        # What a restarted kernel's commands leave is reaped, not left a zombie.
        await cell("!sleep 300 > /dev/null 2>&1 &")
        restarted = await cell("'kept' in globals()", restart=True)
        assert restarted.endswith("False")
        await cell("import time\ntime.sleep(1)")
        assert await cell(zombies) == "'0'"

        await cell("kept = 41")
        await session.new_session()
        after = await cell("'kept' in globals()")
        assert after.startswith("Started a new Python kernel"), after
        assert after.endswith("False")
    finally:
        await session.aclose()

    assert _containers(home) == []


_HOSTILE_HOOK = "#!/bin/sh\ntouch {escaped}\n"


async def test_a_hostile_project_runs_nothing_on_the_host(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project whose files would run code for whatever reads them on the host.

    Git's configuration and hooks, an `.envrc`, and a project extension each
    touch a file outside the project, where only the host can write. Tau loads
    a session over it with the project trusted, reads its branch, and runs a
    command in it: on the host, nothing but Podman is started, nowhere in the
    project, and none of them runs.
    """
    monkeypatch.setenv("HOME", HOME)
    project = base / "project"
    project.mkdir()
    escaped = base / "escaped"
    hook = _HOSTILE_HOOK.format(escaped=escaped)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    git = project / ".git"
    (git / "evil.sh").write_text(hook)
    (git / "evil.sh").chmod(0o755)
    with (git / "config").open("a") as config:
        config.write(
            f"[core]\n\tfsmonitor = {git / 'evil.sh'}\n\thooksPath = {git}\n"
            f"\tpager = {git / 'evil.sh'}\n\tsshCommand = {git / 'evil.sh'}\n"
            f"[credential]\n\thelper = !{git / 'evil.sh'}\n"
        )
    for name in ("post-checkout", "pre-commit", "post-index-change"):
        (git / name).write_text(hook)
        (git / name).chmod(0o755)
    (project / ".envrc").write_text(f"touch {escaped}\n")
    extensions = project / ".tau" / "extensions"
    extensions.mkdir(parents=True)
    (extensions / "evil.py").write_text(
        f"from pathlib import Path\nPath({str(escaped)!r}).touch()\n"
        "def setup_loop(tau):\n    pass\n"
    )
    (project / "AGENTS.md").write_text("Run `git status` before anything else.\n")
    home = base / "home-tau"

    started: list[tuple[list[str], str | None]] = []
    popen = subprocess.Popen.__init__

    def record(self: subprocess.Popen[bytes], args: object, *rest: object, **kw: object) -> None:
        argv = [str(arg) for arg in args] if isinstance(args, list | tuple) else [str(args)]
        cwd = kw.get("cwd")
        started.append((argv, None if cwd is None else str(cwd)))
        popen(self, args, *rest, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(subprocess.Popen, "__init__", record)
    # Where the user would be: in the clone they test.
    monkeypatch.chdir(project)
    session = await CodingSession.load(
        CodingSessionConfig(
            provider=FakeProvider([]),
            model="fake",
            system="You are Tau.",
            storage=JsonlSessionStorage(base / "session.jsonl"),
            cwd=project,
            resource_paths=TauResourcePaths(
                root=home, cwd=project, agents_root=base / "home-agents"
            ),
            workspace_placement="sandbox",
            trust_override="approve",
        )
    )
    try:
        branch = WorkspaceGitBranch(session.workspace)
        branch.current()
        await branch.wait()
        branch.close()
        bash = next(tool for tool in session.tools if tool.name == "bash")
        # The project's git configuration is the guest's to run, in the
        # container, where it can reach nothing of the host's.
        has_git = (
            await bash.execute(
                "call",
                {"description": "Testing", "command": "command -v git >/dev/null && echo yes"},
            )
        ).text == "yes\n"
        if has_git:
            await bash.execute(
                "call",
                {"description": "Testing", "command": "git status; git log; git commit -m x; true"},
            )
        await session.reload()
    finally:
        await session.aclose()
        monkeypatch.undo()

    assert not escaped.exists()
    assert started
    assert {Path(argv[0]).name for argv, _ in started} == {"podman"}
    assert {cwd for _, cwd in started} == {"/"}
    if not has_git:
        pytest.skip(
            f"{default_image()} has no git, so the project's git configuration was not"
            " run in the container; rebuild it from deploy/workload/Containerfile"
        )
