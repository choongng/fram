"""The gVisor sandbox's checks, flags and wiring, with Podman faked."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

import tau_coding.sandbox.executor as sandbox_executor
import tau_coding.sandbox.podman as podman
from tau_coding.sandbox import SandboxError, SandboxSettings, start_sandbox, workspace_token_key
from tau_coding.sandbox.executor import (
    NotASocket,
    SandboxPeer,
    code_mounts,
    connect_socket,
    workspace_id,
)
from tau_coding.sandbox.podman import (
    ENVIRONMENT,
    HOSTNAME,
    LABEL,
    SOCKET,
    USER,
    Owner,
    Ran,
    check_image,
    check_installed,
    check_runtime,
    create_argv,
    delete_tree,
    deployment,
    sweep,
    write_accounts,
)
from tau_exec.daemon import WorkspaceOptions, serve_socket
from tau_exec.remote import Vouched

pytestmark = pytest.mark.anyio

PYTHON = f"{sys.version_info[0]}.{sys.version_info[1]}"
INSTALLED = os.path.realpath("/usr/bin/true")
"""A program root installed, with root's directories above it, standing in for the runtime.

Resolved to the file itself, since ``check_installed`` refuses a link and
``/usr/bin/true`` is one on some systems."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def short_path() -> Iterator[Path]:
    """A directory whose sockets' paths fit a Unix socket address."""
    path = Path(tempfile.mkdtemp(prefix="tsb-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox_executor, "_checked", set())


def _settings(**overrides: object) -> SandboxSettings:
    values: dict[str, object] = {"runtime": INSTALLED, "image": "localhost/test:1"}
    values.update(overrides)
    return SandboxSettings(**values)  # type: ignore[arg-type]


def _argv(**overrides: object) -> list[str]:
    values: dict[str, object] = {
        "name": "tau-sandbox-1-2-ab",
        "label": "home",
        "project": Path("/home/someone/project"),
        "sockets": Path("/home/someone/.tau/sandbox/run/tau-sandbox-1-2-ab/s"),
        "code": {"tau_exec": Path("/venv/site-packages/tau_exec")},
        "accounts": Path("/home/someone/.tau/sandbox/run/tau-sandbox-1-2-ab"),
        "uid": 1000,
        "gid": 1000,
    }
    values.update(overrides)
    return create_argv(_settings(), **values)  # type: ignore[arg-type]


def _flag(argv: Sequence[str], name: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == name]


# -- the container's flags ----------------------------------------------------


def test_the_container_has_no_network_no_privileges_and_a_read_only_root() -> None:
    argv = _argv()

    assert _flag(argv, "--network") == ["none"]
    assert _flag(argv, "--runtime") == [INSTALLED]
    assert _flag(argv, "--cap-drop") == ["ALL"]
    assert _flag(argv, "--security-opt") == ["no-new-privileges"]
    assert _flag(argv, "--user") == ["1000:1000"]
    assert _flag(argv, "--userns") == ["keep-id"]
    assert _flag(argv, "--pull") == ["never"]
    assert "--read-only" in argv
    assert "--read-only-tmpfs=false" in argv
    assert "--privileged" not in argv


def test_the_container_is_capped() -> None:
    argv = create_argv(
        _settings(memory_mb=300, cpus=1.5, pids=40, tmp_mb=20),
        name="n",
        label="l",
        project=Path("/p"),
        sockets=Path("/s"),
        code={},
        accounts=Path("/a"),
        uid=1,
        gid=1,
    )

    assert _flag(argv, "--memory") == ["300m"]
    assert _flag(argv, "--memory-swap") == ["300m"]
    assert _flag(argv, "--cpus") == ["1.5"]
    assert _flag(argv, "--pids-limit") == ["40"]
    assert _flag(argv, "--tmpfs") == ["/tmp:size=20m"]


def test_the_environment_is_the_allowlist_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leaked")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    argv = _argv()

    assert _flag(argv, "--env") == [f"{key}={value}" for key, value in ENVIRONMENT.items()]
    assert ENVIRONMENT["HOME"] == "/tmp"
    assert "--http-proxy=false" in argv
    assert not {"--env-host", "--env-file", "-e"} & set(argv)
    assert "leaked" not in " ".join(argv)
    assert "proxy.example" not in " ".join(argv)


def test_only_the_project_and_the_socket_directory_are_writable() -> None:
    mounts = _flag(_argv(), "--mount")

    assert mounts == [
        "type=bind,source=/home/someone/project,target=/workspace",
        "type=bind,source=/home/someone/.tau/sandbox/run/tau-sandbox-1-2-ab/s,target=/run/tau",
        "type=bind,source=/venv/site-packages/tau_exec,target=/opt/tau/tau_exec,readonly",
        "type=bind,source=/home/someone/.tau/sandbox/run/tau-sandbox-1-2-ab/passwd,"
        "target=/etc/passwd,readonly",
        "type=bind,source=/home/someone/.tau/sandbox/run/tau-sandbox-1-2-ab/group,"
        "target=/etc/group,readonly",
    ]


def test_the_container_names_neither_the_machine_nor_the_user(tmp_path: Path) -> None:
    argv = _argv()

    assert _flag(argv, "--hostname") == [HOSTNAME]
    assert "--no-hosts" in argv
    assert ENVIRONMENT["TZ"] == "UTC"
    write_accounts(tmp_path, 1234, 5678)
    assert f"{USER}:x:1234:5678:{USER}:/tmp:/bin/sh\n" in (tmp_path / "passwd").read_text()
    assert (tmp_path / "group").read_text().endswith(f"{USER}:x:5678:\n")


def test_the_container_runs_the_executor_on_its_socket() -> None:
    argv = _argv()

    assert argv[-7:] == [
        "localhost/test:1", "python3", "-P", "-m", "tau_exec.daemon", "--socket", SOCKET,
    ]  # fmt: skip
    assert _flag(argv, "--label") == [f"{LABEL}=home"]
    assert _flag(argv, "--workdir") == ["/workspace"]
    # An init as PID 1 reaps what is orphaned: the executor would leave zombies.
    assert "--init" in argv


def test_a_path_that_would_split_the_mount_option_is_refused() -> None:
    with pytest.raises(SandboxError, match="commas"):
        _argv(project=Path("/home/someone/a,target=/etc"))


def test_the_executor_mounts_this_tau_and_its_dependencies() -> None:
    mounts = code_mounts()

    assert {"tau_exec", "tau_wire", "cbor2", "PIL"} <= set(mounts)
    assert all(path.exists() for path in mounts.values())
    assert not any(name.endswith(".dist-info") or name == ".." for name in mounts)


# -- settings -----------------------------------------------------------------


@pytest.mark.parametrize("field", ["memory_mb", "pids", "tmp_mb", "cpus"])
@pytest.mark.parametrize("value", [0, -1, None, True])
def test_every_limit_is_required(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        SandboxSettings(**{field: value})  # type: ignore[arg-type]


def test_the_default_image_is_for_this_python() -> None:
    assert SandboxSettings().image == f"localhost/fram-workload:{PYTHON}"


# -- the runtime and the image ------------------------------------------------


def _stat(uid: int, mode: int) -> os.stat_result:
    return os.stat_result((mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))


def test_an_installed_runtime_is_accepted() -> None:
    check_installed(INSTALLED)


@pytest.mark.parametrize(
    ("owner", "mode", "at"),
    [
        (1000, stat.S_IFREG | 0o755, "/usr/local/runsc"),
        (0, stat.S_IFREG | 0o775, "/usr/local/runsc"),
        (0, stat.S_IFREG | 0o644, "/usr/local/runsc"),
        (0, stat.S_IFDIR | 0o777, "/usr/local"),
        (1000, stat.S_IFDIR | 0o755, "/usr"),
    ],
)
def test_a_runtime_this_account_could_change_is_refused(owner: int, mode: int, at: str) -> None:
    def lstat(path: Path) -> os.stat_result:
        if str(path) == at:
            return _stat(owner, mode)
        kind = stat.S_IFREG if str(path) == "/usr/local/runsc" else stat.S_IFDIR
        return _stat(0, kind | 0o755)

    with pytest.raises(SandboxError):
        check_installed("/usr/local/runsc", lstat)


def test_a_runtime_named_through_a_link_or_relatively_is_refused(tmp_path: Path) -> None:
    (tmp_path / "runsc").symlink_to(INSTALLED)
    with pytest.raises(SandboxError, match="link"):
        check_installed(str(tmp_path / "runsc"))
    with pytest.raises(SandboxError, match="absolute"):
        check_installed("runsc")


class FakePodman:
    """Answers Podman's commands as a test says, recording them."""

    def __init__(self, **said: Ran) -> None:
        self.said = said
        self.ran: list[list[str]] = []

    async def __call__(self, argv: Sequence[str], seconds: float) -> Ran:
        self.ran.append(list(argv))
        return self.said.get(argv[1], Ran(0, "", ""))


async def test_root_is_refused() -> None:
    podman = FakePodman()
    with pytest.raises(SandboxError, match="root"):
        await check_runtime(_settings(), podman, uid=0)
    assert podman.ran == []


async def test_a_podman_that_is_not_rootless_is_refused() -> None:
    with pytest.raises(SandboxError, match="rootless"):
        await check_runtime(_settings(), FakePodman(info=Ran(0, "false\n", "")), uid=1000)
    await check_runtime(_settings(), FakePodman(info=Ran(0, "true\n", "")), uid=1000)


class Checked(FakePodman):
    """Runs the image check as an image that says `release`, and makes its socket or not."""

    def __init__(
        self,
        release: str,
        *,
        python: str = PYTHON,
        ipython: str = "ipython",
        socket_made: bool = True,
    ) -> None:
        super().__init__()
        self.release = release
        self.python = python
        self.ipython = ipython
        self.socket_made = socket_made

    async def __call__(self, argv: Sequence[str], seconds: float) -> Ran:
        self.ran.append(list(argv))
        if argv[1] != "run":
            return Ran(0, "", "")
        source = next(m for m in _flag(argv, "--mount") if m.endswith("target=/run/tau"))
        sockets = Path(source.split(",")[1].removeprefix("source="))
        path = sockets / "check"
        if self.socket_made:
            with socket.socket(socket.AF_UNIX) as made:
                made.bind(str(path))
        else:
            path.write_text("")
        return Ran(0, f"{self.python} {self.ipython} {self.release}\n", "")


async def _check(podman: FakePodman, short_path: Path) -> None:
    await check_image(
        _settings(), podman, sockets=short_path, name="check", label="l", uid=1000, gid=1000
    )


async def test_an_image_that_runs_under_gvisor_and_makes_a_host_socket_passes(
    short_path: Path,
) -> None:
    podman = Checked("4.19.0-gvisor")
    await _check(podman, short_path)

    run = next(argv for argv in podman.ran if argv[1] == "run")
    assert _flag(run, "--network") == ["none"]
    assert _flag(run, "--pull") == ["never"]


async def test_an_image_not_run_by_gvisor_is_refused(short_path: Path) -> None:
    with pytest.raises(SandboxError, match="not gVisor"):
        await _check(Checked("6.12.0-amd64"), short_path)


async def test_a_runtime_without_host_sockets_is_refused(short_path: Path) -> None:
    with pytest.raises(SandboxError, match="host-uds"):
        await _check(Checked("4.19.0-gvisor", socket_made=False), short_path)


async def test_an_image_with_another_python_is_refused(short_path: Path) -> None:
    with pytest.raises(SandboxError, match="Python 2.7"):
        await _check(Checked("4.19.0-gvisor", python="2.7"), short_path)


async def test_an_image_without_ipython_is_used_with_a_warning(
    short_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (short_path / "with").mkdir()
    (short_path / "without").mkdir()
    await _check(Checked("4.19.0-gvisor"), short_path / "with")
    assert "IPython" not in caplog.text

    await _check(Checked("4.19.0-gvisor", ipython="-"), short_path / "without")
    assert "has no IPython 8 or later" in caplog.text


async def test_an_image_that_is_not_here_is_not_pulled(short_path: Path) -> None:
    podman = FakePodman(image=Ran(1, "", ""))
    with pytest.raises(SandboxError, match="build it"):
        await _check(podman, short_path)
    assert [argv[1] for argv in podman.ran] == ["image"]


# -- keys and identity --------------------------------------------------------


def test_each_project_gets_its_own_token_key_and_never_the_home_key() -> None:
    home_key = b"k" * 32
    first = workspace_token_key(home_key, workspace_id(Path("/p/one")))
    second = workspace_token_key(home_key, workspace_id(Path("/p/two")))

    assert len(first) == 32
    assert first != second
    assert home_key not in (first, second)
    assert first == workspace_token_key(home_key, workspace_id(Path("/p/one")))
    assert first != workspace_token_key(b"j" * 32, workspace_id(Path("/p/one")))
    assert "/" not in workspace_id(Path("/p/one"))


# -- the sweep ----------------------------------------------------------------


async def test_the_sweep_removes_only_what_ended_processes_left(tmp_path: Path) -> None:
    alive = Owner.this_process()
    dead = Owner(2**22 + 1, 1)
    mine, left = alive.container_name(), dead.container_name()
    for name in (mine, left):
        (tmp_path / name / "s").mkdir(parents=True)
    podman = FakePodman(ps=Ran(0, f"{mine}\n{left}\nsomeone-elses\n", ""))

    await sweep(_settings(), podman, label="home", run_dir=tmp_path)

    removed = [argv[-1] for argv in podman.ran if argv[1] == "rm"]
    assert removed == [left]
    assert _flag(podman.ran[0], "--filter") == [f"label={LABEL}=home"]
    assert (tmp_path / mine).exists()
    assert not (tmp_path / left).exists()


def test_each_tau_home_labels_its_containers_apart(tmp_path: Path) -> None:
    assert deployment(tmp_path / "a") != deployment(tmp_path / "b")


# -- the socket ---------------------------------------------------------------


async def test_only_a_socket_is_connected_to(short_path: Path) -> None:
    (short_path / "file").write_text("")
    (short_path / "link").symlink_to(short_path / "file")

    with pytest.raises(NotASocket):
        await connect_socket(short_path / "file")
    with pytest.raises(NotASocket):
        await connect_socket(short_path / "link")


# -- start_sandbox, with the container's executor served here ---------------


class Containers(FakePodman):
    """Podman whose containers are `tau_exec` daemons served in this process.

    Each serves the socket where its container would, in the directory
    mounted at ``/run/tau``.
    """

    def __init__(self, *, starts: bool = True) -> None:
        super().__init__()
        self.starts = starts
        self.created: dict[str, list[str]] = {}
        self.running: dict[str, tuple[asyncio.Event, asyncio.Task[None]]] = {}

    async def __call__(self, argv: Sequence[str], seconds: float) -> Ran:
        self.ran.append(list(argv))
        if argv[1] == "--runtime-flag":
            # gVisor's own network, with only loopback (`start_argv`).
            assert argv[2:4] == ["network=none", "start"]
            argv = [argv[0], *argv[3:]]
        command = argv[1]
        if command == "info":
            return Ran(0, "true\n", "")
        if command == "run":
            return await Checked("4.19.0-gvisor")(argv, seconds)
        if command == "create":
            self.created[argv[argv.index("--name") + 1]] = list(argv)
        elif command == "start" and self.starts:
            name = argv[-1]
            source = next(m for m in _flag(self.created[name], "--mount") if "/run/tau" in m)
            path = Path(source.split(",")[1].removeprefix("source=")) / "exec"
            stop = asyncio.Event()
            self.running[name] = (stop, asyncio.create_task(serve_socket(path, stop)))
        elif command == "rm":
            await self.end(argv[-1])
        elif command == "inspect":
            return Ran(0, json.dumps({"Running": False, "ExitCode": 1}), "")
        return Ran(0, "", "")

    async def end(self, name: str) -> None:
        if name in self.running:
            stop, task = self.running.pop(name)
            stop.set()
            await task


async def _start(short_path: Path, podman: FakePodman) -> object:
    project = short_path / "project"
    project.mkdir(exist_ok=True)
    return await start_sandbox(
        project,
        home=short_path / "tau",
        home_key=b"k" * 32,
        settings=_settings(),
        run=podman,
    )


async def test_the_executor_is_reached_in_its_container_and_vouched_for(short_path: Path) -> None:
    podman = Containers()
    workspace = await _start(short_path, podman)
    info = await workspace.info()  # type: ignore[attr-defined]

    assert info.placement == "container"
    assert info.root == "/workspace"
    assert info.workspace_id == workspace_id((short_path / "project").resolve())
    (name,) = podman.created
    assert name.startswith(f"tau-sandbox-{os.getpid()}-")
    commands = [argv[1] for argv in podman.ran]
    assert commands.index("info") < commands.index("run") < commands.index("create")

    await workspace.aclose()  # type: ignore[attr-defined]
    assert ["podman", "rm", "--force", "--time", "2", name] in podman.ran
    assert not podman.running
    assert not (short_path / "tau" / "sandbox" / "run" / name).exists()


async def test_a_container_whose_executor_never_listens_is_removed(
    short_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox_executor, "CONNECT_SECONDS", 0.3)
    podman = Containers(starts=False)

    with pytest.raises(SandboxError, match="exited with status 1 before its executor listened"):
        await _start(short_path, podman)
    (name,) = podman.created
    assert ["podman", "rm", "--force", "--time", "2", name] in podman.ran
    assert not (short_path / "tau" / "sandbox" / "run" / name).exists()


async def test_the_image_is_checked_once(short_path: Path) -> None:
    podman = Containers()
    for _ in range(2):
        workspace = await _start(short_path, podman)
        await workspace.aclose()  # type: ignore[attr-defined]

    assert [argv[1] for argv in podman.ran].count("run") == 1
    (check,) = [argv for argv in podman.ran if argv[1] == "run"]
    assert "--passwd=false" in check
    assert _flag(check, "--hostname") == [HOSTNAME]


@pytest.mark.parametrize(
    "where",
    ["", "outer", "outer/.tau", "outer/.tau/sessions", ".ssh", ".config/app", ".local", ".gnupg"],
)
async def test_a_directory_holding_secrets_is_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / where
    project.mkdir(parents=True, exist_ok=True)
    podman = Containers()

    with pytest.raises(SandboxError, match="not mounted"):
        await start_sandbox(
            project,
            home=tmp_path / "outer" / ".tau",
            home_key=b"k" * 32,
            settings=_settings(),
            run=podman,
        )
    assert podman.ran == []


async def test_the_executor_is_given_container_paths_and_its_own_key(
    short_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: dict[str, Any] = {}

    async def attach(open_executor: object, options: WorkspaceOptions, **kwargs: Any) -> None:
        given.update(kwargs, options=options)

    monkeypatch.setattr(sandbox_executor, "attach", attach)
    await _start(short_path, Containers())

    options = given["options"]
    identity = workspace_id((short_path / "project").resolve())
    assert (options.root, options.state_dir, options.jobs_dir) == (
        "/workspace",
        "/tmp/tau-exec",
        None,
    )
    assert options.token_key == workspace_token_key(b"k" * 32, identity)
    assert given["vouched"] == Vouched(
        placement="container", workspace_id=identity, max_read_bytes=64 * 1024 * 1024
    )


# -- review: settling, stopping, deleting, cancelling ---------------------------


def _peer(podman: FakePodman, directory: Path) -> SandboxPeer:
    return SandboxPeer("c1", directory, _settings(memory_mb=300), podman)


@pytest.mark.parametrize(
    ("state", "said"),
    [
        ({"Running": False, "OOMKilled": True, "ExitCode": 137}, "past its memory limit (300 MiB)"),
        (
            {"Running": False, "OOMKilled": False, "ExitCode": 137},
            "killed (status 137): by its memory limit (300 MiB)",
        ),
        ({"Running": False, "ExitCode": 2}, "exited with status 2"),
    ],
)
async def test_settle_says_how_the_container_ended(
    tmp_path: Path, state: dict[str, object], said: str
) -> None:
    peer = _peer(FakePodman(inspect=Ran(0, json.dumps(state), "")), tmp_path)

    await peer.settle(1.0)

    assert peer.describe_exit().startswith("the sandbox container c1 ")
    assert said in peer.describe_exit()


@pytest.mark.parametrize("ran", [Ran(0, json.dumps({"Running": True}), ""), Ran(125, "", "gone")])
async def test_settle_says_nothing_it_does_not_know(tmp_path: Path, ran: Ran) -> None:
    peer = _peer(FakePodman(inspect=ran), tmp_path)

    await peer.settle(1.0)

    assert peer.describe_exit() == "the sandbox container c1 is no longer answering"


async def test_a_container_that_cannot_be_removed_keeps_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tau_coding.sandbox.podman.REMOVE_SECONDS", 0.0)
    directory = tmp_path / "c1"
    directory.mkdir()
    peer = _peer(FakePodman(rm=Ran(125, "", "container state improper")), directory)

    with pytest.raises(SandboxError, match="cannot be removed"):
        await peer.stop(0)
    assert directory.exists()
    assert not peer.ended


def test_a_tree_deeper_than_the_stack_and_the_open_files_is_deleted(tmp_path: Path) -> None:
    left = tmp_path / "left"
    left.mkdir()
    # Built from the inside out, since a path this long cannot be named.
    for _ in range(5000):
        outer = tmp_path / "outer"
        outer.mkdir()
        (outer / "file").write_text("x")
        left.chmod(0o700)
        left.rename(outer / "a")
        (outer / "a").chmod(0o500)
        outer.rename(left)

    delete_tree(left)

    assert not left.exists()


def test_deleting_a_tree_stops_at_its_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    left = tmp_path / "left"
    left.mkdir()
    (left / "file").write_text("x")

    delete_tree(left, seconds=-1.0)
    assert left.exists() and "took too long" in caplog.text

    delete_tree(left)
    assert not left.exists()


def test_a_directory_swapped_for_a_link_while_deleting_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    (outside / "keep").write_text("x")
    outside.chmod(0o500)
    left = tmp_path / "left"
    (left / "a").mkdir(parents=True)
    delete_files = podman._delete_files

    def swap(directory: int, deadline: float) -> list[str]:
        below = delete_files(directory, deadline)
        if "a" in below:
            (left / "a").rmdir()
            (left / "a").symlink_to(outside)
        return below

    monkeypatch.setattr(podman, "_delete_files", swap)
    delete_tree(left)

    assert (outside / "keep").exists()
    assert stat.S_IMODE(outside.stat().st_mode) == 0o500


def test_deleting_what_a_container_left_follows_no_link(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o500)
    left = tmp_path / "left"
    (left / "locked").mkdir(parents=True)
    (left / "locked" / "file").write_text("x")
    (left / "locked").chmod(0o000)
    (left / "link").symlink_to(outside)

    delete_tree(left)

    assert not left.exists()
    assert stat.S_IMODE(outside.stat().st_mode) == 0o500


async def test_a_cancelled_image_check_removes_its_container(short_path: Path) -> None:
    class Hangs(FakePodman):
        async def __call__(self, argv: Sequence[str], seconds: float) -> Ran:
            self.ran.append(list(argv))
            if argv[1] == "run":
                await asyncio.sleep(30)
            return Ran(0, "", "")

    podman = Hangs()
    task = asyncio.ensure_future(_check(podman, short_path))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert ["podman", "rm", "--force", "--time", "2", "check"] in podman.ran


@pytest.mark.parametrize("image", ["-v", "--privileged", "a b"])
def test_an_image_that_is_not_a_name_is_refused(image: str) -> None:
    with pytest.raises(ValueError, match="not an image name"):
        _settings(image=image)
