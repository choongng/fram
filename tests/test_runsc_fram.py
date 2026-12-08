"""`deploy/runsc-fram`, the runtime rootless Podman runs each sandbox with.

The wrapper is run with stand-ins for `runsc` and `systemd-run` that print
what they were given: the test sees which runsc command a call becomes, and the
limits a `create` carries into its scope. It needs `jq`, as the wrapper does.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WRAPPER = Path(__file__).resolve().parents[1] / "deploy" / "runsc-fram"
FLAGS = ["--ignore-cgroups", "--host-uds=create"]
LIMITS = {
    "memory": {"limit": 1 << 30},
    "cpu": {"quota": 150_000, "period": 100_000},
    "pids": {"limit": 512},
}

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="the wrapper needs jq")


def _wrapper(tmp_path: Path) -> tuple[Path, Path]:
    """The wrapper, its `runsc` and `PATH` pointed at stand-ins in `tmp_path`."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("runsc", "systemd-run"):
        stub = stubs / name
        stub.write_text(f'#!/bin/sh\necho {name}\nfor a in "$@"; do echo "$a"; done\n')
        stub.chmod(0o755)
    text = WRAPPER.read_text(encoding="utf-8")
    for old, new in (
        ("PATH=/usr/bin:/bin\n", f"PATH={stubs}:/usr/bin:/bin\n"),
        ("RUNSC=/usr/bin/runsc\n", f"RUNSC={stubs}/runsc\n"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    wrapper = tmp_path / "runsc-fram"
    wrapper.write_text(text)
    wrapper.chmod(0o755)
    return wrapper, stubs


def _run(wrapper: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(wrapper), *args], capture_output=True, text=True, timeout=30)


def _create(tmp_path: Path, resources: object) -> subprocess.CompletedProcess[str]:
    wrapper, _ = _wrapper(tmp_path)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    config = {"linux": {"resources": resources}} if resources is not None else {"linux": {}}
    (bundle / "config.json").write_text(json.dumps(config))
    return _run(wrapper, "--root", "/r", "create", "--bundle", str(bundle), "abc123")


def test_every_runsc_command_lets_the_sandbox_make_its_socket(tmp_path: Path) -> None:
    wrapper, _ = _wrapper(tmp_path)
    ran = _run(wrapper, "--root", "/r", "start", "abc123")
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split("\n")[:-1] == ["runsc", *FLAGS, "--root", "/r", "start", "abc123"]


def test_a_create_runs_in_a_scope_holding_its_limits(tmp_path: Path) -> None:
    ran = _create(tmp_path, LIMITS)
    assert ran.returncode == 0, ran.stderr
    stubs = tmp_path / "stubs"
    bundle = tmp_path / "bundle"
    assert ran.stdout.split("\n")[:-1] == [
        "systemd-run",
        "--user", "--scope", "--quiet", "--collect", "--unit=runsc-abc123",
        "-p", f"MemoryMax={1 << 30}", "-p", "MemorySwapMax=0",
        "-p", "CPUQuota=150%", "-p", "TasksMax=512",
        f"{stubs}/runsc", *FLAGS, "--root", "/r", "create", "--bundle", str(bundle), "abc123",
    ]  # fmt: skip


def test_a_tiny_cpu_share_is_one_percent_and_a_fraction_is_floored(tmp_path: Path) -> None:
    limits = {**LIMITS, "cpu": {"quota": 1_000, "period": 1_000_000}, "memory": {"limit": 1.5e9}}
    ran = _create(tmp_path, limits)
    assert ran.returncode == 0, ran.stderr
    assert "CPUQuota=1%" in ran.stdout.split()
    assert "MemoryMax=1500000000" in ran.stdout.split()


@pytest.mark.parametrize(
    "resources",
    [
        None,
        {},
        {key: value for key, value in LIMITS.items() if key != "pids"},
        {**LIMITS, "memory": {"limit": 0}},
        {**LIMITS, "cpu": {"quota": 150_000}},
        {**LIMITS, "memory": {"limit": "1 -p Foo=bar"}},
        {**LIMITS, "pids": {"limit": -1}},
    ],
)
def test_a_create_without_every_limit_is_refused(tmp_path: Path, resources: object) -> None:
    ran = _create(tmp_path, resources)
    assert ran.returncode != 0
    assert ran.stdout == ""
    assert "must have a memory, CPU and process limit" in ran.stderr
