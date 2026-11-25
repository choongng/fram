"""Tests that run git act on their own repositories, whatever they inherit."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import GIT_REPOSITORY_VARIABLES

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_the_variables_that_redirect_git_are_gone_from_a_tests_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert not [name for name in GIT_REPOSITORY_VARIABLES if name in os.environ]

    # A child process inherits the cleaned environment.
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    top = subprocess.run(
        ["git", "-C", str(tmp_path / "repo"), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert Path(top) == (tmp_path / "repo").resolve()


SAMPLE_TEST = """
import subprocess
from pathlib import Path


def test_builds_a_throwaway_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "file.txt").write_text("x", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "add", "file.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "sample"], check=True)
"""


def test_a_git_running_test_keeps_to_its_own_repository_under_an_inherited_git_dir(
    tmp_path: Path,
) -> None:
    # As `git rebase -x` leaves things: the suite starts with `GIT_DIR` set.
    # Were it inherited, the sample's `git init` would make a repository at
    # that path and commit there, not in its temporary directory.
    sample = tmp_path / "sample"
    sample.mkdir()
    (sample / "test_sample.py").write_text(SAMPLE_TEST, encoding="utf-8")
    elsewhere = tmp_path / "elsewhere.git"
    env = {
        **os.environ,
        "GIT_DIR": str(elsewhere),
        "GIT_WORK_TREE": str(tmp_path),
        "GIT_INDEX_FILE": str(elsewhere / "index"),
        # The suite's conftest, loaded as a plugin, is what cleans the variables.
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(REPO_ROOT / "tests"), os.environ.get("PYTHONPATH")])
        ),
    }

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "conftest"],
        cwd=sample,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed" in run.stdout
    assert not elsewhere.exists()
