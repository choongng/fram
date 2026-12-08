import webbrowser
from pathlib import Path

import pytest

# The variables that point git at a repository other than the one it is run in.
# Git sets several of them for the commands a rebase or a hook runs.
GIT_REPOSITORY_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CEILING_DIRECTORIES",
    "GIT_NAMESPACE",
)


@pytest.fixture(autouse=True)
def isolate_git_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a test's git commands in the repository the test made.

    Run from `git rebase -x` or from a hook, the suite inherits `GIT_DIR` and
    its kin. A test's `git init` and `git commit` in a temporary directory
    would then act on the developer's repository.
    """
    for name in GIT_REPOSITORY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def prevent_browser_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail tests that accidentally launch an external browser."""

    def fail_browser_open(url: str, *_args: object, **_kwargs: object) -> bool:
        pytest.fail(f"Test attempted to open a browser URL: {url}")

    monkeypatch.setattr(webbrowser, "open", fail_browser_open)


@pytest.fixture(autouse=True)
def skip_idle_garbage_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub out the TUI's idle-time GC; it acts on the whole pytest process."""
    monkeypatch.setattr("tau_coding.tui.app._collect_garbage_while_idle", lambda: None)


@pytest.fixture(autouse=True)
def no_served_window_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a provider's server from being asked for windows over the network.

    A test's provider may name a base URL that is real, such as the default
    OpenAI one. Tests of what is learnt patch these again.
    """

    async def no_window(*_args: object, **_kwargs: object) -> None:
        return None

    # A session asks a custom provider's server for its model's window, and
    # `/model-probe` may load the model on it.
    monkeypatch.setattr("tau_coding.session.served_context_window", no_window)
    monkeypatch.setattr("tau_coding.session.load_served_model", no_window)


def isolate_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point home-directory lookups at the pytest temp directory."""
    monkeypatch.delenv("TAU_HOME", raising=False)
    monkeypatch.delenv("TAU_PROJECT_DIRNAME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Path.home() resolves via USERPROFILE on Windows, so HOME alone does not
    # isolate tests from the developer's real ~/.tau settings.
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # The package extensions Fram ships (`ipython`) would appear in every
    # discovery, and in every session once switched on; a test that wants one
    # loads it itself.
    monkeypatch.setenv("TAU_DISABLE_PACKAGE_EXTENSIONS", "ipython")


@pytest.fixture(autouse=True)
def prevent_user_home_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test away from the developer's real home configuration."""
    isolate_home(monkeypatch, tmp_path)
