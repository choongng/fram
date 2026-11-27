"""Behavioral tests for the shipped example extensions.

Mirrors Pi's practice of testing example extensions from the main suite
(plan-mode-extension.test.ts and friends), with one difference: instead of
mocking the extension API, these load the real files through the real
`ExtensionRuntime` and drive the composed tools — which doubles as a template
for how extension authors can test their own extensions.
"""

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import pytest

from tau_agent.events import AgentEvent, TurnEndEvent
from tau_agent.messages import AssistantMessage, TextContent
from tau_agent.tools import AgentTool, AgentToolResult
from tau_coding import TauResourcePaths
from tau_coding.extensions import ExtensionRuntime, NullUiBridge

pytestmark = pytest.mark.anyio

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "extensions"
PACKAGED_EXAMPLES_DIR = (
    Path(__file__).resolve().parent.parent / "src/tau_coding/data/examples/extensions"
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _runtime_with_examples(tmp_path: Path, *names: str) -> ExtensionRuntime:
    runtime = ExtensionRuntime()
    runtime.load(
        TauResourcePaths(
            root=tmp_path / "home-tau",
            cwd=tmp_path / "project",
            agents_root=tmp_path / "home-agents",
        ),
        extra_paths=tuple(EXAMPLES_DIR / name for name in names),
        include_resource_dirs=False,
    )
    assert not [diag for diag in runtime.diagnostics if diag.severity == "error"]
    return runtime


@pytest.mark.parametrize(
    "name", sorted(path.name for path in PACKAGED_EXAMPLES_DIR.glob("*.py")) or ["none found"]
)
def test_a_packaged_example_is_a_copy_of_its_source(name: str) -> None:
    # The wheel ships copies of some examples, and a copy must not drift.
    assert (PACKAGED_EXAMPLES_DIR / name).read_text(encoding="utf-8") == (
        EXAMPLES_DIR / name
    ).read_text(encoding="utf-8")


def _fake_tool(name: str) -> tuple[AgentTool, list[dict[str, object]]]:
    executed: list[dict[str, object]] = []

    async def executor(tool_call_id, arguments, signal=None, on_update=None):  # noqa: ANN001, ANN202
        del tool_call_id, signal, on_update
        executed.append(dict(arguments))
        return AgentToolResult(content=[TextContent(text="ran")])

    tool = AgentTool(
        name=name,
        label=name,
        description="fake",
        parameters={},
        execute_fn=executor,
    )
    return tool, executed


class SelectingUiBridge(NullUiBridge):
    def __init__(self, selected: str | None) -> None:
        self.selected = selected
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    @property
    def has_ui(self) -> bool:
        return True

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        del timeout
        choices = tuple(options)
        self.calls.append((title, choices))
        return self.selected


# -- shipped examples ----------------------------------------------------------


def test_shipped_examples_load(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(
        tmp_path,
        "ask_user_question.py",
        "hello_tool.py",
        "permission_gate.py",
        "prompt_section.py",
        "sidebar_status.py",
    )

    assert runtime.extension_names == (
        "ask_user_question",
        "hello_tool",
        "permission_gate",
        "prompt_section",
        "sidebar_status",
    )
    assert [tool.name for tool in runtime.extension_tools] == [
        "ask_user_question",
        "hello",
    ]
    assert runtime.prompt_sections[0].title == "Review procedure"
    assert "```bash" in runtime.prompt_sections[0].body


async def test_ask_user_question_returns_selected_option(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "ask_user_question.py")
    ui = SelectingUiBridge("Run focused tests")
    runtime.set_ui_bridge(ui)
    tool = runtime.compose_tools([])[0]

    result = await tool.execute(
        "test-call",
        {
            "question": "Which checks should I run?",
            "options": ["Run focused tests", "Run all tests"],
        },
    )

    assert result.text == "The user selected: Run focused tests"
    assert result.details == {"selected": "Run focused tests"}
    assert ui.calls == [
        (
            "Which checks should I run?",
            ("Run focused tests", "Run all tests"),
        )
    ]


async def test_ask_user_question_handles_cancel(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "ask_user_question.py")
    runtime.set_ui_bridge(SelectingUiBridge(None))
    tool = runtime.compose_tools([])[0]

    result = await tool.execute(
        "test-call",
        {"question": "Continue?", "options": ["Yes", "No"]},
    )

    assert result.text == "The user did not select an option."
    assert result.details == {"selected": None}


# -- hello_tool.py -------------------------------------------------------------


async def test_hello_tool_greets(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "hello_tool.py")
    hello = runtime.compose_tools([])[0]

    result = await hello.execute("test-call", {"who": "Tau"})

    assert result.text == "Hello, Tau!"


async def test_hello_tool_defaults_to_world(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "hello_tool.py")
    hello = runtime.compose_tools([])[0]

    result = await hello.execute("test-call", {})

    assert result.text == "Hello, world!"


# -- permission_gate.py ---------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build/",
        "rm -fr /tmp/x",
        "git push --force origin main",
        "git reset --hard HEAD~3",
        "chmod -R 777 .",
        "dd if=/dev/zero of=/dev/sda",
    ],
)
async def test_permission_gate_blocks_dangerous_bash(tmp_path: Path, command: str) -> None:
    runtime = _runtime_with_examples(tmp_path, "permission_gate.py")
    bash, executed = _fake_tool("bash")
    wrapped = runtime.compose_tools([bash])[0]

    result = await wrapped.execute("test-call", {"command": command})

    assert "blocked" in result.text.lower()
    assert "guarded pattern" in result.text
    assert executed == []


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "rm build/output.txt",
        "git push origin feature-branch",
        "git log --oneline",
    ],
)
async def test_permission_gate_allows_safe_bash(tmp_path: Path, command: str) -> None:
    runtime = _runtime_with_examples(tmp_path, "permission_gate.py")
    bash, executed = _fake_tool("bash")
    wrapped = runtime.compose_tools([bash])[0]

    result = await wrapped.execute("test-call", {"command": command})

    assert result.text == "ran"
    assert executed == [{"command": command}]


async def test_permission_gate_ignores_other_tools(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "permission_gate.py")
    write, executed = _fake_tool("write")
    wrapped = runtime.compose_tools([write])[0]

    result = await wrapped.execute("test-call", {"content": "rm -rf / would be bad"})

    assert result.text == "ran"
    assert len(executed) == 1


# -- sidebar_status.py ---------------------------------------------------------


class SidebarUiBridge(NullUiBridge):
    def __init__(self) -> None:
        self.sections: dict[str, list[str]] = {}

    @property
    def supports_sidebar(self) -> bool:
        return True

    def set_sidebar_section(self, extension_name, key, *, title, content, **options):  # noqa: ANN001, ANN003, ANN201
        del extension_name, title, options
        self.sections[key] = list(content)

    def remove_sidebar_section(self, extension_name, key):  # noqa: ANN001, ANN201
        del extension_name
        self.sections.pop(key, None)


async def test_sidebar_status_draws_the_count_the_loop_half_publishes(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "sidebar_status.py")
    bridge = SidebarUiBridge()
    runtime.set_ui_bridge(bridge)

    await runtime.emit_session_start("startup")
    assert bridge.sections == {"turns": ["[green]0[/green] completed turns"]}

    # A turn ends in the harness; the loop half counts it and the frontend
    # half redraws from what the loop half published.
    listeners: list[Callable[[AgentEvent], Awaitable[None]]] = []
    runtime.attach_harness_listener(lambda listener: (listeners.append(listener), lambda: None)[1])
    [turn_ended] = listeners
    for _ in range(2):
        await turn_ended(TurnEndEvent(message=AssistantMessage(content="done", model="fake")))
    assert bridge.sections == {"turns": ["[green]2[/green] completed turns"]}

    await runtime.emit_session_shutdown("quit")
    assert bridge.sections == {}
    assert runtime.diagnostics == ()


# -- check_flips.py -------------------------------------------------------------


def _scripted_bash(codes: list[int]) -> AgentTool:
    """A bash stand-in that exits with each of `codes` in turn."""
    remaining = list(codes)

    async def executor(tool_call_id, arguments, signal=None, on_update=None):  # noqa: ANN001, ANN202
        del tool_call_id, signal, on_update
        code = remaining.pop(0)
        return AgentToolResult(
            content=[TextContent(text=f"exit {code}")],
            details={"command": arguments["command"], "exit_code": code, "timed_out": False},
        )

    return AgentTool(
        name="bash", label="bash", description="fake", parameters={}, execute_fn=executor
    )


async def test_check_flips_notes_a_command_that_passed_and_now_fails(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "check_flips.py")
    bash = runtime.compose_tools([_scripted_bash([1, 0, 0, 2, 2])])[0]
    texts = [(await bash.execute(f"call-{n}", {"command": "cargo test"})).text for n in range(5)]

    # A first failure is not a flip; a pass then a failure is, once.
    assert ["check_flips" in text for text in texts] == [False, False, False, True, False]
    assert "now exits 2" in texts[3]
    assert texts[3].startswith("exit 2")


async def test_check_flips_keeps_each_command_apart(tmp_path: Path) -> None:
    runtime = _runtime_with_examples(tmp_path, "check_flips.py")
    bash = runtime.compose_tools([_scripted_bash([0, 1])])[0]

    await bash.execute("call-1", {"command": "make check"})
    other = await bash.execute("call-2", {"command": "make lint"})

    assert "check_flips" not in other.text
