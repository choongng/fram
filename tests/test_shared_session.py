"""One session held by several frontends: queued calls and shared frontends."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tau_coding.extensions.runtime import ExtensionRuntime
from tau_coding.local_session_client import LocalSessionClient, local_session_client
from tau_coding.session_client import SessionClient, SessionEvent
from tau_coding.shared_session import QUEUED_CALLS, SharedSession
from test_session_client import _Collector, _RecordingFrontend, _Session


@dataclass
class _Slow(_Session):
    """A session whose resume takes a while and notes when it began and ended."""

    log: list[str] = field(default_factory=list)
    cancels: int = 0

    async def resume(self, session_id: str) -> str:
        self.log.append(f"begin {session_id}")
        await asyncio.sleep(0.01)
        self.log.append(f"end {session_id}")
        return f"Resumed {session_id}"

    def cancel(self) -> None:
        self.cancels += 1
        self.log.append("cancel")


def test_a_view_keeps_what_a_client_in_the_sessions_process_offers(tmp_path: Path) -> None:
    local = LocalSessionClient(_Session(tmp_path))
    view = SharedSession(local).view()

    assert local_session_client(view) is view
    assert view.open_state().model == "small"  # type: ignore[attr-defined]
    assert view.workspace is local.workspace


def test_every_queued_call_is_a_call_of_the_interface() -> None:
    assert {name for name in QUEUED_CALLS if not hasattr(SessionClient, name)} == set()


@pytest.mark.anyio
async def test_calls_that_change_the_session_run_one_at_a_time_across_views(
    tmp_path: Path,
) -> None:
    session = _Slow(tmp_path)
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()

    answers = await asyncio.gather(one.resume("a"), two.resume("b"), one.resume("c"))

    assert answers == ["Resumed a", "Resumed b", "Resumed c"]
    assert session.log == ["begin a", "end a", "begin b", "end b", "begin c", "end c"]


@pytest.mark.anyio
async def test_a_cancel_does_not_wait_its_turn(tmp_path: Path) -> None:
    session = _Slow(tmp_path)
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()

    resuming = asyncio.create_task(one.resume("a"))
    await asyncio.sleep(0)
    two.cancel()
    await resuming

    assert session.log == ["begin a", "cancel", "end a"]


@pytest.mark.anyio
async def test_closing_a_view_lets_go_of_its_own_and_leaves_the_session(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    local = LocalSessionClient(session)
    shared = SharedSession(local)
    one, two = shared.view(), shared.view()
    mine: _Collector[SessionEvent] = _Collector()
    theirs: _Collector[SessionEvent] = _Collector()
    await one.attach(mine)
    await two.attach(theirs)

    await one.aclose()

    assert mine.ended == [None]
    assert theirs.ended == []
    assert [each.sink for each in local._attached] == [theirs]
    await shared.aclose()
    assert theirs.ended == [None]


@pytest.mark.anyio
async def test_frontends_all_see_what_is_shown_and_the_last_is_asked(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()
    first, second = _RecordingFrontend(), _RecordingFrontend()
    assert runtime.ui.has_ui is False

    await one.attach_frontend(first)
    runtime.ui.set_status("lint", "3 problems")
    runtime.ui.set_status("gone", "soon")
    runtime.ui.set_status("gone", None)
    runtime.ui.set_widget("todo", ["one"], placement="below_prompt")
    runtime.ui.set_title("review")
    runtime.ui.notify("before")
    await two.attach_frontend(second)

    # The late one is given what is in force, and not what has passed.
    assert second.calls == [
        ("set_status", "lint", "3 problems"),
        ("set_widget", "todo", ["one"], "below_prompt"),
        ("set_title", "review"),
    ]
    runtime.ui.notify("after")
    assert first.calls[-1] == second.calls[-1] == ("notify", "after", "info")
    assert await runtime.ui.confirm("Sure?", "really") is True
    runtime.ui.set_editor_text("/commit ")
    assert [call[0] for call in second.calls[-2:]] == ["confirm", "set_editor_text"]
    assert "confirm" not in [call[0] for call in first.calls]

    # With the last one gone, the one before it is asked again.
    await two.aclose()
    assert await runtime.ui.input("Name", "hint") == "typed"
    assert first.calls[-1][0] == "input"
    assert runtime.ui.has_ui is True

    await one.attach_frontend(None)
    assert runtime.ui.has_ui is False
    assert await runtime.ui.confirm("Sure?", "really") is False


class _Asked(_RecordingFrontend):
    """A frontend that holds a confirmation until it is told what to answer."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = asyncio.Event()
        self.answer: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self.withdrawn = 0

    async def confirm(self, title: str, message: str, *, timeout: float | None = None) -> bool:
        self.calls.append(("confirm", title, message, timeout))
        self.asked.set()
        try:
            return await asyncio.shield(self.answer)
        except asyncio.CancelledError:
            self.withdrawn += 1
            self.asked = asyncio.Event()
            raise


@pytest.mark.anyio
async def test_a_question_not_yet_answered_follows_the_frontends(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    one, two, three = shared.view(), shared.view(), shared.view()
    first, second, third = _Asked(), _Asked(), _Asked()

    await one.attach_frontend(first)
    asking = asyncio.create_task(runtime.ui.confirm("Sure?", "really"))
    await asyncio.wait_for(first.asked.wait(), 5)

    # One that attaches is shown what the session waits for.
    await two.attach_frontend(second)
    await asyncio.wait_for(second.asked.wait(), 5)
    assert first.withdrawn == 1

    # When it leaves without answering, the question goes back.
    await two.aclose()
    await asyncio.wait_for(first.asked.wait(), 5)
    assert second.withdrawn == 1 and not asking.done()

    await three.attach_frontend(third)
    await asyncio.wait_for(third.asked.wait(), 5)
    third.answer.set_result(True)
    assert await asyncio.wait_for(asking, 5) is True
    assert [len([c for c in f.calls if c[0] == "confirm"]) for f in (first, second, third)] == [
        2,
        1,
        1,
    ]


@pytest.mark.anyio
async def test_a_question_goes_to_the_frontend_before_when_the_one_asked_fails(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()
    first, second = _Asked(), _Asked()
    await one.attach_frontend(first)
    await two.attach_frontend(second)

    asking = asyncio.create_task(runtime.ui.confirm("Sure?", "really"))
    await asyncio.wait_for(second.asked.wait(), 5)
    second.answer.set_exception(ConnectionError("cut off"))  # and it is still attached
    await asyncio.wait_for(first.asked.wait(), 5)
    first.answer.set_result(True)
    assert await asyncio.wait_for(asking, 5) is True

    # With nobody left who can answer, the failure is the answer.
    failing = _Asked()
    failing.answer.set_exception(ConnectionError("cut off"))
    await two.aclose()
    await one.attach_frontend(failing)
    with pytest.raises(ConnectionError):
        await runtime.ui.confirm("Sure?", "really")


class _CancelsItself(_RecordingFrontend):
    """A frontend whose dialog is cancelled from within, not withdrawn."""

    async def confirm(self, title: str, message: str, *, timeout: float | None = None) -> bool:
        self.calls.append(("confirm", title, message, timeout))
        raise asyncio.CancelledError


@pytest.mark.anyio
async def test_a_frontend_whose_dialog_cancels_itself_is_not_asked_again(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()
    first, second = _RecordingFrontend(), _CancelsItself()
    await one.attach_frontend(first)
    await two.attach_frontend(second)

    assert await asyncio.wait_for(runtime.ui.confirm("Sure?", "really"), 5) is True
    assert [call[0] for call in second.calls] == ["confirm"]
    assert [call[0] for call in first.calls] == ["confirm"]

    # With nobody else to ask, the question goes unanswered.
    await one.aclose()
    assert await asyncio.wait_for(runtime.ui.confirm("Sure?", "again"), 5) is False
    assert [call[0] for call in second.calls] == ["confirm", "confirm"]


class _Labelled(_RecordingFrontend):
    """A frontend that knows the confirm keywords."""

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        self.calls.append(("confirm", title, confirm_label, destructive))
        return True


@pytest.mark.anyio
async def test_a_confirms_label_and_destructive_reach_the_frontend_asked(
    tmp_path: Path,
) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    frontend = _Labelled()
    await shared.view().attach_frontend(frontend)

    assert await runtime.ui.confirm("Delete?", "", confirm_label="Delete", destructive=True)
    assert frontend.calls[-1] == ("confirm", "Delete?", "Delete", True)


@pytest.mark.anyio
async def test_a_question_keeps_its_time_limit_across_frontends(tmp_path: Path) -> None:
    session = _Session(tmp_path)
    runtime = ExtensionRuntime()
    session.extension_runtime = runtime  # type: ignore[attr-defined]
    shared = SharedSession(LocalSessionClient(session))
    one, two = shared.view(), shared.view()
    first, second = _Asked(), _Asked()
    await one.attach_frontend(first)

    asking = asyncio.create_task(runtime.ui.confirm("Sure?", "really", timeout=30))
    await asyncio.wait_for(first.asked.wait(), 5)
    await asyncio.sleep(0.05)
    await two.attach_frontend(second)
    await asyncio.wait_for(second.asked.wait(), 5)

    assert first.calls[-1][3] <= 30
    assert second.calls[-1][3] < first.calls[-1][3]
    second.answer.set_result(False)
    assert await asking is False
