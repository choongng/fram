"""The RPC extension UI bridge: dialogs as request and response records."""

import anyio
import pytest

from tau_coding.rpc_ui import RpcUiBridge, UiRecord


class _Client:
    """Collects what the bridge emits and answers the dialogs it is told to."""

    def __init__(self) -> None:
        self.records: list[UiRecord] = []
        self.arrived = anyio.Event()

    def emit(self, record: UiRecord) -> None:
        self.records.append(record)
        self.arrived.set()

    async def next_request(self) -> UiRecord:
        with anyio.fail_after(5):
            await self.arrived.wait()
        self.arrived = anyio.Event()
        return self.records[-1]


@pytest.mark.anyio
async def test_confirm_sends_its_label_and_destructive_only_when_set() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(
            lambda: bridge.confirm("Delete?", "", confirm_label="Delete", destructive=True)
        )
        request = await client.next_request()
        assert request["confirmLabel"] == "Delete"
        assert request["destructive"] is True
        bridge.resolve({"id": request["id"], "cancelled": True})

        tasks.start_soon(lambda: bridge.confirm("Sure?", ""))
        request = await client.next_request()
        assert "confirmLabel" not in request
        assert "destructive" not in request
        bridge.resolve({"id": request["id"], "cancelled": True})


@pytest.mark.anyio
async def test_confirm_is_a_request_answered_by_a_response_with_the_same_id() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)
    answers: list[bool] = []

    async def ask() -> None:
        answers.append(await bridge.confirm("Clear session?", "All messages will be lost."))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(ask)
        request = await client.next_request()
        assert request == {
            "type": "extension_ui_request",
            "id": request["id"],
            "method": "confirm",
            "title": "Clear session?",
            "message": "All messages will be lost.",
        }
        assert bridge.pending_requests() == [request]
        assert bridge.resolve({"id": request["id"], "confirmed": True}) is True

    assert answers == [True]
    assert bridge.pending_requests() == []


@pytest.mark.anyio
async def test_select_and_input_return_the_value_and_none_when_cancelled() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)
    answers: list[str | None] = []

    async def ask() -> None:
        answers.append(await bridge.select("Allow?", ["Allow", "Block"], timeout=10))
        answers.append(await bridge.input("Name", "type something"))
        answers.append(await bridge.select("Again?", ["Yes", "No"]))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(ask)
        select = await client.next_request()
        assert select["method"] == "select"
        assert select["options"] == ["Allow", "Block"]
        assert select["timeout"] == 10_000
        bridge.resolve({"id": select["id"], "value": "Allow"})
        text = await client.next_request()
        assert text["method"] == "input"
        assert text["placeholder"] == "type something"
        assert "timeout" not in text
        bridge.resolve({"id": text["id"], "value": "Ada"})
        again = await client.next_request()
        bridge.resolve({"id": again["id"], "cancelled": True})

    assert answers == ["Allow", "Ada", None]


@pytest.mark.anyio
async def test_a_dialog_times_out_to_the_headless_answer_and_a_late_answer_is_dropped() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)

    assert await bridge.confirm("Sure?", "", timeout=0.01) is False

    assert bridge.pending_requests() == []
    assert bridge.resolve({"id": client.records[0]["id"], "confirmed": True}) is False
    assert bridge.resolve({"id": 7}) is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "malformed", "proper", "answer"),
    [
        ("confirm", {}, {"confirmed": True}, True),
        ("confirm", {"confirmed": "yes"}, {"confirmed": False}, False),
        ("select", {"value": "purple"}, {"value": "red"}, "red"),
        ("select", {"value": 1}, {"cancelled": True}, None),
        ("input", {"value": None}, {"value": "typed"}, "typed"),
    ],
)
async def test_a_malformed_answer_is_refused_and_the_dialog_goes_on_waiting(
    method: str, malformed: dict[str, object], proper: dict[str, object], answer: object
) -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)
    answers: list[object] = []

    async def ask() -> None:
        if method == "confirm":
            answers.append(await bridge.confirm("Sure?", ""))
        elif method == "select":
            answers.append(await bridge.select("Colour", ["red", "green"]))
        else:
            answers.append(await bridge.input("Name"))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(ask)
        request = await client.next_request()

        assert bridge.problem_with({"id": request["id"], **malformed}) is not None
        assert bridge.resolve({"id": request["id"], **malformed}) is False
        assert [pending["id"] for pending in bridge.pending_requests()] == [request["id"]]
        assert answers == []

        assert bridge.problem_with({"id": request["id"], **proper}) is None
        assert bridge.resolve({"id": request["id"], **proper}) is True

    assert answers == [answer]
    assert bridge.problem_with({"id": request["id"], **malformed}) is None


@pytest.mark.anyio
async def test_cancel_pending_resolves_waiting_dialogs() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)
    answers: list[object] = []

    async def ask() -> None:
        answers.append(await bridge.input("Name"))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(ask)
        await client.next_request()
        bridge.cancel_pending()

    assert answers == [None]


@pytest.mark.anyio
async def test_a_dialog_nobody_could_answer_is_not_sent() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit, can_ask=lambda: False)

    assert await bridge.select("Pick", ["a"]) is None
    assert await bridge.confirm("Sure?", "") is False
    assert client.records == []


def test_notify_is_a_request_without_an_answer() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)

    bridge.notify("Command blocked", "warning")

    assert bridge.has_ui is True
    assert client.records == [
        {
            "type": "extension_ui_request",
            "id": client.records[0]["id"],
            "method": "notify",
            "message": "Command blocked",
            "notifyType": "warning",
        }
    ]
    assert bridge.pending_requests() == []


@pytest.mark.anyio
async def test_editor_is_a_dialog_that_carries_its_prefill() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)
    answers: list[str | None] = []

    async def ask() -> None:
        answers.append(await bridge.editor("Commit message", "fix: ", timeout=2))
        answers.append(await bridge.editor("Notes"))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(ask)
        first = await client.next_request()
        assert first == {
            "type": "extension_ui_request",
            "id": first["id"],
            "method": "editor",
            "title": "Commit message",
            "prefill": "fix: ",
            "timeout": 2000,
        }
        assert bridge.resolve({"id": first["id"], "value": 3}) is False
        assert bridge.resolve({"id": first["id"], "value": "fix: a\nb"}) is True
        second = await client.next_request()
        assert second == {
            "type": "extension_ui_request",
            "id": second["id"],
            "method": "editor",
            "title": "Notes",
        }
        assert bridge.resolve({"id": second["id"], "cancelled": True}) is True

    assert answers == ["fix: a\nb", None]


def test_what_the_frontend_should_show_is_sent_in_pi_s_records() -> None:
    client = _Client()
    bridge = RpcUiBridge(client.emit)

    bridge.set_status("lint", "3 problems")
    bridge.set_status("lint", None)
    bridge.set_widget("todo", ["one", "two"])
    bridge.set_widget("todo", None, placement="below_prompt")
    bridge.set_title("review")
    bridge.set_editor_text("/commit ")

    assert [
        {key: value for key, value in record.items() if key != "id"} for record in client.records
    ] == [
        {
            "type": "extension_ui_request",
            "method": "setStatus",
            "statusKey": "lint",
            "statusText": "3 problems",
        },
        {"type": "extension_ui_request", "method": "setStatus", "statusKey": "lint"},
        {
            "type": "extension_ui_request",
            "method": "setWidget",
            "widgetKey": "todo",
            "widgetLines": ["one", "two"],
            "widgetPlacement": "aboveEditor",
        },
        {
            "type": "extension_ui_request",
            "method": "setWidget",
            "widgetKey": "todo",
            "widgetPlacement": "belowEditor",
        },
        {"type": "extension_ui_request", "method": "setTitle", "title": "review"},
        {"type": "extension_ui_request", "method": "set_editor_text", "text": "/commit "},
    ]
    assert len({record["id"] for record in client.records}) == 6
    assert bridge.pending_requests() == []
