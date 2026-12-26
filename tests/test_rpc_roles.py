"""Several clients on one session: who drives, and who watches."""

from pathlib import Path

import anyio
import pytest

from rpc_helpers import GatedProvider, WireClient
from tau_agent import AgentStartEvent
from tau_coding import CodingSession
from tau_coding.extensions import LoopAPI
from tau_coding.extensions.loader import LoadedExtension
from tau_coding.rpc import OBSERVER_COMMANDS, RpcConnection, RpcCore
from test_rpc_attach import load_session, tool_turn_streams


async def settle() -> None:
    """Let the tasks that are ready run until they wait for something.

    Nothing here waits on a clock or a thread, so a few turns of the loop are
    enough, and the count is far above what a connection needs.
    """
    for _ in range(20):
        await anyio.lowlevel.checkpoint()


async def join(core: RpcCore, tasks: anyio.abc.TaskGroup) -> WireClient:
    """Connect a client, and return once the core has it."""
    client = WireClient()
    connection = RpcConnection(core, client.read_line, client.write_line, numbered=True)
    tasks.start_soon(connection.run)
    await settle()
    return client


async def leave(client: WireClient) -> None:
    """Disconnect a client, and return once the core has let it go."""
    client.close()
    await settle()


async def roles(client: WireClient) -> dict[str, object]:
    data = (await client.request({"type": "attach"}))["data"]
    assert isinstance(data, dict)
    return {key: data[key] for key in ("clientId", "role", "controller")}


@pytest.mark.anyio
async def test_the_first_client_drives_and_the_second_watches(tmp_path: Path) -> None:
    provider = GatedProvider(tool_turn_streams())
    session = await load_session(tmp_path, provider)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        assert await roles(driver) == {"clientId": "c1", "role": "controller", "controller": "c1"}
        assert await roles(watcher) == {"clientId": "c2", "role": "observer", "controller": "c1"}

        refused = await watcher.request({"type": "prompt", "message": "mine"})
        assert len(session.messages) == 0
        accepted = await driver.request({"type": "prompt", "message": "hi"})
        await driver.wait_for(lambda record: record["type"] == "agent_settled")
        await watcher.wait_for(lambda record: record["type"] == "agent_settled")
        state = await watcher.request({"type": "get_state"})
        messages = await watcher.request({"type": "get_messages"})
        seen = (list(driver.events), list(watcher.events))
        await leave(driver)
        await leave(watcher)

    assert refused["success"] is False
    assert refused["error"] == "Only the controller may send prompt; this client is an observer"
    assert accepted["success"] is True
    # An observer is sent every event, and may read.
    assert seen[1] == seen[0]
    assert len(seen[0]) > 10
    assert state["success"] is True
    assert len(messages["data"]["messages"]) == 4  # type: ignore[index]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "command",
    [
        {"type": "prompt", "message": "x"},
        {"type": "steer", "message": "x"},
        {"type": "follow_up", "message": "x"},
        {"type": "abort"},
        {"type": "set_model", "provider": "p", "modelId": "m"},
        {"type": "cycle_model"},
        {"type": "set_thinking_level", "level": "high"},
        {"type": "cycle_thinking_level"},
        {"type": "compact"},
        {"type": "set_auto_compaction", "enabled": False},
        {"type": "set_auto_compaction_threshold", "threshold": "off"},
        {"type": "set_reasoning_guard", "value": "off"},
        {"type": "set_cache_keepalive", "enabled": True},
        {"type": "set_timed_compaction", "enabled": True},
        {"type": "bash", "command": "true"},
        {"type": "new_session"},
        {"type": "switch_session", "sessionPath": "x"},
        {"type": "fork", "entryId": "x"},
        {"type": "set_session_name", "name": "x"},
        {"type": "export_html"},
        {"type": "no_such_command"},
    ],
    ids=lambda command: command["type"],
)
async def test_an_observer_may_not_send_a_command_that_changes_anything(
    tmp_path: Path, command: dict[str, object]
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        before = await driver.request({"type": "get_state"})
        refused = await watcher.request(dict(command))
        after = await driver.request({"type": "get_state"})
        await leave(driver)
        await leave(watcher)

    assert refused["success"] is False
    assert str(refused["error"]).startswith("Only the controller may send ")
    assert after["data"] == before["data"]
    # All the driver was sent is that, on leaving, it gave up the role.
    assert [event["reason"] for event in driver.events] == ["input_ended"]
    assert list(tmp_path.glob("*.html")) == []


@pytest.mark.anyio
async def test_a_client_that_cannot_be_written_to_is_dropped_and_the_rest_are_sent_the_event(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)
    attempts = 0

    def broken(line: str) -> None:
        nonlocal attempts
        attempts += 1
        raise BrokenPipeError("gone")

    def marks(client: WireClient) -> list[object]:
        return [record["n"] for record in client.events if record["type"] == "mark"]

    async with core.running(), anyio.create_task_group() as tasks:
        before = await join(core, tasks)
        gone = core.connect(broken)
        after = await join(core, tasks)

        core.publish({"type": "mark", "n": 1})
        assert (marks(before), marks(after)) == ([1], [1])
        assert attempts == 1
        core.publish({"type": "mark", "n": 2})
        assert (marks(before), marks(after)) == ([1, 2], [1, 2])
        # It was let go at the first failure, and is not written to again.
        assert attempts == 1
        core.disconnect(gone)
        await leave(before)
        await leave(after)


@pytest.mark.anyio
async def test_the_role_of_a_client_that_cannot_be_written_to_is_free(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    def broken(line: str) -> None:
        raise BrokenPipeError("gone")

    async with core.running(), anyio.create_task_group() as tasks:
        core.connect(broken)
        core.publish({"type": "mark"})
        late = await join(core, tasks)
        assert (await roles(late))["role"] == "controller"
        await leave(late)


@pytest.mark.anyio
@pytest.mark.parametrize("command", sorted(OBSERVER_COMMANDS))
async def test_an_observer_may_send_a_command_that_reads(tmp_path: Path, command: str) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        response = await watcher.request({"type": command})
        await leave(driver)
        await leave(watcher)

    assert "Only the controller" not in str(response.get("error"))


@pytest.mark.anyio
async def test_a_client_that_connects_when_nobody_drives_becomes_the_controller(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        await leave(driver)
        # The one that stayed is not promoted behind its back.
        assert await roles(watcher) == {"clientId": "c2", "role": "observer", "controller": None}
        returned = await join(core, tasks)
        assert await roles(returned) == {"clientId": "c3", "role": "controller", "controller": "c3"}
        assert (await returned.request({"type": "prompt", "message": "hi"}))["success"] is True
        await returned.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(watcher)
        await leave(returned)

    assert len(session.messages) == 4


@pytest.mark.anyio
async def test_control_is_taken_only_by_force_from_a_client_that_is_there(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)

        polite = await watcher.request({"type": "control", "action": "take"})
        assert polite["success"] is False
        assert polite["error"] == "Client c1 is the controller; send force to take over from it"
        assert await roles(driver) == {"clientId": "c1", "role": "controller", "controller": "c1"}

        forced = await watcher.request({"type": "control", "action": "take", "force": True})
        assert forced["data"] == {"clientId": "c2", "role": "controller", "controller": "c2"}
        changed = {
            "type": "control_changed",
            "controller": "c2",
            "previous": "c1",
            "reason": "take",
            "forced": True,
        }
        # The one that lost the role is told.
        assert driver.events[-1] == {**changed, "seq": forced["seq"]}
        assert watcher.events[-1] == driver.events[-1]
        refused = await driver.request({"type": "prompt", "message": "still mine?"})
        assert refused["success"] is False
        again = await watcher.request({"type": "control", "action": "take"})
        assert again["success"] is True
        assert again["seq"] == forced["seq"]  # nothing changed, nothing was announced

        not_yours = await driver.request({"type": "control", "action": "release"})
        assert not_yours == {
            "type": "response",
            "command": "control",
            "success": False,
            "error": "This client is not the controller",
            "id": not_yours["id"],
            "seq": forced["seq"],
        }
        released = await watcher.request({"type": "control", "action": "release"})
        assert released["data"] == {"clientId": "c2", "role": "observer", "controller": None}
        assert driver.events[-1]["reason"] == "release"
        assert (await watcher.request({"type": "prompt", "message": "x"}))["success"] is False

        # With nobody driving, asking is enough.
        back = await driver.request({"type": "control", "action": "take"})
        assert back["data"] == {"clientId": "c1", "role": "controller", "controller": "c1"}
        assert (await driver.request({"type": "prompt", "message": "hi"}))["success"] is True
        await driver.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(driver)
        await leave(watcher)

    assert len(session.messages) == 4


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("command", "error"),
    [
        ({"type": "control"}, "control requires an action of 'take' or 'release'"),
        (
            {"type": "control", "action": "seize"},
            "control requires an action of 'take' or 'release'",
        ),
        (
            {"type": "control", "action": "take", "force": "yes"},
            "control requires a boolean 'force'",
        ),
    ],
)
async def test_control_refuses_what_it_does_not_understand(
    tmp_path: Path, command: dict[str, object], error: str
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        response = await watcher.request(dict(command))
        assert await roles(watcher) == {"clientId": "c2", "role": "observer", "controller": "c1"}
        await leave(driver)
        await leave(watcher)

    assert response["success"] is False
    assert response["error"] == error


@pytest.mark.anyio
async def test_control_passes_without_force_once_the_controller_has_left(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        await leave(driver)
        assert watcher.events[-1] == {
            "type": "control_changed",
            "controller": None,
            "previous": "c1",
            "reason": "input_ended",
            "seq": core.seq,
        }
        taken = await watcher.request({"type": "control", "action": "take"})
        late = await join(core, tasks)
        assert await roles(late) == {"clientId": "c3", "role": "observer", "controller": "c2"}
        await leave(watcher)
        await leave(late)

    assert taken["data"] == {"clientId": "c2", "role": "controller", "controller": "c2"}


def ask_before_each_turn(session: CodingSession, *, timeout: float | None = None) -> list[object]:
    """Load an extension that asks `confirm` from its input hook; return its answers."""
    answers: list[object] = []
    apis: list[LoopAPI] = []
    session.extension_runtime._setup_extension(  # noqa: SLF001 - test seam
        LoadedExtension(
            name="probe",
            path=Path("/virtual/probe.py"),
            source_id="extension:test:probe",
            setup_loop=apis.append,
        )
    )

    async def ask(event: object, context: object) -> None:
        del event
        answers.append(await context.ui.confirm("Run it?", "Starts a turn.", timeout=timeout))  # type: ignore[attr-defined]

    apis[0].on("input", ask)
    return answers


def is_dialog(record: dict[str, object]) -> bool:
    return record["type"] == "extension_ui_request" and record.get("method") == "confirm"


@pytest.mark.anyio
async def test_only_the_controller_answers_a_dialog_and_everyone_sees_it_resolve(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi", "id": "p"})
        request = await watcher.wait_for(is_dialog)
        assert (await watcher.request({"type": "attach"}))["data"]["pendingDialogs"] == [  # type: ignore[index]
            {key: value for key, value in request.items() if key != "seq"}
        ]

        watcher.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        refused = await watcher.wait_for(
            lambda record: record.get("command") == "extension_ui_response"
        )
        assert refused["success"] is False
        assert refused["error"] == "Only the controller may answer a dialog"
        assert refused["id"] == request["id"]
        assert answers == []

        driver.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        resolved = await watcher.wait_for(lambda record: record["type"] == "extension_ui_resolved")
        assert resolved["id"] == request["id"]
        await driver.wait_for(lambda record: record["type"] == "agent_settled")
        assert (await watcher.request({"type": "attach"}))["data"]["pendingDialogs"] == []  # type: ignore[index]
        await leave(driver)
        await leave(watcher)

    assert answers == [True]


@pytest.mark.anyio
async def test_a_dialog_waits_for_a_controller_when_told_to(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session, detached_dialogs="wait")

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi"})
        await driver.wait_for(is_dialog)
        # The client that asked for the turn goes away with the question open.
        # Its command is still being carried out, so it is still connected.
        watcher = await join(core, tasks)
        await leave(driver)
        assert answers == []
        assert watcher.events[-1] == {
            "type": "control_changed",
            "controller": None,
            "previous": "c1",
            "reason": "input_ended",
            "seq": core.seq,
        }
        assert (await roles(watcher))["controller"] is None
        await leave(watcher)

        returned = await join(core, tasks)
        snapshot = (await returned.request({"type": "attach"}))["data"]
        assert isinstance(snapshot, dict)
        (request,) = snapshot["pendingDialogs"]
        assert request["method"] == "confirm"
        # The one that left can say no more: the role was free, and the client
        # that came was given it.
        assert snapshot["role"] == "controller"
        returned.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        await returned.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(returned)

    assert answers == [True]
    assert len(session.messages) == 4


@pytest.mark.anyio
async def test_what_a_controller_sent_before_its_input_ended_is_still_carried_out(
    tmp_path: Path,
) -> None:
    provider = GatedProvider(tool_turn_streams())
    provider.hold_before(1)
    session = await load_session(tmp_path, provider)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi", "id": "p"})
        driver.send({"type": "set_auto_compaction", "enabled": False, "id": "n"})
        driver.send({"type": "get_state", "id": "s"})
        # Its input ends with those still waiting their turn.
        driver.close()
        state = await driver.response("s")
        assert (await driver.response("n"))["success"] is True
        assert state["data"]["autoCompactionEnabled"] is False  # type: ignore[index]
        # The role is free all the same, and an observer is still one.
        assert (await roles(watcher))["controller"] is None
        refused = await watcher.request({"type": "abort"})
        assert refused["success"] is False
        taken = await watcher.request({"type": "control", "action": "take"})
        assert taken["success"] is True
        assert "forced" not in watcher.events[-1]
        provider.release()
        await watcher.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(watcher)

    assert len(session.messages) == 4


@pytest.mark.anyio
async def test_a_dialog_is_cancelled_with_no_controller_unless_told_to_wait(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi"})
        request = await watcher.wait_for(is_dialog)
        await leave(driver)
        resolved = await watcher.wait_for(lambda record: record["type"] == "extension_ui_resolved")
        await watcher.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(watcher)

    assert resolved["id"] == request["id"]
    # As a headless run answers it. An observer being there changes nothing.
    assert answers == [False]


@pytest.mark.anyio
async def test_a_waiting_dialog_still_ends_at_its_own_timeout(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session, timeout=0.05)
    core = RpcCore(session, detached_dialogs="wait")

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi"})
        request = await watcher.wait_for(is_dialog)
        assert request["timeout"] == 50
        await leave(driver)
        await watcher.wait_for(lambda record: record["type"] == "extension_ui_resolved")
        await leave(watcher)

    assert answers == [False]


@pytest.mark.anyio
async def test_a_forced_take_over_leaves_the_dialog_for_the_new_controller(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi"})
        request = await watcher.wait_for(is_dialog)
        await watcher.request({"type": "control", "action": "take", "force": True})
        driver.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        await driver.wait_for(lambda record: record.get("command") == "extension_ui_response")
        assert answers == []
        watcher.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        await watcher.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(driver)
        await leave(watcher)

    assert answers == [True]


@pytest.mark.anyio
async def test_dialog_events_and_an_error_event_are_numbered_like_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    ask_before_each_turn(session)
    prompt = session.prompt

    def failing(*args: object, **kwargs: object) -> object:
        async def events() -> object:
            async for event in prompt(*args, **kwargs):  # type: ignore[arg-type]
                yield event
            raise RuntimeError("the run broke")

        return events()

    monkeypatch.setattr(session, "prompt", failing)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        client = await join(core, tasks)
        client.send({"type": "prompt", "message": "hi", "id": "p"})
        request = await client.wait_for(is_dialog)
        client.send({"type": "extension_ui_response", "id": request["id"], "confirmed": "yes"})
        refused = await client.wait_for(
            lambda record: record.get("command") == "extension_ui_response"
        )
        client.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        failed = await client.wait_for(lambda record: record["type"] == "rpc_error")
        last = await client.request({"type": "get_state"})
        records = list(client.records)
        await leave(client)

    events = [record for record in records if record["type"] != "response"]
    kinds = [event["type"] for event in events]
    assert kinds[:2] == ["extension_ui_request", "extension_ui_resolved"]
    assert kinds[-1] == "rpc_error"
    assert failed == {"type": "rpc_error", "error": "the run broke", "seq": core.seq - 1}
    # One numbering, without gaps, whatever the event is about. The first
    # number went to the event that made this client the controller.
    assert [event["seq"] for event in events] == list(range(2, len(events) + 2))
    # A response carries the number of the last event before it.
    assert (refused["success"], refused["seq"]) == (False, request["seq"])
    assert last["seq"] == failed["seq"]
    assert [record["seq"] for record in records] == sorted(record["seq"] for record in records)  # type: ignore[type-var]


@pytest.mark.anyio
async def test_a_prompt_that_raises_what_nobody_planned_for_ends_no_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))

    async def broken(*_args: object, **_kwargs: object):  # type: ignore[no-untyped-def]
        yield AgentStartEvent()
        raise KeyError("no such thing")

    monkeypatch.setattr(session._harness, "prompt_message", broken)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        assert (await driver.request({"type": "prompt", "message": "hi"}))["success"] is True
        for client in (driver, watcher):
            error = await client.wait_for(lambda record: record["type"] == "rpc_error")
            assert error["error"] == "KeyError: 'no such thing'"
        # Both are still served, and the run is over.
        assert (await watcher.request({"type": "get_state"}))["data"]["isStreaming"] is False  # type: ignore[index]
        assert (await driver.request({"type": "get_state"}))["success"] is True
        await leave(driver)
        await leave(watcher)


@pytest.mark.anyio
async def test_a_client_whose_prompt_waits_for_a_dialog_can_take_control_back_and_answer(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session, detached_dialogs="wait")

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        other = await join(core, tasks)
        # The driver's prompt is being carried out, and waits for the answer.
        driver.send({"type": "prompt", "message": "hi", "id": "p"})
        request = await driver.wait_for(is_dialog)
        assert (await other.request({"type": "control", "action": "take", "force": True}))[
            "success"
        ]
        await leave(other)
        assert answers == []

        # Its `control` is not queued behind that prompt.
        taken = await driver.request({"type": "control", "action": "take"})
        assert taken["data"] == {"clientId": "c1", "role": "controller", "controller": "c1"}
        driver.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        await driver.wait_for(lambda record: record["type"] == "agent_settled")
        assert (await driver.response("p"))["success"] is True
        await leave(driver)

    assert answers == [True]
    assert len(session.messages) == 4


@pytest.mark.anyio
async def test_an_abort_carried_out_with_nothing_read_ahead_of_it_ends_a_dialog(
    tmp_path: Path,
) -> None:
    # Whoever calls `handle` themselves has no reader to tell the core of an
    # abort before its turn.
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session)
    wire = WireClient()

    async with core.running(), anyio.create_task_group() as tasks:
        client = core.connect(wire.write_line, numbered=True)
        tasks.start_soon(core.handle, client, {"type": "prompt", "message": "hi", "id": "p"})
        await wire.wait_for(is_dialog)
        await core.handle(client, {"type": "abort", "id": "a"})
        assert (await wire.response("a"))["success"] is True
        await wire.wait_for(lambda record: record["type"] == "extension_ui_resolved")
        await wire.response("p")
        core.disconnect(client)

    assert answers == [False]


@pytest.mark.anyio
async def test_an_observer_that_sends_abort_ends_no_dialog(tmp_path: Path) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    answers = ask_before_each_turn(session)
    core = RpcCore(session)

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi"})
        request = await watcher.wait_for(is_dialog)
        assert (await watcher.request({"type": "abort"}))["success"] is False
        await settle()
        assert answers == []
        assert not [r for r in watcher.records if r["type"] == "extension_ui_resolved"]

        driver.send({"type": "extension_ui_response", "id": request["id"], "confirmed": True})
        await driver.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(driver)
        await leave(watcher)

    assert answers == [True]


@pytest.mark.anyio
async def test_commands_read_before_a_controllers_input_ended_are_a_controllers_still(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, GatedProvider(tool_turn_streams()))
    # The dialog holds the prompt up until the commands behind it, and the end
    # of the input, have all been read. Nobody answers it: it times out.
    answers = ask_before_each_turn(session, timeout=0.2)
    core = RpcCore(session, detached_dialogs="wait")

    async with core.running(), anyio.create_task_group() as tasks:
        driver = await join(core, tasks)
        watcher = await join(core, tasks)
        driver.send({"type": "prompt", "message": "hi", "id": "p"})
        await watcher.wait_for(is_dialog)
        driver.send({"type": "set_auto_compaction", "enabled": False, "id": "n"})
        driver.close()
        await watcher.wait_for(
            lambda record: record["type"] == "control_changed" and record["controller"] is None
        )
        assert answers == []
        assert (await driver.response("n"))["success"] is True
        assert session.auto_compaction_enabled is False
        await watcher.wait_for(lambda record: record["type"] == "agent_settled")
        await leave(watcher)

    assert answers == [False]


@pytest.mark.anyio
@pytest.mark.parametrize("winner", ["first", "second"])
async def test_a_prompt_that_loses_to_another_leaves_the_winners_transcript(
    tmp_path: Path, winner: str
) -> None:
    provider = GatedProvider(tool_turn_streams())
    provider.hold_before(2)
    session = await load_session(tmp_path, provider)
    ask_before_each_turn(session)
    core = RpcCore(session, detached_dialogs="wait")

    async with core.running(), anyio.create_task_group() as tasks:
        first = await join(core, tasks)
        second = await join(core, tasks)
        # Two prompts from two connections, both waiting in their input hook:
        # whichever is answered first runs, and the other is refused.
        first.send({"type": "prompt", "message": "first", "id": "p1"})
        asked_first = await first.wait_for(is_dialog)
        taken = await second.request({"type": "control", "action": "take", "force": True})
        assert taken["success"] is True
        second.send({"type": "prompt", "message": "second", "id": "p2"})
        asked_second = await second.wait_for(
            lambda record: is_dialog(record) and record["id"] != asked_first["id"]
        )
        order = [asked_first, asked_second] if winner == "first" else [asked_second, asked_first]
        for asked in order:
            second.send({"type": "extension_ui_response", "id": asked["id"], "confirmed": True})
            await settle()
        await provider.held.wait()
        loser = second if winner == "first" else first
        refused = await loser.wait_for(
            lambda record: record["type"] == "response" and record["command"] == "prompt"
        )
        assert refused["success"] is False

        # The run goes on, and so must the transcript the core keeps of it: a
        # snapshot taken without it would come from `session.messages`, which
        # runs ahead of the events and behind them. (Held at a provider event
        # the two agree, so it is the transcript that is looked at.)
        transcript = core._transcript  # noqa: SLF001 - test seam
        assert transcript is not None
        assert [message.role for message in transcript] == ["user"]  # type: ignore[attr-defined]
        snapshot = (await (await join(core, tasks)).request({"type": "attach"}))["data"]
        assert [message["role"] for message in snapshot["messages"]] == ["user"]  # type: ignore[index]
        provider.release()
        tasks.cancel_scope.cancel()
