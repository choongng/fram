"""Several clients on one session: who drives, and who watches."""

from pathlib import Path

import anyio
import pytest

from rpc_helpers import GatedProvider, WireClient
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
    assert driver.events == []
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
            "reason": "disconnect",
            "seq": core.seq,
        }
        taken = await watcher.request({"type": "control", "action": "take"})
        late = await join(core, tasks)
        assert await roles(late) == {"clientId": "c3", "role": "observer", "controller": "c2"}
        await leave(watcher)
        await leave(late)

    assert taken["data"] == {"clientId": "c2", "role": "controller", "controller": "c2"}


class _BrokenProvider:
    """A provider that fails in a way nobody planned for."""

    async def stream_response(self, **kwargs: object):  # type: ignore[no-untyped-def]
        del kwargs
        raise KeyError("no such thing")
        yield  # pragma: no cover - makes this an async generator


@pytest.mark.anyio
async def test_a_provider_that_raises_what_nobody_planned_for_ends_no_server(
    tmp_path: Path,
) -> None:
    session = await load_session(tmp_path, _BrokenProvider())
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
