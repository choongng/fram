"""Pure Pi-compatible provider/tool agent loop."""

from __future__ import annotations

import asyncio
import json
import traceback
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing
from inspect import isawaitable
from time import monotonic_ns
from typing import Any, TypeGuard

from tau_agent.cache_hints import long_lived_conversation
from tau_agent.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ProviderRetryEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from tau_agent.messages import (
    AgentMessage,
    AssistantContent,
    AssistantDiagnosticError,
    AssistantMessage,
    AssistantMessageDiagnostic,
    ResponseTiming,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    UserMessage,
    reasoning_budget_cut,
    reasoning_loop_cut,
    text_loop_cut,
    tool_call_loop_cut,
)
from tau_agent.provider import CancellationToken, ModelProvider
from tau_agent.provider_events import (
    STREAM_ENDED_WITHOUT_TERMINAL,
    AssistantDoneEvent,
    AssistantErrorEvent,
    AssistantMessageEvent,
    AssistantRetryEvent,
    AssistantStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from tau_agent.tool_arguments import argument_problems, invalid_arguments_message
from tau_agent.tool_history import repair_tool_history
from tau_agent.tools import AgentTool, AgentToolResult, ToolReportedError
from tau_agent.turns import AgentTurnContext, AgentTurnDecision, FinishTurn
from tau_agent.types import JSONValue

BeforeToolCall = Callable[[ToolCall], Awaitable[tuple[bool, str | None]]]
AfterToolCall = Callable[
    [ToolCall, AgentToolResult, bool],
    Awaitable[tuple[AgentToolResult, bool]],
]


async def run_agent_loop(
    *,
    provider: ModelProvider,
    model: str,
    system: str,
    messages: list[AgentMessage],
    tools: list[AgentTool],
    prompts: Sequence[AgentMessage] = (),
    prelude_messages: Sequence[AgentMessage] = (),
    max_turns: int | None = None,
    report_at_max_turns: bool = False,
    signal: CancellationToken | None = None,
    session_id: str | None = None,
    get_steering_messages: Callable[[], Sequence[AgentMessage]] | None = None,
    get_follow_up_messages: Callable[[], Sequence[AgentMessage]] | None = None,
    before_tool_call: BeforeToolCall | None = None,
    after_tool_call: AfterToolCall | None = None,
    long_lived: bool = False,
    finish_turn: FinishTurn | None = None,
    get_system: Callable[[], str] | None = None,
) -> AsyncIterator[AgentEvent]:
    """Run the provider/tool loop and emit Pi-compatible agent events.

    With `report_at_max_turns`, `max_turns` is a budget the model is told
    about: a note goes in TURN_CAP_WARN_AHEAD turns before the cap, and past
    the cap one last request asks for a report, so the run ends with that
    reply instead of an error. Tools stay on that request, since some
    providers reject tool history without definitions and dropping them would
    change the cached prefix; a call in the reply is not run.

    `long_lived` marks every request as from a long-lived conversation (an
    interactive session that waits on its user), so a provider with a longer
    prompt-cache lifetime uses it; see :mod:`tau_agent.cache_hints`.

    With `get_system`, each request reads the system prompt afresh, so a change
    made while the run goes on (an extension's prompt section) reaches the next
    request rather than the next run.
    """
    new_messages = list(prompts)
    if prompts:
        messages.extend(prompts)

    yield AgentStartEvent()
    yield TurnStartEvent()
    for message in prelude_messages:
        yield MessageStartEvent(message=message)
        yield MessageEndEvent(message=message)
    for prompt in prompts:
        yield MessageStartEvent(message=prompt)
        yield MessageEndEvent(message=prompt)

    if max_turns is not None and max_turns < 1:
        error = _error_message(model, "max_turns must be at least 1")
        messages.append(error)
        new_messages.append(error)
        yield MessageStartEvent(message=error)
        yield MessageEndEvent(message=error)
        await _finish_turn(finish_turn, error, (), messages, new_messages, signal)
        yield TurnEndEvent(message=error, continuation="end")
        yield AgentEndEvent(messages=new_messages)
        return

    tool_by_name = {tool.name: tool for tool in tools}
    turn = 1
    first_turn = True
    pending = tuple(get_steering_messages() if get_steering_messages else ())
    # Error text of the tool call that cancelled the run, e.g. a hook's reason.
    stop_note: str | None = None
    explicit_continuation = False

    while True:
        has_more_tools = True
        while has_more_tools or pending:
            if not first_turn:
                yield TurnStartEvent()
            first_turn = False

            for message in pending:
                messages.append(message)
                new_messages.append(message)
                yield MessageStartEvent(message=message)
                yield MessageEndEvent(message=message)
            pending = ()

            final_report = report_at_max_turns and max_turns is not None and turn > max_turns

            if max_turns is not None and turn > max_turns and not final_report:
                error = _error_message(model, f"Agent stopped after max_turns={max_turns}")
                messages.append(error)
                new_messages.append(error)
                yield MessageStartEvent(message=error)
                yield MessageEndEvent(message=error)
                await _finish_turn(finish_turn, error, (), messages, new_messages, signal)
                yield TurnEndEvent(message=error, continuation="end")
                yield AgentEndEvent(messages=new_messages)
                return

            if signal is not None and signal.is_cancelled():
                # A request started after a cancel would fail as a provider error.
                aborted = _aborted_message(model, stop_note)
                messages.append(aborted)
                new_messages.append(aborted)
                yield MessageStartEvent(message=aborted)
                yield MessageEndEvent(message=aborted)
                await _finish_turn(finish_turn, aborted, (), messages, new_messages, signal)
                yield TurnEndEvent(message=aborted, continuation="end")
                yield AgentEndEvent(messages=new_messages)
                return

            if report_at_max_turns and max_turns is not None:
                cap_note = _turn_cap_note(turn, max_turns)
                if cap_note is not None:
                    messages.append(cap_note)
                    new_messages.append(cap_note)
                    yield MessageStartEvent(message=cap_note)
                    yield MessageEndEvent(message=cap_note)

            # Python async generators cannot pass a yielding callback through a
            # normal await cleanly, so consume the assistant sub-generator and
            # retain its final message through the terminal event.
            assistant = None
            # Set on every request, not inherited: a sub-agent's loop runs in a
            # task copied from its parent's context and has its own lifetime.
            with long_lived_conversation(long_lived):
                async for event in _assistant_events(
                    provider=provider,
                    model=model,
                    system=get_system() if get_system is not None else system,
                    messages=provider_context(messages),
                    tools=tools,
                    signal=signal,
                    session_id=session_id,
                ):
                    if isinstance(event, MessageEndEvent) and isinstance(
                        event.message, AssistantMessage
                    ):
                        # Subscribers persist at message_end. The consumer may close
                        # the stream there, so commit before yielding the event.
                        assistant = event.message
                        messages.append(assistant)
                        new_messages.append(assistant)
                    yield event

            if assistant is None:  # defensive: _assistant_events always terminates
                assistant = _error_message(model, "Provider produced no assistant message")
                yield MessageStartEvent(message=assistant)
                messages.append(assistant)
                new_messages.append(assistant)
                yield MessageEndEvent(message=assistant)

            if assistant.stop_reason in {"error", "aborted"}:
                await _finish_turn(finish_turn, assistant, (), messages, new_messages, signal)
                yield TurnEndEvent(message=assistant, continuation="end")
                yield AgentEndEvent(messages=new_messages)
                return

            tool_results: list[ToolResultMessage] = []
            calls = list(assistant.tool_calls)
            all_tools_terminate = True
            cut = calls[-1] if calls and assistant.stop_reason == "length" else None
            for call in calls:
                cancelled_before = signal is not None and signal.is_cancelled()
                async for event in _execute_tool_call(
                    call,
                    tool_by_name,
                    signal,
                    before_tool_call,
                    after_tool_call,
                    cut_note=(
                        TURN_CAP_REFUSAL
                        if final_report
                        else _cut_tool_call_note(assistant, call)
                        if call is cut
                        else None
                    ),
                ):
                    if isinstance(event, ToolExecutionEndEvent):
                        all_tools_terminate = all_tools_terminate and event.result.terminate is True
                    if isinstance(event, MessageEndEvent) and isinstance(
                        event.message, ToolResultMessage
                    ):
                        tool_results.append(event.message)
                        messages.append(event.message)
                        new_messages.append(event.message)
                        if (
                            stop_note is None
                            and not cancelled_before
                            and signal is not None
                            and signal.is_cancelled()
                            and event.message.is_error
                            # Details mean the tool ran and this is its report,
                            # such as an interrupted command's output. That
                            # says nothing of why the run was stopped.
                            and not event.message.details
                        ):
                            stop_note = event.message.text or None
                    yield event

            # Termination is a batch scheduling hint, not an interruption of
            # sibling tools or cancellation. Only final, post-hook results count.
            has_more_tools = bool(calls) and (
                not all_tools_terminate or (signal is not None and signal.is_cancelled())
            )
            decision = await _finish_turn(
                finish_turn, assistant, tool_results, messages, new_messages, signal
            )
            ends = final_report or (decision is not None and decision.action == "end")
            # The next pass would only add an aborted or turn-cap error turn.
            no_request_follows = (signal is not None and signal.is_cancelled()) or (
                max_turns is not None and turn >= max_turns and not report_at_max_turns
            )
            yield TurnEndEvent(
                message=assistant,
                tool_results=tool_results,
                continuation=(
                    "end"
                    if ends or no_request_follows
                    else "continue"
                    if has_more_tools or (decision is not None and decision.action == "continue")
                    else "if_queued"
                ),
            )
            if ends:
                yield AgentEndEvent(messages=new_messages)
                return

            turn += 1
            explicit_continuation = decision is not None and decision.action == "continue"
            pending = tuple(get_steering_messages() if get_steering_messages else ())
            if has_more_tools or pending:
                explicit_continuation = False

        follow_ups = tuple(get_follow_up_messages() if get_follow_up_messages else ())
        if follow_ups:
            pending = follow_ups
            explicit_continuation = False
            continue
        if explicit_continuation:
            explicit_continuation = False
            continue
        break

    yield AgentEndEvent(messages=new_messages)


TURN_CAP_WARN_AHEAD = 2
TURN_CAP_REFUSAL = "Not run: the turn limit for this run was reached."


def _turn_cap_note(turn: int, max_turns: int) -> UserMessage | None:
    """The steering note for `turn` under a reported turn cap, if one is due."""
    if turn > max_turns:
        return UserMessage(
            content=(
                f"Turn limit reached ({max_turns} used): no more tool calls. "
                "Write your final report now: what you did, and what is left."
            )
        )
    left = max_turns - turn + 1
    if left == TURN_CAP_WARN_AHEAD and max_turns > TURN_CAP_WARN_AHEAD:
        return UserMessage(
            content=(f"{left} turns left: finish what you are doing and write your report.")
        )
    return None


async def _finish_turn(
    callback: FinishTurn | None,
    message: AssistantMessage,
    tool_results: Sequence[ToolResultMessage],
    messages: Sequence[AgentMessage],
    new_messages: Sequence[AgentMessage],
    signal: CancellationToken | None,
) -> AgentTurnDecision | None:
    if callback is None:
        return None
    decision = callback(
        AgentTurnContext(
            message=message,
            tool_results=tuple(tool_results),
            messages=tuple(messages),
            new_messages=tuple(new_messages),
        ),
        signal,
    )
    return await decision if isawaitable(decision) else decision


def provider_context(messages: list[AgentMessage]) -> list[AgentMessage]:
    """Return replayable messages while retaining failures in durable history.

    Public so a caller re-sending the loop's request (continuation compaction)
    sends the same messages, byte for byte, and hits the prompt cache.

    Providers cannot consistently accept an assistant turn with no content. Tau
    persists terminal failures for diagnostics, but an empty failed or aborted
    turn, or one cut off at the output limit, is not model context and must not
    poison the next request.

    A turn the reasoning-loop guard cut keeps its reasoning in history only:
    handed a loop, a model tends to pick the same thread up.

    A turn with no text and no tool call is sent with a line of text in their
    place, and left out while it is the last message: there the line would be
    the start of a reply for the model to continue. Each of these depends on
    the stored turn alone, so once another message follows a turn it reads the
    same in every later request and the cached prefix holds.

    A message marked `exclude_from_context` is the person's own record, shown
    to them and never to the model.
    """
    kept = [
        message
        for message in messages
        if not _empty_failure(message) and not getattr(message, "exclude_from_context", False)
    ]
    while kept and _is_assistant_without_reply(kept[-1]):
        kept.pop()
    return list(repair_tool_history(tuple(map(_replayed, kept))).messages)


LOOPED_TURN_TEXT = "[Reasoning stopped here because it had started to repeat.]"
#: What stands as the text of a replayed turn whose text the guard cut for
#: looping (`text_loop_cut`), in place of that text.
LOOPED_TEXT = "[This reply was stopped and left out: it had started to repeat itself.]"
#: What stands as the text of a replayed turn that has reasoning but no text and
#: no tool call: one cut at its thinking budget, and any other.
BUDGET_CUT_TURN_TEXT = "[Reasoning stopped here because it reached its budget.]"
REASONING_ONLY_TURN_TEXT = "[This reply ended after its reasoning, before an answer or tool call.]"
#: The same for a turn that ended normally with nothing at all in it.
EMPTY_TURN_TEXT = "[This reply was empty.]"


def _is_assistant_without_reply(message: AgentMessage) -> TypeGuard[AssistantMessage]:
    """Whether `message` is an assistant turn with no tool call and no text
    beyond whitespace, which providers treat as no text at all."""
    return (
        isinstance(message, AssistantMessage)
        and not message.tool_calls
        and not message.text.strip()
    )


def _empty_failure(message: AgentMessage) -> bool:
    """Whether `message` is a failed, aborted or cut-off turn that got nowhere:
    not even reasoning."""
    return (
        _is_assistant_without_reply(message)
        and message.stop_reason in {"error", "aborted", "length"}
        and not _reasoning(message)
    )


def _reasoning(message: AssistantMessage) -> list[AssistantContent]:
    return [block for block in message.content if isinstance(block, ThinkingContent)]


def _replayed(message: AgentMessage) -> AgentMessage:
    """`message` as a request carries it.

    The reasoning of a turn the reasoning-loop guard cut is dropped, and its
    text too when that is what looped.

    A turn with no reply gets a line of text in place of any blank text.
    Providers carry reasoning beside a turn's content or not at all, so without
    the line such a turn reaches the server with empty or blank content, which
    some reject, or is left out of the request, which puts two user turns in a
    row. Its reasoning stays for the formats that replay it.
    """
    if not isinstance(message, AssistantMessage):
        return message
    if text_loop_cut(message):
        # Sent back, the words it went round are copied again.
        kept = [b for b in message.content if not isinstance(b, (ThinkingContent, TextContent))]
        return message.model_copy(update={"content": [*kept, TextContent(text=LOOPED_TEXT)]})
    looped = reasoning_loop_cut(message)
    if not _is_assistant_without_reply(message):
        if not (looped and _reasoning(message)):
            return message
        content = [block for block in message.content if not isinstance(block, ThinkingContent)]
        return message.model_copy(update={"content": content})
    reasoning = _reasoning(message)
    if looped:
        reasoning, text = [], LOOPED_TURN_TEXT
    elif reasoning_budget_cut(message):
        text = BUDGET_CUT_TURN_TEXT
    else:
        text = REASONING_ONLY_TURN_TEXT if reasoning else EMPTY_TURN_TEXT
    return message.model_copy(update={"content": [*reasoning, TextContent(text=text)]})


async def _assistant_events(
    *,
    provider: ModelProvider,
    model: str,
    system: str,
    messages: list[AgentMessage],
    tools: list[AgentTool],
    signal: CancellationToken | None,
    session_id: str | None,
) -> AsyncIterator[AgentEvent]:
    """Send one request and pass its reply on as message events.

    The reply always ends in a `MessageEndEvent`. A cancel while the provider
    is silent ends it as aborted, and an exception the provider lets out ends
    it as an error, each with what had arrived.
    """

    def request() -> AsyncIterator[AssistantMessageEvent]:
        return provider.stream_response(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            signal=signal,
            session_id=session_id,
        )

    async with aclosing(_until_aborted(request, signal)) as source:
        async for event in _reply_events(source, model=model, signal=signal):
            yield event


async def _reply_events(
    source: AsyncIterator[AssistantMessageEvent],
    *,
    model: str,
    signal: CancellationToken | None,
) -> AsyncIterator[AgentEvent]:
    started = finished = False
    partial = AssistantMessage(content=[], model=model)
    provider_elapsed_ns = 0
    first_output_elapsed_ns: int | None = None
    while True:
        wait_started_ns = monotonic_ns()
        failure: AssistantMessage | None = None
        try:
            event = await anext(source)
        except StopAsyncIteration:
            break
        except _StreamAborted:
            failure = partial.model_copy(
                update={"stop_reason": "aborted", "error_message": "Operation aborted"}
            )
        except Exception as exc:  # noqa: BLE001 - a provider must not end the run unanswered
            failure = _stream_failure(partial, exc)
        provider_elapsed_ns += max(0, monotonic_ns() - wait_started_ns)
        if failure is not None:
            if finished:
                # The reply was already whole: only the stream's end went wrong.
                break
            failure.timing = _response_timing(first_output_elapsed_ns, provider_elapsed_ns)
            if not started:
                yield MessageStartEvent(message=failure)
            yield MessageEndEvent(message=failure)
            break
        if first_output_elapsed_ns is None and isinstance(
            event,
            (
                TextDeltaEvent,
                ThinkingDeltaEvent,
                ToolCallStartEvent,
                ToolCallDeltaEvent,
                ToolCallEndEvent,
            ),
        ):
            first_output_elapsed_ns = provider_elapsed_ns
        if isinstance(event, AssistantStartEvent):
            started = True
            partial = event.partial
            yield MessageStartEvent(message=event.partial)
        elif isinstance(event, AssistantDoneEvent):
            finished = True
            event.message.timing = _response_timing(
                first_output_elapsed_ns,
                provider_elapsed_ns,
            )
            if not started:
                yield MessageStartEvent(message=event.message)
            yield MessageEndEvent(message=event.message)
        elif isinstance(event, AssistantErrorEvent):
            finished = True
            if event.reason == "error" and signal is not None and signal.is_cancelled():
                # A stream cut by a cancel stops with no terminal event, which
                # the provider bridge reports as its own error. The caller
                # stopped it: record the turn as aborted, not as a provider
                # fault, keeping a real provider error's own text.
                event.error.stop_reason = "aborted"
                if event.error.error_message in (None, STREAM_ENDED_WITHOUT_TERMINAL):
                    event.error.error_message = "Operation aborted"
            event.error.timing = _response_timing(
                first_output_elapsed_ns,
                provider_elapsed_ns,
            )
            if not started:
                yield MessageStartEvent(message=event.error)
            yield MessageEndEvent(message=event.error)
        elif isinstance(event, AssistantRetryEvent):
            # A transient retry between attempts: the failed attempt left no
            # content, or only thinking that the retry drops, so it is surfaced
            # as its own status event for frontends to show. The time to first
            # output is taken from the attempt whose output is kept.
            first_output_elapsed_ns = None
            partial = partial.model_copy(update={"content": []})
            yield ProviderRetryEvent(
                attempt=event.attempt,
                max_attempts=event.max_attempts,
                delay_seconds=event.delay_seconds,
                message=event.message,
            )
        else:
            partial = event.partial
            yield MessageUpdateEvent(
                message=event.partial,
                assistant_message_event=event,
            )


def _stream_failure(partial: AssistantMessage, exc: Exception) -> AssistantMessage:
    """`partial`, ended as an error by an exception the provider let out."""
    diagnostic = AssistantMessageDiagnostic(
        type="provider_error",
        error=AssistantDiagnosticError(
            name=type(exc).__name__,
            message=str(exc),
            stack="".join(traceback.format_exception(exc)),
        ),
    )
    return partial.model_copy(
        update={
            "stop_reason": "error",
            "error_message": f"Provider stream failed: {type(exc).__name__}: {exc}",
            "diagnostics": [*(partial.diagnostics or []), diagnostic],
        }
    )


#: How long a stream given up on may take to close its connection.
_STREAM_CLOSE_SECONDS = 1.0


class _StreamAborted(Exception):
    """The run was aborted while its provider was silent."""


async def _until_aborted(
    request: Callable[[], AsyncIterator[AssistantMessageEvent]],
    signal: CancellationToken | None,
) -> AsyncGenerator[AssistantMessageEvent]:
    """Pass on the events of `request`'s stream, raising `_StreamAborted` when
    `signal` is cancelled while the stream is silent.

    A provider looks at the signal between the lines it receives, so while a
    server says nothing, as when it reads a long prompt, a cancel would wait
    for its next line. Here the wait is given up and the stream closed.

    One task reads the whole stream, since a stream may hold a timeout that has
    to be left in the task that entered it. It reads an event only when asked
    for one, as if the caller read the stream itself.
    """
    if signal is None:
        async for event in request():
            yield event
        return
    asked = asyncio.Event()
    given_up = False
    answer: asyncio.Future[AssistantMessageEvent]

    async def read() -> None:
        await asked.wait()
        source = request()
        try:
            async for event in source:
                if given_up:  # The stream went on after its cancel.
                    return
                asked.clear()
                answer.set_result(event)
                await asked.wait()
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                await aclose()

    reader = asyncio.create_task(read())
    waited: set[asyncio.Future[Any]]
    try:
        while True:
            answer = asyncio.get_running_loop().create_future()
            asked.set()
            while not answer.done():
                waited = {answer, reader}
                await asyncio.wait(
                    waited,
                    timeout=_ABORT_POLL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if answer.done():
                    break
                if reader.done():
                    reader.result()
                    return
                if signal.is_cancelled():
                    raise _StreamAborted
            yield answer.result()
    finally:
        given_up = True
        if not reader.done():
            reader.cancel()
            await asyncio.wait({reader}, timeout=_STREAM_CLOSE_SECONDS)
        if reader.done() and not reader.cancelled():
            reader.exception()  # Looked at, so that asyncio does not log it.


async def timed_response(
    provider: ModelProvider,
    *,
    model: str,
    system: str,
    messages: list[AgentMessage],
) -> AssistantMessage | None:
    """Send one tool-less request and return its final message, timed as the loop times it."""
    final: AssistantMessage | None = None
    async for event in _assistant_events(
        provider=provider,
        model=model,
        system=system,
        messages=messages,
        tools=[],
        signal=None,
        session_id=None,
    ):
        if isinstance(event, MessageEndEvent) and isinstance(event.message, AssistantMessage):
            final = event.message
    return final


def _response_timing(
    first_output_elapsed_ns: int | None,
    total_elapsed_ns: int,
) -> ResponseTiming:
    """Build persistable durations from time spent awaiting provider events."""
    return ResponseTiming(
        time_to_first_output_ms=(
            first_output_elapsed_ns // 1_000_000 if first_output_elapsed_ns is not None else None
        ),
        total_duration_ms=total_elapsed_ns // 1_000_000,
    )


async def _execute_tool_call(
    call: ToolCall,
    tools: Mapping[str, AgentTool],
    signal: CancellationToken | None,
    before_tool_call: BeforeToolCall | None,
    after_tool_call: AfterToolCall | None,
    *,
    cut_note: str | None = None,
) -> AsyncIterator[AgentEvent]:
    """Run `call`; a call cut off at the output limit (`cut_note`) is not run
    and is answered with the note instead."""
    yield ToolExecutionStartEvent(
        tool_call_id=call.id,
        tool_name=call.name,
        args=call.arguments,
    )

    blocked = False
    block_reason: str | None = None
    if cut_note is not None:
        blocked, block_reason = True, cut_note
    elif before_tool_call is not None:
        blocked, block_reason = await before_tool_call(call)

    if blocked:
        result = _error_result(block_reason or "Tool execution was blocked")
    elif signal is not None and signal.is_cancelled():
        result = _error_result("Operation aborted")
    else:
        tool = tools.get(call.name)
        if tool is None:
            result = _error_result(f"Tool {call.name} not found")
        else:
            arguments, problems = await _checked_arguments(tool, call, signal)
            if signal is not None and signal.is_cancelled():
                # Aborted while the arguments were being prepared: the tool
                # must not start with a signal that is already cancelled.
                result = _error_result("Operation aborted")
            elif problems:
                result = _error_result(invalid_arguments_message(call.name, problems))
            else:
                result, updates = await _run_tool(tool, call, arguments, signal)
                for update in updates:
                    yield ToolExecutionUpdateEvent(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        args=call.arguments,
                        partial_result=update,
                    )

    is_error = result.is_error
    if after_tool_call is not None:
        result, is_error = await after_tool_call(call, result, is_error)

    yield ToolExecutionEndEvent(
        tool_call_id=call.id,
        tool_name=call.name,
        result=result,
        is_error=is_error,
    )
    message = ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=result.content,
        details=result.details,
        added_tool_names=result.added_tool_names,
        is_error=is_error,
    )
    yield MessageStartEvent(message=message)
    yield MessageEndEvent(message=message)


async def _checked_arguments(
    tool: AgentTool, call: ToolCall, signal: CancellationToken | None = None
) -> tuple[Mapping[str, JSONValue], list[str]]:
    # Arguments that did not parse as JSON arrive as `RAW_ARGUMENTS` alone,
    # and the tool reports those itself.
    if set(call.arguments) == {RAW_ARGUMENTS}:
        return call.arguments, []
    arguments: Mapping[str, JSONValue] = call.arguments
    if tool.prepare_arguments is not None:
        try:
            # A preparer may have to ask another process, so its answer is
            # awaited when it is awaitable; a plain function costs nothing.
            prepared = tool.prepare_arguments(call.arguments)
            if isawaitable(prepared):
                arguments = await _unless_aborted(prepared, signal)
            else:
                arguments = prepared
        except asyncio.CancelledError:
            # The run being cancelled passes through; a preparer whose own wait
            # was cancelled, by the other process going away say, has failed.
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return call.arguments, ["argument preparation was cancelled"]
        except Exception as exc:  # noqa: BLE001 - tools are an isolation boundary
            return call.arguments, [str(exc)]
    return arguments, argument_problems(tool.parameters, arguments)


#: How often a wait on a provider or a preparer looks at the cancellation signal,
#: which can be asked whether it is cancelled but cannot be awaited.
_ABORT_POLL_SECONDS = 0.05


class _PreparationAborted(Exception):
    """The run was aborted while a tool's arguments were being prepared."""


async def _unless_aborted(
    pending: Awaitable[Mapping[str, JSONValue]], signal: CancellationToken | None
) -> Mapping[str, JSONValue]:
    """Await `pending`, giving up when `signal` is cancelled first.

    A preparer that asks another process may never answer, and an abort has to
    end the call all the same, so the wait is abandoned and the preparer is
    cancelled without waiting for it to finish.
    """
    if signal is None:
        return await pending
    task = asyncio.ensure_future(pending)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_ABORT_POLL_SECONDS)
            if done:
                return task.result()
            if signal.is_cancelled():
                raise _PreparationAborted("Operation aborted")
    finally:
        if not task.done():
            task.cancel()


async def _run_tool(
    tool: AgentTool,
    call: ToolCall,
    arguments: Mapping[str, JSONValue],
    signal: CancellationToken | None,
) -> tuple[AgentToolResult, list[AgentToolResult]]:
    updates: list[AgentToolResult] = []
    accepting = True

    def on_update(partial: AgentToolResult) -> None:
        if accepting:
            updates.append(partial.model_copy(deep=True))

    try:
        result = await tool.execute(call.id, arguments, signal, on_update)
        return result, updates
    except asyncio.CancelledError:
        raise
    except ToolReportedError as reported:
        # The tool's own account of its failure, kept whole.
        return reported.result.model_copy(update={"is_error": True}), updates
    except Exception as exc:  # noqa: BLE001 - tools are an isolation boundary
        return _error_result(str(exc)), updates
    finally:
        accepting = False


#: The one argument a provider hands on for a call whose argument text is not
#: valid JSON: the text itself.
RAW_ARGUMENTS = "_raw_arguments"


def _cut_tool_call_note(message: AssistantMessage, call: ToolCall) -> str:
    """The answer to `call`, the last call of `message`, a reply that ended at
    the output limit while writing it.

    A cut call is not run: its arguments end where the limit fell, so even ones
    that parse may be incomplete. The model is told so and how to send less.
    """
    raw = call.arguments.get(RAW_ARGUMENTS) if set(call.arguments) == {RAW_ARGUMENTS} else None
    chars = len(raw) if isinstance(raw, str) else len(json.dumps(call.arguments))
    if tool_call_loop_cut(message):
        what = (
            "its arguments started repeating the same text over and over, so the reply "
            f"was stopped after {chars} characters"
        )
        step = (
            "If the file really holds this much repeated text, generate it with a "
            "short script instead of writing it out. Otherwise send it again without "
            "the repetition, and send less in one call"
        )
    else:
        what = f"the reply reached the output limit after {chars} characters of its arguments"
        step = "Send less in one call"
    return (
        f"This {call.name} call was cut off: {what}. It did not run, and nothing it "
        f"would have done was done. {step}: to write or edit a file, write it in "
        "smaller parts, one call per part."
    )


def _error_result(message: str) -> AgentToolResult:
    return AgentToolResult(content=[TextContent(text=message)], details={}, is_error=True)


def _error_message(model: str, message: str) -> AssistantMessage:
    return AssistantMessage(
        model=model,
        content=[],
        stop_reason="error",
        error_message=message,
    )


def _aborted_message(model: str, reason: str | None) -> AssistantMessage:
    return AssistantMessage(
        model=model,
        content=[],
        stop_reason="aborted",
        error_message=reason or "Operation aborted",
    )
