"""OpenAI-compatible chat completions provider.

Most OpenAI-compatible models are served over `/chat/completions`. Newer
reasoning models (e.g. ``gpt-5.5``/``gpt-5.4`` and the ``*-codex`` family)
reject the combination of function tools and ``reasoning_effort`` on that
endpoint and require ``/v1/responses`` instead. This adapter routes those
models to the Responses API at request time while leaving every other model on
the original chat-completions path unchanged.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing, suppress
from dataclasses import replace
from json import dumps, loads
from typing import Any, Protocol

import httpx2

from tau_agent.messages import (
    SYSTEM_NOTE,
    TOOL_CALL_LOOP_CUT,
    AgentMessage,
    AssistantMessage,
    AssistantMessageDiagnostic,
    CustomMessage,
    ImageContent,
    ThinkingContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    assistant_content,
    message_to_user,
)
from tau_agent.tools import AgentTool, ToolCall
from tau_agent.types import JSONValue
from tau_ai._provider_events import (
    ProviderErrorEvent,
    ProviderEvent,
    ProviderResponseEndEvent,
    ProviderResponseStartEvent,
    ProviderTextDeltaEvent,
    ProviderThinkingDeltaEvent,
    ProviderToolCallEvent,
)
from tau_ai.content import (
    NON_VISION_TOOL_IMAGE_PLACEHOLDER,
    NON_VISION_USER_IMAGE_PLACEHOLDER,
    messages_have_images,
    text_and_images,
)
from tau_ai.env import OpenAICompatibleConfig
from tau_ai.events import AssistantMessageEvent
from tau_ai.http import PROVIDER_LINE_LIMIT, create_async_client, is_json_response
from tau_ai.http_errors import (
    provider_error_detail_from_mapping,
    provider_http_error_detail,
)
from tau_ai.loop_cuts import looping_tool_arguments_cut
from tau_ai.openai_cache import is_direct_openai_url, openai_prompt_cache_key
from tau_ai.provider import CancellationToken
from tau_ai.provider_errors import provider_exception_error_event, provider_http_error_event
from tau_ai.retry import (
    RETRYABLE_TRANSPORT_ERRORS,
    STREAM_CUT_IN_ANSWER,
    STREAM_CUT_IN_TOOL_CALL,
    StreamCutShortError,
    provider_retry_event,
    retry_delay_seconds,
    wait_for_retry,
)
from tau_ai.stall import StreamStallError, stall_guarded, stream_stall_seconds
from tau_ai.stream import FILTERED_INCOMPLETE, canonicalize_provider_stream, responses_status
from tau_ai.tool_call_ids import fallback_tool_call_id, portable_tool_call_id

# Models that reject function tools + reasoning_effort on /chat/completions and
# must use the /v1/responses endpoint instead.
_RESPONSES_ONLY_PREFIXES: tuple[str, ...] = ("gpt-5.5", "gpt-5.4")


def _use_responses_api(model: str) -> bool:
    """Return whether ``model`` must be served over the Responses API."""
    normalized = model.strip().lower()
    if "codex" in normalized:
        return True
    return any(normalized.startswith(prefix) for prefix in _RESPONSES_ONLY_PREFIXES)


class OpenAICompatibleProvider:
    """Provider adapter for OpenAI-compatible `/chat/completions` APIs.

    Models that require it are transparently served over `/v1/responses`.
    """

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._owns_client = client is None

    async def aclose(self) -> None:
        """Close the underlying HTTP client if this provider created it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def set_response_headers_observer(
        self,
        observer: Callable[[Mapping[str, str]], None] | None,
    ) -> None:
        """Replace the host callback that observes completed response headers."""
        self._config = replace(self._config, response_headers_observer=observer)

    def set_model_controls(
        self,
        *,
        reasoning_effort: str | None,
        include_reasoning_effort_none: bool,
        omit_reasoning: bool,
        supports_images: bool,
        compat: Mapping[str, JSONValue],
    ) -> None:
        """Change what later requests ask of the model; one under way is not affected.

        For a host whose user changes the thinking level, or that learns what
        a local model supports only once its server has loaded it.
        """
        self._config = replace(
            self._config,
            reasoning_effort=reasoning_effort,
            include_reasoning_effort_none=include_reasoning_effort_none,
            omit_reasoning=omit_reasoning,
            supports_images=supports_images,
            compat=compat,
        )

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        """Stream one response as Pi-compatible assistant message events."""
        raw = self._stream_provider_events(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            signal=signal,
            session_id=session_id,
        )
        return canonicalize_provider_stream(
            raw,
            api=self._config.api,
            provider=getattr(self._config, "provider_name", "openai-compatible"),
            model=model,
            independent_channels=not (
                self._config.api == "openai-responses"
                or (self._config.infer_api_from_model and _use_responses_api(model))
            ),
        )

    def _stream_provider_events(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one model response as provider-neutral events."""
        if self._config.api == "openai-responses" or (
            self._config.infer_api_from_model and _use_responses_api(model)
        ):
            return self._stream_responses(
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                signal=signal,
                session_id=session_id,
            )
        return self._stream_chat_completions(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            signal=signal,
            session_id=session_id,
        )

    def _stream_chat_completions(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one chat completion response as provider-neutral events."""
        affinity_id = openai_prompt_cache_key(session_id)
        cache_key = self._prompt_cache_key(affinity_id)
        payload = _build_chat_payload(
            model=self._config.model_aliases.get(model, model),
            system=system,
            messages=messages,
            tools=tools,
            reasoning_effort=self._config.reasoning_effort,
            reasoning_effort_parameter=self._config.reasoning_effort_parameter,
            thinking_format=self._config.thinking_format,
            compat=self._config.compat,
            max_tokens=self._config.max_tokens,
            include_reasoning_effort_none=self._config.include_reasoning_effort_none,
            omit_reasoning=self._config.omit_reasoning,
            supports_images=self._config.supports_images,
            prompt_cache_key=cache_key,
            cache_prompt=self._config.cache_prompt,
            id_slot=llama_slot_for_session(session_id, self._config.id_slot_count),
        )
        is_openrouter = self._config.provider_name == "openrouter"
        return self._stream(
            model=model,
            url=f"{self._config.base_url.rstrip('/')}/chat/completions",
            payload=payload,
            parser_factory=lambda: _ChatStreamParser(
                parse_openrouter_metadata=is_openrouter,
            ),
            request_headers=({"X-OpenRouter-Metadata": "enabled"} if is_openrouter else None),
            session_id=affinity_id,
            session_affinity_format=self._session_affinity_format(responses=False),
            has_images=(self._config.supports_images and messages_have_images(messages)),
            signal=signal,
        )

    def _stream_responses(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one `/v1/responses` response as provider-neutral events."""
        affinity_id = openai_prompt_cache_key(session_id)
        cache_key = self._prompt_cache_key(affinity_id)
        payload = _build_responses_payload(
            model=self._config.model_aliases.get(model, model),
            system=system,
            messages=messages,
            tools=tools,
            reasoning_effort=self._config.reasoning_effort,
            max_tokens=self._config.max_tokens,
            supports_images=self._config.supports_images,
            prompt_cache_key=cache_key,
        )
        return self._stream(
            model=model,
            url=f"{self._config.base_url.rstrip('/')}/responses",
            payload=payload,
            parser_factory=_ResponsesStreamParser,
            session_id=affinity_id,
            session_affinity_format=self._session_affinity_format(responses=True),
            has_images=(self._config.supports_images and messages_have_images(messages)),
            signal=signal,
        )

    def _stream(
        self,
        *,
        model: str,
        url: str,
        payload: Mapping[str, JSONValue],
        parser_factory: Callable[[], _StreamParser],
        request_headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        session_affinity_format: str | None = None,
        has_images: bool = False,
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        """Run the shared streaming POST + retry envelope for a given endpoint.

        The per-endpoint differences (SSE chunk handling and final-message
        assembly) live in the ``_StreamParser`` produced by ``parser_factory``;
        everything else — HTTP, status/network retries, cancellation, the
        opening ``response_start`` event — is identical across endpoints.
        """

        async def iterator() -> AsyncIterator[ProviderEvent]:
            client = self._get_client()
            api_key = self._config.api_key
            request_url = url
            headers = dict(self._config.headers or {})
            for key, value in (request_headers or {}).items():
                _set_header(headers, key, value)
            if self._config.provider_name == "github-copilot" and has_images:
                headers["Copilot-Vision-Request"] = "true"
            if self._config.credential_resolver is not None:
                auth = await self._config.credential_resolver()
                api_key = auth.api_key
                headers.update(auth.headers or {})
                if auth.base_url is not None:
                    endpoint = (
                        "/responses"
                        if url.rstrip("/").endswith("/responses")
                        else "/chat/completions"
                    )
                    request_url = f"{auth.base_url.rstrip('/')}{endpoint}"
            if not self._config.omit_authorization_header:
                has_authorization = any(key.casefold() == "authorization" for key in headers)
                if not has_authorization:
                    headers["Authorization"] = f"Bearer {api_key}"
            _apply_session_affinity_headers(headers, session_id, session_affinity_format)

            # The stall timer (tau_ai.stall) ramps per attempt: the first
            # request after an idle can land on a cold model server that sends
            # nothing for as long as its weight load takes, so each retry waits
            # longer before calling the request stalled. The read timeout waits
            # at least as long, so a long prefill before the first token is not
            # taken for a stall.
            attempt = 0
            # Attempts already dropped after thinking: one is asked again, so a
            # hosted model that thinks quietly past the stall is not billed for
            # its reasoning on every retry.
            thought_drops = 0
            while True:
                parser = parser_factory()
                stall = (
                    stream_stall_seconds(attempt, floor_seconds=self._config.timeout_seconds)
                    if self._config.stream_stall
                    else None
                )
                stream_options: dict[str, Any] = {}
                if stall is not None:
                    timeout = self._config.timeout_seconds
                    stream_options["timeout"] = httpx2.Timeout(timeout, read=max(timeout, stall))
                try:
                    async with client.stream(
                        "POST", request_url, json=payload, headers=headers, **stream_options
                    ) as response:
                        response_provider = _response_header_value(
                            response,
                            self._config.response_provider_header,
                        )
                        if response.status_code >= 400:
                            body = await response.aread()
                            body_text = body.decode(errors="replace")
                            if self._should_retry(attempt, status_code=response.status_code):
                                delay = retry_delay_seconds(
                                    attempt,
                                    max_delay_seconds=self._config.max_retry_delay_seconds,
                                )
                                yield provider_retry_event(
                                    attempt=attempt,
                                    max_retries=self._config.max_retries,
                                    delay_seconds=delay,
                                    reason=f"HTTP {response.status_code}",
                                    data={
                                        "status_code": response.status_code,
                                        "body": body_text,
                                    },
                                )
                                attempt += 1
                                if not await wait_for_retry(delay, signal=signal):
                                    return
                                continue
                            yield provider_http_error_event(
                                provider_name=self._config.provider_name,
                                status_code=response.status_code,
                                body=body_text,
                                attempts=attempt + 1,
                                model=model,
                                response_provider=response_provider,
                            )
                            return

                        if is_json_response(response):
                            # A server that ignores `stream: true` (or answers
                            # an error as plain JSON) sends no events; read as
                            # a stream, it would look cut short and be retried
                            # to no purpose, losing what the server said.
                            body_text = (await response.aread()).decode(errors="replace")
                            yield ProviderErrorEvent(
                                message=(
                                    f"{self._config.provider_name} answered with JSON, "
                                    f"not an event stream: {provider_http_error_detail(body_text)}"
                                ),
                                data={"body": body_text, "attempts": attempt + 1},
                                response_provider=response_provider,
                            )
                            return

                        yield ProviderResponseStartEvent(
                            model=model,
                            response_provider=response_provider,
                        )

                        async with aclosing(
                            _sse_events(stall_guarded(_response_lines(response), stall), signal)
                        ) as sse:
                            async for event in sse:
                                events, stop = parser.feed(event)
                                for parser_event in events:
                                    yield parser_event
                                if stop:
                                    break
                        if signal is not None and signal.is_cancelled():
                            return

                        if parser.fatal:
                            return
                        if parser.cut_short:
                            if parser.emitted_content:
                                # An answer or a tool call was under way: what
                                # arrived must not run, and asking again
                                # would repeat what was already said.
                                yield ProviderErrorEvent(
                                    message=(
                                        STREAM_CUT_IN_TOOL_CALL
                                        if parser.writing_tool_call
                                        else STREAM_CUT_IN_ANSWER
                                    ),
                                    data={"attempts": attempt + 1},
                                )
                                return
                            raise StreamCutShortError
                        final_events = parser.finalize()
                        observer = self._config.response_headers_observer
                        if observer is not None:
                            try:
                                observer(dict(response.headers))
                            except Exception as exc:
                                # Observer reporting is also best-effort; response
                                # completion must never depend on metadata hooks.
                                with suppress(Exception):
                                    _append_response_observer_diagnostic(final_events, exc)
                        for parser_event in final_events:
                            yield parser_event
                        return
                except RETRYABLE_TRANSPORT_ERRORS as exc:
                    if (
                        stall is not None
                        and isinstance(exc, httpx2.ReadTimeout)
                        and not isinstance(exc, StreamStallError)
                    ):
                        exc = StreamStallError(max(self._config.timeout_seconds, stall))
                    retryable = not parser.emitted_content and (
                        not parser.emitted_thinking or thought_drops < 1
                    )
                    if retryable and self._should_retry(attempt):
                        thought_drops += int(parser.emitted_thinking)
                        delay = retry_delay_seconds(
                            attempt,
                            max_delay_seconds=self._config.max_retry_delay_seconds,
                        )
                        yield provider_retry_event(
                            attempt=attempt,
                            max_retries=self._config.max_retries,
                            delay_seconds=delay,
                            # Said, so a log or a frontend can tell this case
                            # from a server that never answered.
                            reason=("thinking, then " if parser.emitted_thinking else "")
                            + (
                                str(exc)
                                if isinstance(exc, (StreamStallError, StreamCutShortError))
                                else "network error"
                            ),
                            data={
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                            },
                        )
                        attempt += 1
                        if not await wait_for_retry(delay, signal=signal):
                            return
                        continue
                    yield provider_exception_error_event(
                        provider_name=self._config.provider_name,
                        exc=exc,
                        attempts=attempt + 1,
                        model=model,
                    )
                    return

        return iterator()

    def takes_assistant_prefill(self, model: str) -> bool:
        """Whether a chat-completions request for `model` may end with an
        assistant message that the server continues as the start of its reply
        (llama.cpp does). Off unless the `supportsAssistantPrefill` compat value
        turns it on, since a server that does not continue it answers after it
        or refuses it, and never for a request routed to `/v1/responses`."""
        if self._config.compat.get("supportsAssistantPrefill") is not True:
            return False
        return not (
            self._config.api == "openai-responses"
            or (self._config.infer_api_from_model and _use_responses_api(model))
        )

    def _prompt_cache_key(self, affinity_id: str | None) -> str | None:
        supports = self._config.compat.get("supportsPromptCacheKey")
        if supports is not True and not (
            supports is None and is_direct_openai_url(self._config.base_url)
        ):
            return None
        return affinity_id

    def _session_affinity_format(self, *, responses: bool) -> str | None:
        sends_headers = self._config.compat.get("sendSessionAffinityHeaders")
        if sends_headers is not True and not (
            sends_headers is None and responses and is_direct_openai_url(self._config.base_url)
        ):
            return None
        value = self._config.compat.get("sessionAffinityFormat")
        return value if isinstance(value, str) else "openai"

    def _get_client(self) -> httpx2.AsyncClient:
        if self._client is None:
            self._client = create_async_client(timeout=self._config.timeout_seconds)
        return self._client

    def _should_retry(self, attempt: int, *, status_code: int | None = None) -> bool:
        if attempt >= self._config.max_retries:
            return False
        return status_code is None or _is_transient_status(status_code)


def _set_header(headers: dict[str, str], name: str, value: str) -> None:
    """Set one canonical header without leaving duplicates with different casing."""
    for key in [key for key in headers if key.casefold() == name.casefold()]:
        del headers[key]
    headers[name] = value


def _selected_openrouter_providers(metadata: object) -> set[str]:
    """Return explicitly selected, nonempty providers from OpenRouter metadata."""
    if not isinstance(metadata, Mapping):
        return set()
    endpoints = metadata.get("endpoints")
    if not isinstance(endpoints, Mapping):
        return set()
    available = endpoints.get("available")
    if not isinstance(available, list):
        return set()

    selected: set[str] = set()
    for endpoint in available:
        if not isinstance(endpoint, Mapping) or endpoint.get("selected") is not True:
            continue
        provider = endpoint.get("provider")
        if isinstance(provider, str) and (normalized := provider.strip()):
            selected.add(normalized)
    return selected


def _response_header_value(response: httpx2.Response, header_name: str | None) -> str | None:
    """Return one normalized response metadata header when configured."""
    if header_name is None:
        return None
    value = response.headers.get(header_name)
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


def _apply_session_affinity_headers(
    headers: dict[str, str],
    session_id: str | None,
    affinity_format: str | None,
) -> None:
    if session_id is None or affinity_format is None:
        return
    if affinity_format == "openrouter":
        headers["x-session-id"] = session_id
        return
    if affinity_format == "openai":
        headers["session_id"] = session_id


def _append_response_observer_diagnostic(
    events: list[ProviderEvent],
    exc: Exception,
) -> None:
    for event in events:
        if isinstance(event, ProviderResponseEndEvent):
            diagnostic = AssistantMessageDiagnostic(
                type="response_headers_observer_error",
                details={
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
            )
            event.message.diagnostics = [
                *(event.message.diagnostics or []),
                diagnostic,
            ]
            return


class _StreamParser(Protocol):
    """Per-endpoint SSE handler driven by the shared streaming envelope."""

    # True once text or tool arguments have been emitted; the envelope uses it
    # to decide whether a mid-stream drop is retryable. Thinking alone does not
    # count: nothing has been said or done yet, so a retry drops it and asks
    # again (a server can go quiet after thinking, before its answer).
    emitted_content: bool
    # True once thinking has been emitted: such a drop is retried once.
    emitted_thinking: bool
    # True when the parser already emitted a terminal error event and the
    # envelope must not call finalize().
    fatal: bool

    @property
    def cut_short(self) -> bool:
        """Whether the stream ended before the model finished, in a way that
        is not an answer. Read once the stream has ended. The envelope asks
        again if nothing was said (``emitted_content`` is False), and
        otherwise reports an error that keeps what arrived."""
        ...

    @property
    def writing_tool_call(self) -> bool:
        """Whether a tool call had begun, to say so when a cut is an error."""
        ...

    def feed(self, event: str) -> tuple[list[ProviderEvent], bool]:
        """Consume one SSE ``data:`` payload, returning (events, should_stop)."""
        ...

    def finalize(self) -> list[ProviderEvent]:
        """Return the trailing tool-call and response-end events."""
        ...


#: Finish reasons that say the server gave up on the reply: DeepSeek's two, and
#: OpenRouter's for an upstream that failed, where no `error` object says more.
INTERRUPTED_FINISH_REASONS = frozenset({"insufficient_system_resource", "aborted", "error"})


class _ChatStreamParser:
    """Parser for OpenAI `/chat/completions` SSE chunks."""

    def __init__(self, *, parse_openrouter_metadata: bool = False) -> None:
        self.emitted_content = False
        self.emitted_thinking = False
        self.fatal = False
        # Read as the response starts: by then the request has left any queue,
        # in the context of the caller reading the stream.
        self._cut_argument_loops = looping_tool_arguments_cut()
        self._content_parts: list[str] = []
        self._thinking_parts: list[str] = []
        self._thinking_signature: str | None = None
        # Each call with its index, in the order they began.
        self._tool_calls: list[tuple[int, _ToolCallBuilder]] = []
        self._finish_reason: str | None = None
        self._done = False
        self._loop_cut: AssistantMessageDiagnostic | None = None
        self._usage: Usage | None = None
        self._parse_openrouter_metadata = parse_openrouter_metadata
        self._selected_openrouter_providers: set[str] = set()

    @property
    def cut_short(self) -> bool:
        """Whether the stream ended before the model finished, with no `[DONE]`
        and no finish reason, and before anything usable: with nothing but
        thinking, or with a tool call still being written. A server that drops
        a request (a local one making room for another, say) closes the stream
        so. Text with neither marker is taken as a finished answer, since some
        servers omit both. A finish reason that says the server gave up is a
        cut whatever came before it."""
        if self._finish_reason in INTERRUPTED_FINISH_REASONS:
            return True
        if self._done or self._finish_reason:
            return False
        return not self._content_parts or bool(self._tool_calls)

    @property
    def writing_tool_call(self) -> bool:
        return bool(self._tool_calls)

    def _tool_call_for(self, delta: Mapping[str, Any]) -> _ToolCallBuilder:
        """The call `delta` goes on with, or a new one.

        `index` says which, but some servers leave it out, send null, or number
        every call of a reply 0, so a delta that plainly opens another call
        gets one of its own."""
        try:
            index = int(delta["index"])
        except (KeyError, TypeError, ValueError):
            index = None
        call_id = delta.get("id")
        if index is not None:
            same = [builder for at, builder in self._tool_calls if at == index]
        else:
            builders = [builder for _, builder in self._tool_calls]
            same = [builder for builder in builders if call_id and builder.id == call_id]
            same = same or builders
            index = self._tool_calls[-1][0] if self._tool_calls else 0
        if same and not same[-1].ended_before(delta):
            return same[-1]
        builder = _ToolCallBuilder()
        self._tool_calls.append((index, builder))
        return builder

    def feed(self, event: str) -> tuple[list[ProviderEvent], bool]:
        if event == "[DONE]":
            self._done = True
            return [], True

        chunk = _loads_object(event)
        if chunk is None:
            self.fatal = True
            return [ProviderErrorEvent(message="Provider returned invalid JSON chunk")], True

        if chunk.get("error"):
            # An error sent in the stream, as some servers do once they have
            # started one: the server's own text, so a context overflow can be
            # recognised, and no retry of what it refused.
            self.fatal = True
            message = provider_error_detail_from_mapping(chunk) or "Provider stream error"
            return [ProviderErrorEvent(message=message, data={"event": chunk})], True

        if self._parse_openrouter_metadata:
            self._selected_openrouter_providers.update(
                _selected_openrouter_providers(chunk.get("openrouter_metadata"))
            )

        # The final usage chunk (from stream_options) carries usage at the top
        # level and often has empty choices.
        chunk_usage = chunk.get("usage")
        if isinstance(chunk_usage, Mapping):
            self._usage = _parse_chunk_usage(chunk_usage)

        # A gateway can fail after HTTP 200, even after streaming tool arguments.
        # Never finalize buffered calls from a failed response.
        choice = _first_choice(chunk)
        # (An error on the chunk itself is handled above, and a finish reason of
        # "error" with nothing said by `cut_short`, which may retry.)
        if choice is not None and choice.get("error"):
            self.fatal = True
            message = provider_error_detail_from_mapping(choice) or "Provider stream error"
            return [ProviderErrorEvent(message=message, data={"event": chunk})], True
        if choice is None:
            return [], False

        # Fallback: some providers (e.g. Moonshot) attach usage to the choice
        # instead of the chunk. Matches Pi's per-chunk `!chunk.usage` guard: the
        # fallback applies whenever this chunk lacks top-level usage.
        choice_usage = choice.get("usage")
        if not isinstance(chunk_usage, Mapping) and isinstance(choice_usage, Mapping):
            self._usage = _parse_chunk_usage(choice_usage)

        self._finish_reason = choice.get("finish_reason") or self._finish_reason
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            return [], False

        events: list[ProviderEvent] = []
        content = delta.get("content")
        if isinstance(content, str) and content:
            self.emitted_content = True
            self._content_parts.append(content)
            events.append(ProviderTextDeltaEvent(delta=content))

        thinking = _thinking_delta(delta)
        if thinking is not None:
            field_name, text = thinking
            self.emitted_thinking = True
            self._thinking_parts.append(text)
            self._thinking_signature = self._thinking_signature or field_name
            events.append(ProviderThinkingDeltaEvent(delta=text))

        for tool_call_delta in _tool_call_deltas(delta):
            self.emitted_content = True
            builder = self._tool_call_for(tool_call_delta)
            builder.add_delta(tool_call_delta)
            loop = builder.repeating() if self._cut_argument_loops else None
            if loop is not None:
                # Stop reading: the rest would repeat to the output limit. The
                # call ends cut off at the limit, and the loop answers it.
                self._finish_reason = "length"
                self._loop_cut = AssistantMessageDiagnostic(type=TOOL_CALL_LOOP_CUT, details=loop)
                return events, True

        return events, False

    def finalize(self) -> list[ProviderEvent]:
        in_order = sorted(self._tool_calls, key=lambda call: call[0])
        tool_calls = [builder.build() for _, builder in in_order]
        events: list[ProviderEvent] = [
            ProviderToolCallEvent(tool_call=tool_call) for tool_call in tool_calls
        ]
        content = assistant_content("".join(self._content_parts), tool_calls)
        if self._thinking_parts:
            content.insert(
                0,
                ThinkingContent(
                    thinking="".join(self._thinking_parts),
                    thinking_signature=self._thinking_signature,
                ),
            )
        events.append(
            ProviderResponseEndEvent(
                message=AssistantMessage(
                    content=content,
                    usage=self._usage or Usage(),
                    diagnostics=[self._loop_cut] if self._loop_cut is not None else None,
                    response_provider=(
                        next(iter(self._selected_openrouter_providers))
                        if len(self._selected_openrouter_providers) == 1
                        else None
                    ),
                ),
                finish_reason=self._finish_reason,
            )
        )
        return events


class _ResponsesStreamParser:
    """Parser for OpenAI `/v1/responses` SSE events."""

    def __init__(self) -> None:
        self.emitted_content = False
        self.emitted_thinking = False
        self.fatal = False
        self._content_parts: list[str] = []
        self._thinking_parts: list[str] = []
        self._reasoning_items: dict[str, dict[str, JSONValue]] = {}
        self._tool_call_builders: dict[str, _ResponsesToolCallBuilder] = {}
        self._status: str | None = None
        self._usage: Usage | None = None
        self._completed = False

    @property
    def cut_short(self) -> bool:
        """Whether the stream ended before its terminal event: a Responses
        stream always ends on response.completed or response.incomplete (a
        failure is fatal), so without one the model had not finished, whatever
        text had arrived."""
        return not self._completed

    @property
    def writing_tool_call(self) -> bool:
        return bool(self._tool_call_builders)

    def feed(self, event: str) -> tuple[list[ProviderEvent], bool]:
        # The Responses API has no [DONE] sentinel; it ends with a terminal
        # event (completed/incomplete/failed) handled below.
        if event == "[DONE]":
            return [], False

        chunk = _loads_object(event)
        if chunk is None:
            return [], False

        chunk_type = chunk.get("type")
        if not isinstance(chunk_type, str):
            return [], False

        if chunk_type in ("response.output_text.delta", "response.refusal.delta"):
            delta = chunk.get("delta")
            if isinstance(delta, str) and delta:
                self.emitted_content = True
                self._content_parts.append(delta)
                return [ProviderTextDeltaEvent(delta=delta)], False

        elif chunk_type in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            delta = chunk.get("delta")
            if isinstance(delta, str) and delta:
                self.emitted_thinking = True
                self._thinking_parts.append(delta)
                return [ProviderThinkingDeltaEvent(delta=delta)], False

        elif chunk_type == "response.reasoning_summary_part.done":
            if self._thinking_parts:
                separator = "\n\n"
                self._thinking_parts.append(separator)
                return [ProviderThinkingDeltaEvent(delta=separator)], False

        elif chunk_type == "response.output_item.added":
            item = chunk.get("item")
            _register_reasoning_item(self._reasoning_items, item)
            _register_responses_item(
                self._tool_call_builders,
                item,
                output_index=chunk.get("output_index"),
            )

        elif chunk_type == "response.function_call_arguments.delta":
            item_id = chunk.get("item_id")
            if isinstance(item_id, str):
                builder = self._tool_call_builders.setdefault(item_id, _ResponsesToolCallBuilder())
                builder.add_arguments_delta(chunk.get("delta"))
                self.emitted_content = True

        elif chunk_type == "response.function_call_arguments.done":
            item_id = chunk.get("item_id")
            if isinstance(item_id, str):
                builder = self._tool_call_builders.setdefault(item_id, _ResponsesToolCallBuilder())
                builder.set_final(arguments=chunk.get("arguments"))

        elif chunk_type == "response.output_item.done":
            item = chunk.get("item")
            _register_reasoning_item(self._reasoning_items, item)
            _finalize_responses_item(
                self._tool_call_builders,
                item,
                output_index=chunk.get("output_index"),
            )

        elif chunk_type in ("response.done", "response.completed", "response.incomplete"):
            self._completed = True
            self._status = _responses_finish_reason(chunk)
            self._usage = _usage_from_responses_event(chunk) or self._usage
            return [], True

        elif chunk_type == "response.failed":
            self.fatal = True
            return [_responses_failure_event(chunk)], True

        elif chunk_type == "error":
            self.fatal = True
            return [
                ProviderErrorEvent(message=_responses_error_message(chunk), data={"event": chunk})
            ], True

        return [], False

    def finalize(self) -> list[ProviderEvent]:
        tool_calls = [builder.build() for builder in _ordered_builders(self._tool_call_builders)]
        events: list[ProviderEvent] = [
            ProviderToolCallEvent(tool_call=tool_call) for tool_call in tool_calls
        ]
        finish_reason = _normalize_finish_reason(self._status, has_tool_calls=bool(tool_calls))
        content = assistant_content("".join(self._content_parts), tool_calls)
        if self._thinking_parts:
            content.insert(
                0,
                ThinkingContent(
                    thinking="".join(self._thinking_parts),
                    thinking_signature=(
                        dumps(next(iter(self._reasoning_items.values())))
                        if self._reasoning_items
                        else None
                    ),
                ),
            )
        events.append(
            ProviderResponseEndEvent(
                message=AssistantMessage(
                    content=content,
                    usage=self._usage or Usage(),
                ),
                finish_reason=finish_reason,
            )
        )
        return events


#: A tool call's streamed arguments count as looping once their last
#: ARGUMENT_LOOP_MIN_CHARS characters, and at least ARGUMENT_LOOP_REPEATS periods,
#: are one block repeated end to end. Left alone, such a call runs to the output
#: limit and is lost anyway. Real files do repeat (padding, fixture rows, a table
#: of identical lines), so the bar is set well above what a hand-written file
#: holds; the numbers are heuristics.
ARGUMENT_LOOP_MIN_CHARS = 16_000
ARGUMENT_LOOP_REPEATS = 16
#: The tail searched for earlier in the arguments to find a period, how many of
#: its nearest earlier places are tried, and how many characters arrive
#: between checks.
ARGUMENT_LOOP_PROBE = 32
ARGUMENT_LOOP_CANDIDATES = 8
ARGUMENT_LOOP_CHECK_EVERY = 512


def repeating_tail(text: str) -> dict[str, JSONValue] | None:
    """How `text` ends in one block repeated end to end, or None if it does not."""
    size = len(text)
    if size < ARGUMENT_LOOP_MIN_CHARS:
        return None
    probe = text[size - ARGUMENT_LOOP_PROBE :]
    floor = size - ARGUMENT_LOOP_PROBE - size // ARGUMENT_LOOP_REPEATS
    end = size - 1
    for _ in range(ARGUMENT_LOOP_CANDIDATES):
        start = text.rfind(probe, max(floor, 0), end)
        if start < 0:
            return None
        period = size - ARGUMENT_LOOP_PROBE - start
        span = max(period * ARGUMENT_LOOP_REPEATS, ARGUMENT_LOOP_MIN_CHARS)
        if span <= size and text[size - span + period :] == text[size - span : size - period]:
            return {"period": period, "chars": size, "block": text[size - period :][:200]}
        end = start + ARGUMENT_LOOP_PROBE - 1
    return None


class _ToolCallBuilder:
    def __init__(self) -> None:
        self.id = ""
        self.name = ""
        self.arguments_parts: list[str] = []
        self._chars = 0
        self._checked_at = 0

    def repeating(self) -> dict[str, JSONValue] | None:
        """How the arguments so far loop, checked every ARGUMENT_LOOP_CHECK_EVERY chars."""
        if self._chars - self._checked_at < ARGUMENT_LOOP_CHECK_EVERY:
            return None
        self._checked_at = self._chars
        return repeating_tail("".join(self.arguments_parts))

    def ended_before(self, delta: Mapping[str, Any]) -> bool:
        """Whether `delta` opens another call, this one being whole.

        A new id alone does not say so: some servers send a fresh one with
        every piece of the same call. It must name a tool too, after arguments
        that are complete, or for another tool if there are none yet."""
        call_id, function = delta.get("id"), delta.get("function")
        name = function.get("name") if isinstance(function, Mapping) else None
        if not name or not call_id or not self.id or call_id == self.id:
            return False
        last = next((part for part in reversed(self.arguments_parts) if part.strip()), None)
        if last is None:
            return bool(self.name) and name != self.name
        # Checked first, so arguments still under way are not parsed each time.
        return (
            last.rstrip().endswith("}") and _loads_object("".join(self.arguments_parts)) is not None
        )

    def add_delta(self, delta: Mapping[str, Any]) -> None:
        call_id = delta.get("id")
        if isinstance(call_id, str) and call_id:
            self.id = call_id

        function = delta.get("function")
        if not isinstance(function, Mapping):
            return

        name = function.get("name")
        if isinstance(name, str) and name:
            self.name = name

        arguments = function.get("arguments")
        if isinstance(arguments, str):
            self.arguments_parts.append(arguments)
            self._chars += len(arguments)

    def build(self) -> ToolCall:
        arguments_text = "".join(self.arguments_parts)
        arguments = _loads_object(arguments_text) if arguments_text else {}
        if arguments is None:
            arguments = {"_raw_arguments": arguments_text}

        return ToolCall(
            id=self.id or fallback_tool_call_id(),
            name=self.name,
            arguments=arguments,
        )


class _ResponsesToolCallBuilder:
    """Accumulates a streamed Responses-API ``function_call`` output item."""

    def __init__(
        self,
        *,
        call_id: str = "",
        name: str = "",
        output_index: int = 0,
    ) -> None:
        self.call_id = call_id
        self.name = name
        self.output_index = output_index
        self.arguments_parts: list[str] = []
        self.arguments_final: str | None = None

    def add_arguments_delta(self, delta: object) -> None:
        if isinstance(delta, str):
            self.arguments_parts.append(delta)

    def set_final(
        self,
        *,
        call_id: str | None = None,
        name: str | None = None,
        arguments: object = None,
        output_index: int | None = None,
    ) -> None:
        if call_id:
            self.call_id = call_id
        if name:
            self.name = name
        if isinstance(arguments, str) and arguments:
            self.arguments_final = arguments
        if output_index is not None:
            self.output_index = output_index

    def build(self) -> ToolCall:
        arguments_text = (
            self.arguments_final
            if self.arguments_final is not None
            else "".join(self.arguments_parts)
        )
        arguments = _loads_object(arguments_text) if arguments_text else {}
        if arguments is None:
            arguments = {"_raw_arguments": arguments_text}

        return ToolCall(
            id=self.call_id or fallback_tool_call_id(),
            name=self.name,
            arguments=arguments,
        )


def llama_slot_for_session(session_id: str | None, slot_count: int | None) -> int | None:
    """Return a stable llama.cpp ``id_slot`` for a session, or ``None`` when unset.

    llama-server keeps one cached prompt per slot. Hashing the session id keeps a
    session on the same slot for every request, so its prefix stays cached while
    other sessions use other slots (or, with one slot, at least ask for the one
    that holds this session's prefix). The hash is stable across processes, so a
    resumed session asks for the same slot it used before.
    """
    if not session_id or slot_count is None:
        return None
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % slot_count


def _build_chat_payload(
    *,
    model: str,
    system: str,
    messages: list[AgentMessage],
    tools: list[AgentTool],
    reasoning_effort: str | None = None,
    reasoning_effort_parameter: str = "reasoning_effort",
    thinking_format: str = "openai",
    compat: Mapping[str, JSONValue] | None = None,
    max_tokens: int | None = None,
    include_reasoning_effort_none: bool = False,
    omit_reasoning: bool = False,
    supports_images: bool = False,
    prompt_cache_key: str | None = None,
    cache_prompt: bool = False,
    id_slot: int | None = None,
) -> dict[str, JSONValue]:
    resolved_compat = dict(compat or {})
    supports_store = bool(resolved_compat.get("supportsStore", True))
    supports_usage = bool(resolved_compat.get("supportsUsageInStreaming", True))
    supports_reasoning_effort = bool(resolved_compat.get("supportsReasoningEffort", True))
    max_tokens_field = _string_compat(
        resolved_compat.get("maxTokensField"), default="max_completion_tokens"
    )
    payload: dict[str, JSONValue] = {
        "model": model,
        "stream": True,
        "messages": [
            _system_message(system),
            *_messages_to_openai_chat(
                messages,
                supports_images=supports_images,
                system_notes=resolved_compat.get("supportsSystemNotes") is True,
            ),
        ],
    }
    if resolved_compat.get("reasoningContentOnEveryReply") is True:
        _use_reasoning_content(
            payload["messages"], fill=omit_reasoning or reasoning_effort not in {None, "none"}
        )
    if prompt_cache_key is not None:
        payload["prompt_cache_key"] = prompt_cache_key
    if cache_prompt:
        payload["cache_prompt"] = True
    if id_slot is not None:
        payload["id_slot"] = id_slot
    if resolved_compat.get("supportsPromptProgress") is True:
        # llama.cpp streams a chunk per batch while it reads the prompt: a
        # long one read afresh is not taken for a stalled server (tau_ai.stall).
        payload["return_progress"] = True
    if supports_usage:
        payload["stream_options"] = {"include_usage": True}
    if supports_store:
        payload["store"] = False
    if max_tokens is not None:
        payload["max_tokens" if max_tokens_field == "max_tokens" else "max_completion_tokens"] = (
            max_tokens
        )
    openrouter_provider = resolved_compat.get("openrouterProvider")
    if isinstance(openrouter_provider, dict):
        payload["provider"] = openrouter_provider
    if not omit_reasoning:
        _apply_chat_reasoning(
            payload,
            reasoning_effort=(
                reasoning_effort if supports_reasoning_effort or thinking_format == "zai" else None
            ),
            reasoning_effort_parameter=reasoning_effort_parameter,
            thinking_format=thinking_format,
            include_reasoning_effort_none=include_reasoning_effort_none,
            supports_reasoning_effort=supports_reasoning_effort,
        )
    if tools:
        payload["tools"] = [_tool_to_openai(tool) for tool in tools]
        if resolved_compat.get("zaiToolStream") is True:
            payload["tool_stream"] = True
    return payload


def _apply_chat_reasoning(
    payload: dict[str, JSONValue],
    *,
    reasoning_effort: str | None,
    reasoning_effort_parameter: str,
    thinking_format: str,
    include_reasoning_effort_none: bool,
    supports_reasoning_effort: bool = True,
) -> None:
    reasoning_enabled = reasoning_effort is not None and reasoning_effort != "none"
    if thinking_format == "zai":
        # Z.AI's OpenAI-compatible API uses the provider-specific ``thinking``
        # object for every GLM model.  Only GLM-5.2+ accepts the separate
        # reasoning_effort field, so keep that decision model-specific via
        # supportsReasoningEffort instead of dropping the logical toggle.
        payload["thinking"] = {"type": "enabled" if reasoning_enabled else "disabled"}
        if supports_reasoning_effort and reasoning_enabled:
            payload["reasoning_effort"] = reasoning_effort
        return
    if thinking_format == "qwen":
        payload["enable_thinking"] = reasoning_enabled
        return
    if thinking_format == "qwen-chat-template":
        payload["chat_template_kwargs"] = {
            "enable_thinking": reasoning_enabled,
            "preserve_thinking": True,
        }
        return
    if thinking_format == "deepseek":
        payload["thinking"] = {"type": "enabled" if reasoning_enabled else "disabled"}
        if reasoning_enabled:
            payload["reasoning_effort"] = reasoning_effort
        return
    if thinking_format == "openrouter" or reasoning_effort_parameter == "reasoning.effort":
        if reasoning_enabled:
            payload["reasoning"] = {"effort": reasoning_effort}
        elif include_reasoning_effort_none:
            payload["reasoning"] = {"effort": "none"}
        return
    if thinking_format == "together":
        payload["reasoning"] = {"enabled": reasoning_enabled}
        if reasoning_enabled:
            payload["reasoning_effort"] = reasoning_effort
        return
    if reasoning_enabled or include_reasoning_effort_none:
        payload["reasoning_effort"] = reasoning_effort or "none"


def _string_compat(value: object, *, default: str) -> str:
    return value if isinstance(value, str) and value else default


def _build_responses_payload(
    *,
    model: str,
    system: str,
    messages: list[AgentMessage],
    tools: list[AgentTool],
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    supports_images: bool = False,
    prompt_cache_key: str | None = None,
) -> dict[str, JSONValue]:
    payload: dict[str, JSONValue] = {
        "model": model,
        "stream": True,
        # Stay stateless: the full transcript is resent every turn, so there is
        # no need for server-side retention. ``store: false`` also keeps the
        # path usable for zero-data-retention orgs, which reject ``store: true``.
        "store": False,
        "instructions": system,
        "input": _messages_to_responses_input(messages, supports_images=supports_images),
    }
    if prompt_cache_key is not None:
        payload["prompt_cache_key"] = prompt_cache_key
    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens
    effort = _normalize_responses_effort(reasoning_effort)
    if effort is not None:
        # ``summary: auto`` streams ``response.reasoning_summary_text.delta``
        # events so the agent's thinking is visible, mirroring the reasoning
        # deltas surfaced on the chat-completions path.
        payload["reasoning"] = {"effort": effort, "summary": "auto"}
    if tools:
        payload["tools"] = [_tool_to_responses(tool) for tool in tools]
    return payload


def _normalize_responses_effort(reasoning_effort: str | None) -> str | None:
    """Map an internal reasoning level to a Responses-API effort, or drop it."""
    if reasoning_effort is None:
        return None
    normalized = reasoning_effort.strip().lower()
    if normalized in ("", "none"):
        return None
    return normalized


def _messages_to_responses_input(
    messages: list[AgentMessage], *, supports_images: bool = False
) -> list[JSONValue]:
    items: list[JSONValue] = []
    for message in messages:
        if isinstance(message, CustomMessage) and not message.content:
            continue
        # A harness instruction, such as a system note, goes as user input.
        if isinstance(message, (UserMessage, CustomMessage)):
            text, images = text_and_images(
                message.content,
                supports_images=supports_images,
                image_placeholder=NON_VISION_USER_IMAGE_PLACEHOLDER,
            )
            if images:
                content: list[JSONValue] = []
                if text:
                    content.append({"type": "input_text", "text": text})
                content.extend(_openai_input_image(image) for image in images)
                items.append({"role": "user", "content": content})
            else:
                items.append({"role": "user", "content": text})
        elif isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ThinkingContent) and block.thinking_signature:
                    try:
                        reasoning_item = loads(block.thinking_signature)
                    except (TypeError, ValueError):
                        reasoning_item = None
                    if isinstance(reasoning_item, dict):
                        items.append(reasoning_item)
            if message.text:
                items.append({"role": "assistant", "content": message.text})
            for tool_call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": portable_tool_call_id(tool_call.id),
                        "name": tool_call.name,
                        "arguments": dumps(tool_call.arguments),
                    }
                )
        elif isinstance(message, ToolResultMessage):
            text, images = text_and_images(
                message.content,
                supports_images=supports_images,
                image_placeholder=NON_VISION_TOOL_IMAGE_PLACEHOLDER,
            )
            output: JSONValue
            if images:
                output_parts: list[JSONValue] = []
                if text:
                    output_parts.append({"type": "input_text", "text": text})
                output_parts.extend(_openai_input_image(image) for image in images)
                output = output_parts
            else:
                output = text or "(no tool output)"
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": portable_tool_call_id(message.tool_call_id),
                    "output": output,
                }
            )
    return items


def _openai_input_image(image: ImageContent) -> dict[str, JSONValue]:
    return {
        "type": "input_image",
        "detail": "auto",
        "image_url": f"data:{image.mime_type};base64,{image.data}",
    }


def _tool_to_responses(tool: AgentTool) -> dict[str, JSONValue]:
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": dict(tool.input_schema),
    }


def _register_reasoning_item(
    items: dict[str, dict[str, JSONValue]],
    item: object,
) -> None:
    if not isinstance(item, Mapping) or item.get("type") != "reasoning":
        return
    item_id = item.get("id")
    if isinstance(item_id, str):
        items[item_id] = dict(item)


def _register_responses_item(
    builders: dict[str, _ResponsesToolCallBuilder],
    item: object,
    *,
    output_index: object,
) -> None:
    if not isinstance(item, Mapping) or item.get("type") != "function_call":
        return
    item_id = item.get("id")
    if not isinstance(item_id, str):
        return
    raw_arguments = item.get("arguments")
    builder = builders.setdefault(item_id, _ResponsesToolCallBuilder())
    builder.set_final(
        call_id=_str_or_none(item.get("call_id")),
        name=_str_or_none(item.get("name")),
        arguments=raw_arguments if isinstance(raw_arguments, str) and raw_arguments else None,
        output_index=_int_or_none(output_index),
    )


def _finalize_responses_item(
    builders: dict[str, _ResponsesToolCallBuilder],
    item: object,
    *,
    output_index: object,
) -> None:
    if not isinstance(item, Mapping) or item.get("type") != "function_call":
        return
    item_id = item.get("id")
    if not isinstance(item_id, str):
        return
    builder = builders.setdefault(item_id, _ResponsesToolCallBuilder())
    builder.set_final(
        call_id=_str_or_none(item.get("call_id")),
        name=_str_or_none(item.get("name")),
        arguments=item.get("arguments"),
        output_index=_int_or_none(output_index),
    )


def _ordered_builders(
    builders: dict[str, _ResponsesToolCallBuilder],
) -> list[_ResponsesToolCallBuilder]:
    return [
        builder for _, builder in sorted(builders.items(), key=lambda pair: pair[1].output_index)
    ]


def _responses_finish_reason(chunk: Mapping[str, Any]) -> str | None:
    response = chunk.get("response")
    if isinstance(response, Mapping):
        return responses_status(response)
    return None


def _normalize_finish_reason(status: str | None, *, has_tool_calls: bool) -> str:
    """Map a Responses-API status to chat-completions-style finish reasons."""
    if status == "incomplete":
        return "length"
    if has_tool_calls:
        return "tool_calls"
    if status == FILTERED_INCOMPLETE:
        return FILTERED_INCOMPLETE
    return "stop"


def _responses_failure_event(chunk: Mapping[str, Any]) -> ProviderErrorEvent:
    message = "Provider response failed"
    response = chunk.get("response")
    if isinstance(response, Mapping):
        error = response.get("error")
        if isinstance(error, Mapping):
            error_message = error.get("message")
            if isinstance(error_message, str) and error_message:
                message = error_message
    return ProviderErrorEvent(message=message, data={"event": dict(chunk)})


def _responses_error_message(chunk: Mapping[str, Any]) -> str:
    message = chunk.get("message")
    if isinstance(message, str) and message:
        return message
    error = chunk.get("error")
    if isinstance(error, Mapping):
        nested = error.get("message")
        if isinstance(nested, str) and nested:
            return nested
    return "Provider stream error"


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _system_message(system: str) -> dict[str, JSONValue]:
    return {"role": "system", "content": system}


def _messages_to_openai_chat(
    messages: list[AgentMessage], *, supports_images: bool, system_notes: bool = False
) -> list[dict[str, JSONValue]]:
    """The chat-completions messages for `messages`.

    A system note takes the system role where it falls when `system_notes` is
    set, and is user text otherwise: not every template or gateway accepts a
    system message after the first.
    """
    converted: list[dict[str, JSONValue]] = []
    pending_tool_images: list[ImageContent] = []
    for message in messages:
        if pending_tool_images and not isinstance(message, ToolResultMessage):
            converted.append(_openai_tool_image_message(pending_tool_images))
            pending_tool_images = []
        if isinstance(message, UserMessage):
            text, images = text_and_images(
                message.content,
                supports_images=supports_images,
                image_placeholder=NON_VISION_USER_IMAGE_PLACEHOLDER,
            )
            if images:
                content: list[JSONValue] = []
                if text:
                    content.append({"type": "text", "text": text})
                content.extend(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image.mime_type};base64,{image.data}"},
                    }
                    for image in images
                )
                converted.append({"role": "user", "content": content})
            else:
                converted.append({"role": "user", "content": text})
            continue
        if isinstance(message, ToolResultMessage):
            text, images = text_and_images(
                message.content,
                supports_images=supports_images,
                image_placeholder=NON_VISION_TOOL_IMAGE_PLACEHOLDER,
            )
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": portable_tool_call_id(message.tool_call_id),
                    "name": message.tool_name,
                    "content": text or ("(see attached image)" if images else "(no tool output)"),
                }
            )
            pending_tool_images.extend(images)
            continue
        converted.append(_message_to_openai(message, system_notes=system_notes))
    if pending_tool_images:
        converted.append(_openai_tool_image_message(pending_tool_images))
    return converted


def _use_reasoning_content(messages: JSONValue, *, fill: bool) -> None:
    """Put each reply's reasoning under `reasoning_content`, the one name
    DeepSeek's API reads, whatever server it came from. With `fill`, a reply
    that has none gets an empty one, since the API asks for the field on all."""
    assert isinstance(messages, list)
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for name in ("reasoning", "thinking"):
            if name in message:
                message["reasoning_content"] = message.pop(name)
        if fill:
            message.setdefault("reasoning_content", "")


def _openai_tool_image_message(images: list[ImageContent]) -> dict[str, JSONValue]:
    content: list[JSONValue] = [{"type": "text", "text": "Attached image(s) from tool result:"}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": f"data:{image.mime_type};base64,{image.data}"},
        }
        for image in images
    )
    return {"role": "user", "content": content}


def _message_to_openai(
    message: AgentMessage, *, system_notes: bool = False
) -> dict[str, JSONValue]:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.text}

    if system_notes and isinstance(message, CustomMessage) and message.custom_type == SYSTEM_NOTE:
        return _system_message(message.text)

    if isinstance(message, AssistantMessage):
        item: dict[str, JSONValue] = {"role": "assistant", "content": message.text}
        thinking = [block for block in message.content if isinstance(block, ThinkingContent)]
        if thinking:
            signature = thinking[0].thinking_signature or "reasoning_content"
            if signature in {"reasoning_content", "reasoning", "thinking"}:
                item[signature] = "".join(block.thinking for block in thinking)
        if message.tool_calls:
            item["tool_calls"] = [
                _tool_call_to_openai(tool_call) for tool_call in message.tool_calls
            ]
        return item

    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": portable_tool_call_id(message.tool_call_id),
            "name": message.tool_name,
            "content": message.text,
        }
    return _message_to_openai(message_to_user(message))


def _tool_to_openai(tool: AgentTool) -> dict[str, JSONValue]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.input_schema),
        },
    }


def _tool_call_to_openai(tool_call: ToolCall) -> dict[str, JSONValue]:
    return {
        "id": portable_tool_call_id(tool_call.id),
        "type": "function",
        "function": {
            "name": tool_call.name,
            "arguments": dumps(tool_call.arguments),
        },
    }


async def _response_lines(response: httpx2.Response) -> AsyncGenerator[str]:
    """Every line the server sends, so a keep-alive comment counts as activity."""
    async for line in response.aiter_lines(max_line_length=PROVIDER_LINE_LIMIT):
        yield line


async def _sse_events(
    lines: AsyncGenerator[str], signal: CancellationToken | None
) -> AsyncGenerator[str]:
    """The data payloads among `lines`; keep-alive and comment lines are not
    events. Ends early once `signal` is cancelled."""
    async with aclosing(lines):
        async for line in lines:
            if signal is not None and signal.is_cancelled():
                return
            event = _parse_sse_line(line)
            if event is not None:
                yield event


def _parse_sse_line(line: str) -> str | None:
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    data = line.removeprefix("data:").strip()
    return data or None


def _loads_object(value: str) -> dict[str, JSONValue] | None:
    try:
        loaded = loads(value)
    except (ValueError, RecursionError):
        return None
    if isinstance(loaded, dict):
        return loaded
    return None


def _first_choice(chunk: Mapping[str, Any]) -> Mapping[str, Any] | None:
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, Mapping):
        return None
    return choice


def _int_or_zero(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_chunk_usage(raw: Mapping[str, Any]) -> Usage:
    """Parse an OpenAI-compatible ``usage`` payload into a Usage.

    Ports Pi's openai-completions.ts parseChunkUsage: ``cached_tokens`` are
    cache reads, writes are subtracted from the prompt to leave the fresh input,
    and ``completion_tokens`` already includes reasoning tokens. Cost is left
    unset (None) because Tau has no per-model pricing table.
    """
    prompt_tokens = _int_or_zero(raw.get("prompt_tokens"))
    prompt_details = raw.get("prompt_tokens_details")
    cached_tokens: int | None = None
    cache_write = 0
    if isinstance(prompt_details, Mapping):
        cached_tokens = _int_or_none(prompt_details.get("cached_tokens"))
        cache_write = _int_or_zero(prompt_details.get("cache_write_tokens"))
    # Nullish fallback, matching Pi's `cached_tokens ?? prompt_cache_hit_tokens
    # ?? 0` (DeepSeek reports cache hits in prompt_cache_hit_tokens): a reported
    # 0 does not fall through.
    if cached_tokens is None:
        cached_tokens = _int_or_none(raw.get("prompt_cache_hit_tokens"))
    cache_read = cached_tokens or 0
    fresh_input = max(0, prompt_tokens - cache_read - cache_write)
    output = _int_or_zero(raw.get("completion_tokens"))
    reasoning = None
    completion_details = raw.get("completion_tokens_details")
    if isinstance(completion_details, Mapping):
        reasoning = _int_or_zero(completion_details.get("reasoning_tokens"))
    return Usage(
        input=fresh_input,
        output=output,
        cache_read=cache_read,
        cache_write=cache_write,
        reasoning=reasoning,
        total_tokens=fresh_input + output + cache_read + cache_write,
    )


def _usage_from_responses_event(chunk: Mapping[str, Any]) -> Usage | None:
    """Parse billed usage from a `/v1/responses` terminal event.

    Mirrors the Codex adapter's ``_usage_from_response``: cache reads and
    writes are subtracted from ``input_tokens`` to leave fresh input. Cost is
    left unset because Tau has no per-model pricing table.
    """
    response = chunk.get("response")
    if not isinstance(response, Mapping):
        return None
    raw = response.get("usage")
    if not isinstance(raw, Mapping):
        return None
    input_details = raw.get("input_tokens_details")
    cache_read = (
        _int_or_zero(input_details.get("cached_tokens"))
        if isinstance(input_details, Mapping)
        else 0
    )
    cache_write = (
        _int_or_zero(input_details.get("cache_write_tokens"))
        if isinstance(input_details, Mapping)
        else 0
    )
    output_details = raw.get("output_tokens_details")
    # Leave reasoning None (not 0) when the provider reports no breakdown,
    # honoring the "None = not reported" contract on Usage.
    reasoning = (
        _int_or_zero(output_details.get("reasoning_tokens"))
        if isinstance(output_details, Mapping)
        else None
    )
    return Usage(
        input=max(0, _int_or_zero(raw.get("input_tokens")) - cache_read - cache_write),
        output=_int_or_zero(raw.get("output_tokens")),
        cache_read=cache_read,
        cache_write=cache_write,
        reasoning=reasoning,
        total_tokens=_int_or_zero(raw.get("total_tokens")),
    )


def _tool_call_deltas(delta: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    tool_calls = delta.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    return [tool_call for tool_call in tool_calls if isinstance(tool_call, Mapping)]


def _thinking_delta(delta: Mapping[str, Any]) -> tuple[str, str] | None:
    for field_name in ("reasoning_content", "reasoning", "thinking"):
        value = delta.get(field_name)
        if isinstance(value, str) and value:
            return field_name, value
    return None


def _is_transient_status(status_code: int) -> bool:
    return status_code in {408, 409, 425, 429} or status_code >= 500
