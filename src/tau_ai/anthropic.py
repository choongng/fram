"""Anthropic Messages API provider."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from json import loads
from typing import Any, cast

import httpx2

from tau_agent.cache_hints import conversation_long_lived
from tau_agent.messages import (
    AgentMessage,
    AssistantMessage,
    ImageContent,
    TextContent,
    ThinkingContent,
    ToolResultMessage,
    Usage,
    UserMessage,
    assistant_content,
    current_timestamp_ms,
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
from tau_ai.env import (
    CACHE_RETENTION_LONG,
    CACHE_RETENTION_NONE,
    CACHE_RETENTION_SHORT,
    AnthropicConfig,
    CacheRetention,
)
from tau_ai.events import AssistantMessageEvent
from tau_ai.http import PROVIDER_LINE_LIMIT, create_async_client, is_json_response
from tau_ai.http_errors import provider_http_error_detail, provider_http_error_message
from tau_ai.provider import CancellationToken
from tau_ai.retry import (
    RETRYABLE_TRANSPORT_ERRORS,
    STREAM_CUT_IN_ANSWER,
    STREAM_CUT_IN_TOOL_CALL,
    STREAM_CUT_SHORT,
    provider_retry_event,
    retry_delay_seconds,
    wait_for_retry,
)
from tau_ai.stream import canonicalize_provider_stream
from tau_ai.tool_call_ids import fallback_tool_call_id, portable_tool_call_id

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 4096
CACHE_TTL_LONG = "1h"
CACHE_TTL_DEFAULT = "5m"
#: How long a default (5-minute) cache entry lives after the request that last
#: read or wrote it started. A conversation idle longer than this has lost it.
SHORT_CACHE_LIFETIME_MS = 5 * 60 * 1000

# Anthropic rejects a request carrying more than four cache breakpoints, so the
# budget is spent where it buys the most: the tool schemas, the system prompt, and
# the two most recent request tails. See _apply_message_cache_breakpoints.
MAX_CACHE_BREAKPOINTS = 4
SYSTEM_CACHE_BREAKPOINTS = 1
TOOLS_CACHE_BREAKPOINTS = 1
MESSAGE_CACHE_BREAKPOINTS = (
    MAX_CACHE_BREAKPOINTS - SYSTEM_CACHE_BREAKPOINTS - TOOLS_CACHE_BREAKPOINTS
)

# Block types that may carry cache_control.
CACHEABLE_BLOCK_TYPES = frozenset({"text", "image", "tool_result"})


class AnthropicProvider:
    """Provider adapter for Anthropic's streaming Messages API."""

    def __init__(
        self,
        config: AnthropicConfig,
        *,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._owns_client = client is None
        # Set once Anthropic rejects a replayed thinking block, so the rest of
        # that tool loop sends no thinking. Cleared at the next user message,
        # where pruning already drops every older signature.
        self._thinking_replay_disabled = False

    async def aclose(self) -> None:
        """Close the underlying HTTP client if this provider created it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        session_id: str | None = None,
        long_lived: bool | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        """Stream one response as Pi-compatible assistant message events.

        ``long_lived`` says the conversation is a long-lived one (an interactive
        main session), so the cache breakpoints ask for the 1-hour TTL instead of
        the default five minutes. ``None`` reads the agent loop's hint
        (:func:`tau_agent.cache_hints.conversation_long_lived`).
        """
        del session_id
        if long_lived is None:
            long_lived = conversation_long_lived()
        raw = self._stream_provider_events(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            signal=signal,
            long_lived=long_lived,
        )
        return canonicalize_provider_stream(
            raw, api="anthropic-messages", provider="anthropic", model=model
        )

    async def refresh_prompt_cache(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        cache_ttl: str,
    ) -> Usage | None:
        """Resend a request so it reads its cached prefix, and stop there.

        The payload is the one :meth:`stream_response` sent for the same
        arguments when its breakpoints asked for ``cache_ttl`` (the reply's
        ``usage.cache_ttl``), so it reads the cache entries that request wrote,
        which restarts their lifetime. The TTL is taken as given rather than
        worked out again, since the rule that picked it depends on the time.
        The connection is closed at ``message_start``, which carries the usage,
        so the reply costs a token or two of output. Not retried: None when the
        request fails, and the cache is then left to lapse. None, unsent, when
        this provider caches nothing.

        Thinking is replayed as the provider's state now says. When another
        request on this provider has changed that since, the payload differs:
        the refresh fails or writes part of the prefix anew, and the cache is
        not kept whole.
        """
        if self._config.cache_retention == CACHE_RETENTION_NONE:
            return None
        try:
            url, headers = await self._endpoint(messages)
            payload = self._payload(
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                cache_ttl=cache_ttl,
                thinking_disabled=self._thinking_replay_disabled,
            )
            async with self._get_client().stream(
                "POST", url, json=payload, headers=headers
            ) as response:
                if response.status_code >= 400:
                    return None
                async for line in response.aiter_lines(max_line_length=PROVIDER_LINE_LIMIT):
                    event = _parse_sse_line(line)
                    if event is None:
                        continue
                    chunk = _loads_object(event)
                    if chunk is None or chunk.get("type") == "error":
                        return None
                    if chunk.get("type") == "message_start":
                        message = chunk.get("message")
                        if not isinstance(message, Mapping) or not isinstance(
                            message.get("usage"), Mapping
                        ):
                            return None
                        usage = _usage_from_message_start(message.get("usage"))
                        usage.cache_ttl = cache_ttl
                        return usage
        except Exception:  # noqa: BLE001 - a failed refresh only lets the cache lapse
            return None
        return None

    async def _endpoint(self, messages: list[AgentMessage]) -> tuple[str, dict[str, str]]:
        """Return the messages URL and the headers of one request."""
        api_key = self._config.api_key
        base_url = self._config.base_url
        auth_headers: dict[str, str] = {}
        if self._config.credential_resolver is not None:
            auth = await self._config.credential_resolver()
            api_key = auth.api_key
            if auth.base_url is not None:
                base_url = auth.base_url.rstrip("/")
                if not base_url.endswith("/v1"):
                    base_url = f"{base_url}/v1"
            auth_headers.update(auth.headers or {})
        headers = {
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            **(dict(self._config.headers or {})),
            **auth_headers,
        }
        if (
            self._config.provider_name == "github-copilot"
            and self._config.supports_images
            and messages_have_images(messages)
        ):
            headers["Copilot-Vision-Request"] = "true"
        if self._config.bearer_auth:
            headers.setdefault("Authorization", f"Bearer {api_key}")
        else:
            headers["x-api-key"] = api_key
        return f"{base_url.rstrip('/')}/messages", headers

    def _payload(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        cache_ttl: str | None,
        thinking_disabled: bool,
    ) -> dict[str, JSONValue]:
        return _build_messages_payload(
            model=model,
            system=system,
            oauth_system_prompt=self._config.oauth_system_prompt,
            messages=messages,
            tools=tools,
            max_tokens=self._config.max_tokens,
            thinking_budget_tokens=self._config.thinking_budget_tokens,
            thinking_effort=self._config.thinking_effort,
            thinking_mode=self._config.thinking_mode,
            supports_images=self._config.supports_images,
            cache_retention=self._config.cache_retention,
            cache_control_on_tools=self._config.cache_control_on_tools,
            thinking_disabled=thinking_disabled,
            cache_ttl=cache_ttl,
        )

    def _stream_provider_events(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
        long_lived: bool = False,
    ) -> AsyncIterator[ProviderEvent]:
        """Stream one Anthropic response as provider-neutral events."""
        cache_ttl = _cache_ttl(
            self._config.cache_retention,
            long_lived=long_lived,
            supports_long=self._config.supports_long_cache_retention,
            messages=messages,
            now_ms=current_timestamp_ms(),
            model=model,
        )

        if messages and isinstance(messages[-1], UserMessage):
            self._thinking_replay_disabled = False

        async def iterator() -> AsyncIterator[ProviderEvent]:
            client = self._get_client()
            url, headers = await self._endpoint(messages)
            payload = self._payload(
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                cache_ttl=cache_ttl,
                thinking_disabled=self._thinking_replay_disabled,
            )

            attempt = 0
            thought_drops = 0
            while True:
                # An answer already sent (text or a tool call) is never asked for
                # again; thinking alone is, once, as for a stream cut short.
                emitted_content = False
                emitted_thinking = False
                try:
                    async with client.stream(
                        "POST", url, json=payload, headers=headers
                    ) as response:
                        if response.status_code >= 400:
                            body = await response.aread()
                            body_text = body.decode(errors="replace")
                            if (
                                not self._thinking_replay_disabled
                                and _is_thinking_signature_rejection(
                                    status_code=response.status_code,
                                    body_text=body_text,
                                )
                            ):
                                # Anthropic no longer recognises a replayed
                                # thinking signature (the bound prefix changed:
                                # compaction, injected context, resume, branch).
                                # Rebuild once without thinking and latch, so
                                # the session continues and later requests do
                                # not repeat the rejection.
                                self._thinking_replay_disabled = True
                                payload = self._payload(
                                    model=model,
                                    system=system,
                                    messages=messages,
                                    tools=tools,
                                    cache_ttl=cache_ttl,
                                    thinking_disabled=True,
                                )
                                continue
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
                            yield ProviderErrorEvent(
                                message=provider_http_error_message(
                                    provider_name=self._config.provider_name,
                                    status_code=response.status_code,
                                    body=body_text,
                                    model=model,
                                ),
                                data={
                                    "status_code": response.status_code,
                                    "body": body_text,
                                    "attempts": attempt + 1,
                                },
                            )
                            return

                        if is_json_response(response):
                            # A gateway answering plain JSON sends no events;
                            # read as a stream it would look cut short and be
                            # retried, losing what it said.
                            body_text = (await response.aread()).decode(errors="replace")
                            yield ProviderErrorEvent(
                                message=(
                                    f"{self._config.provider_name} answered with JSON, "
                                    f"not an event stream: {provider_http_error_detail(body_text)}"
                                ),
                                data={"body": body_text, "attempts": attempt + 1},
                            )
                            return

                        yield ProviderResponseStartEvent(model=model)
                        stream_error: dict[str, JSONValue] | None = None
                        content_parts: list[str] = []
                        thinking_blocks: dict[int, _AnthropicThinkingBuilder] = {}
                        tool_builders: dict[int, _AnthropicToolBuilder] = {}
                        finish_reason: str | None = None
                        stopped = False
                        done = False
                        usage: Usage | None = None

                        async for line in response.aiter_lines(max_line_length=PROVIDER_LINE_LIMIT):
                            if signal is not None and signal.is_cancelled():
                                return

                            if _is_done_line(line):
                                # A gateway's end of stream, in place of message_stop:
                                # the end of an answer that is whole (see below).
                                done = True
                                break
                            event = _parse_sse_line(line)
                            if event is None:
                                continue
                            chunk = _loads_object(event)
                            if chunk is None:
                                yield ProviderErrorEvent(
                                    message="Provider returned invalid JSON chunk"
                                )
                                return

                            event_type = chunk.get("type")
                            if event_type == "message_start":
                                message = chunk.get("message")
                                if isinstance(message, Mapping):
                                    usage = _usage_from_message_start(message.get("usage"))
                            elif event_type == "content_block_start":
                                block = chunk.get("content_block")
                                if isinstance(block, Mapping) and block.get("type") == (
                                    "redacted_thinking"
                                ):
                                    # Redacted thinking is encrypted and must be sent back
                                    # unchanged, so keep its opaque data for replay.
                                    index = int(chunk.get("index", 0))
                                    thinking_blocks[index] = _AnthropicThinkingBuilder(
                                        signature=_string_or_empty(block.get("data")),
                                        redacted=True,
                                    )
                                    emitted_thinking = True
                                    yield ProviderThinkingDeltaEvent(delta="", new_block=True)
                                elif isinstance(block, Mapping) and block.get("type") == "thinking":
                                    # Open the block now, not at its first text: one
                                    # that brings only a signature still needs a block
                                    # of its own, or later signatures land one off.
                                    index = int(chunk.get("index", 0))
                                    thinking_blocks.setdefault(index, _AnthropicThinkingBuilder())
                                    emitted_thinking = True
                                    yield ProviderThinkingDeltaEvent(delta="", new_block=True)
                                elif isinstance(block, Mapping) and block.get("type") == "tool_use":
                                    index = int(chunk.get("index", 0))
                                    builder = tool_builders.setdefault(
                                        index, _AnthropicToolBuilder()
                                    )
                                    builder.id = _string_or_empty(block.get("id"))
                                    builder.name = _string_or_empty(block.get("name"))
                                    emitted_content = True
                            elif event_type == "content_block_delta":
                                delta = chunk.get("delta")
                                if not isinstance(delta, Mapping):
                                    continue
                                delta_type = delta.get("type")
                                if delta_type == "text_delta":
                                    text = _string_or_empty(delta.get("text"))
                                    if text:
                                        emitted_content = True
                                        content_parts.append(text)
                                        yield ProviderTextDeltaEvent(delta=text)
                                elif delta_type == "thinking_delta":
                                    thinking = _string_or_empty(delta.get("thinking"))
                                    if thinking:
                                        emitted_thinking = True
                                        index = int(chunk.get("index", 0))
                                        new_block = index not in thinking_blocks
                                        thinking_blocks.setdefault(
                                            index, _AnthropicThinkingBuilder()
                                        ).parts.append(thinking)
                                        yield ProviderThinkingDeltaEvent(
                                            delta=thinking, new_block=new_block
                                        )
                                elif delta_type == "signature_delta":
                                    signature = _string_or_empty(delta.get("signature"))
                                    if signature:
                                        emitted_thinking = True
                                        index = int(chunk.get("index", 0))
                                        thinking_builder = thinking_blocks.setdefault(
                                            index, _AnthropicThinkingBuilder()
                                        )
                                        thinking_builder.signature = (
                                            f"{thinking_builder.signature or ''}{signature}"
                                        )
                                elif delta_type == "input_json_delta":
                                    index = int(chunk.get("index", 0))
                                    builder = tool_builders.setdefault(
                                        index, _AnthropicToolBuilder()
                                    )
                                    builder.arguments_parts.append(
                                        _string_or_empty(delta.get("partial_json"))
                                    )
                                    emitted_content = True
                            elif event_type == "message_delta":
                                delta = chunk.get("delta")
                                if isinstance(delta, Mapping):
                                    finish_reason = (
                                        _string_or_empty(delta.get("stop_reason")) or finish_reason
                                    )
                                usage = _apply_message_delta_usage(usage, chunk.get("usage"))
                            elif event_type == "message_stop":
                                stopped = True
                            elif event_type == "error":
                                error_type, message = _anthropic_stream_error_details(chunk)
                                if (
                                    not emitted_content
                                    and (not emitted_thinking or thought_drops < 1)
                                    and self._should_retry(attempt)
                                    and _retryable_anthropic_stream_error(error_type)
                                ):
                                    thought_drops += int(emitted_thinking)
                                    stream_error = chunk
                                    break
                                yield ProviderErrorEvent(
                                    message=message,
                                    data={"event": chunk, "attempts": attempt + 1},
                                )
                                return

                        if stream_error is not None:
                            error_type, _message = _anthropic_stream_error_details(stream_error)
                            delay = retry_delay_seconds(
                                attempt,
                                max_delay_seconds=self._config.max_retry_delay_seconds,
                            )
                            yield provider_retry_event(
                                attempt=attempt,
                                max_retries=self._config.max_retries,
                                delay_seconds=delay,
                                reason=("thinking, then " if emitted_thinking else "")
                                + f"stream error ({error_type or 'unknown'})",
                                data={"event": stream_error},
                            )
                            attempt += 1
                            if not await wait_for_retry(delay, signal=signal):
                                return
                            continue

                        if (
                            finish_reason is None
                            and not stopped
                            and not (done and _answer_is_whole(content_parts, tool_builders))
                        ):
                            # The stream ended before the model finished. Text or
                            # a tool call already sent is not asked for again, and
                            # a partial call must not run: an error keeping what
                            # arrived. Nothing, or only thinking, is asked again.
                            if content_parts or tool_builders:
                                yield ProviderErrorEvent(
                                    message=(
                                        STREAM_CUT_IN_TOOL_CALL
                                        if tool_builders
                                        else STREAM_CUT_IN_ANSWER
                                    ),
                                    data={"attempts": attempt + 1},
                                )
                                return
                            if self._should_retry(attempt) and (
                                not thinking_blocks or thought_drops < 1
                            ):
                                thought_drops += int(bool(thinking_blocks))
                                delay = retry_delay_seconds(
                                    attempt,
                                    max_delay_seconds=self._config.max_retry_delay_seconds,
                                )
                                yield provider_retry_event(
                                    attempt=attempt,
                                    max_retries=self._config.max_retries,
                                    delay_seconds=delay,
                                    reason=("thinking, then " if thinking_blocks else "")
                                    + STREAM_CUT_SHORT,
                                )
                                attempt += 1
                                if not await wait_for_retry(delay, signal=signal):
                                    return
                                continue
                            yield ProviderErrorEvent(
                                message=STREAM_CUT_SHORT,
                                data={"attempts": attempt + 1},
                            )
                            return

                        tool_calls = [
                            builder.build() for _, builder in sorted(tool_builders.items())
                        ]
                        for tool_call in tool_calls:
                            yield ProviderToolCallEvent(tool_call=tool_call)

                        content = assistant_content("".join(content_parts), tool_calls)
                        content[:0] = [
                            builder.build() for _index, builder in sorted(thinking_blocks.items())
                        ]
                        usage = usage or Usage()
                        usage.cache_ttl = cache_ttl
                        yield ProviderResponseEndEvent(
                            message=AssistantMessage(
                                content=content,
                                usage=usage,
                            ),
                            finish_reason=finish_reason,
                        )
                        return
                except RETRYABLE_TRANSPORT_ERRORS as exc:
                    if (
                        not emitted_content
                        and (not emitted_thinking or thought_drops < 1)
                        and self._should_retry(attempt)
                    ):
                        thought_drops += int(emitted_thinking)
                        delay = retry_delay_seconds(
                            attempt,
                            max_delay_seconds=self._config.max_retry_delay_seconds,
                        )
                        yield provider_retry_event(
                            attempt=attempt,
                            max_retries=self._config.max_retries,
                            delay_seconds=delay,
                            reason=("thinking, then " if emitted_thinking else "")
                            + "network error",
                            data={
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                            },
                        )
                        attempt += 1
                        if not await wait_for_retry(delay, signal=signal):
                            return
                        continue
                    yield ProviderErrorEvent(
                        message=str(exc),
                        data={"attempts": attempt + 1},
                    )
                    return

        return iterator()

    def _get_client(self) -> httpx2.AsyncClient:
        if self._client is None:
            self._client = create_async_client(timeout=self._config.timeout_seconds)
        return self._client

    def _should_retry(self, attempt: int, *, status_code: int | None = None) -> bool:
        if attempt >= self._config.max_retries:
            return False
        return status_code is None or status_code in {408, 409, 425, 429} or status_code >= 500


_TRANSIENT_ANTHROPIC_STREAM_ERROR_TYPES = frozenset(
    {
        "api_error",
        "overloaded_error",
        "rate_limit_error",
    }
)


def _anthropic_stream_error_details(event: Mapping[str, JSONValue]) -> tuple[str, str]:
    """Return the provider classification and message from an Anthropic SSE error."""
    error = event.get("error")
    if not isinstance(error, Mapping):
        return "", "Provider returned an error"
    error_type = _string_or_empty(error.get("type"))
    message = _string_or_empty(error.get("message")) or "Provider returned an error"
    return error_type, message


def _retryable_anthropic_stream_error(error_type: str) -> bool:
    """Return whether an Anthropic SSE error is transient and safe to retry."""
    return error_type.lower() in _TRANSIENT_ANTHROPIC_STREAM_ERROR_TYPES


class _AnthropicThinkingBuilder:
    def __init__(self, *, signature: str | None = None, redacted: bool = False) -> None:
        self.parts: list[str] = []
        self.signature = signature
        self.redacted = redacted

    def build(self) -> ThinkingContent:
        return ThinkingContent(
            thinking="".join(self.parts),
            thinking_signature=self.signature,
            redacted=self.redacted,
        )


class _AnthropicToolBuilder:
    def __init__(self) -> None:
        self.id = ""
        self.name = ""
        self.arguments_parts: list[str] = []

    def arguments_complete(self) -> bool:
        arguments_text = "".join(self.arguments_parts)
        return not arguments_text or _loads_object(arguments_text) is not None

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


def _build_messages_payload(
    *,
    model: str,
    system: str,
    messages: list[AgentMessage],
    oauth_system_prompt: str | None = None,
    tools: list[AgentTool],
    max_tokens: int | None = None,
    thinking_budget_tokens: int | None = None,
    thinking_effort: str | None = None,
    thinking_mode: str = "budget",
    supports_images: bool = False,
    cache_retention: CacheRetention = CACHE_RETENTION_SHORT,
    cache_control_on_tools: bool = True,
    thinking_disabled: bool = False,
    cache_ttl: str | None = None,
) -> dict[str, JSONValue]:
    resolved_max_tokens = max_tokens or DEFAULT_MAX_TOKENS
    if thinking_budget_tokens is not None:
        resolved_max_tokens = max(resolved_max_tokens, thinking_budget_tokens + 1024)
    cache_control = _cache_control(cache_retention, cache_ttl)
    payload_messages = []
    for message in messages:
        converted = _anthropic_message(message, supports_images=supports_images)
        # Dropping foreign provider reasoning can empty a reasoning-only turn.
        # Anthropic rejects empty assistant content, so omit that inert turn too.
        if converted.get("role") == "assistant" and not converted.get("content"):
            continue
        payload_messages.append(converted)
    if thinking_disabled:
        _drop_thinking_blocks(payload_messages)
    else:
        _prune_replayed_thinking(payload_messages)
    # Stripping replayed thinking can empty a thinking-only turn; Anthropic
    # rejects empty assistant content, so omit that inert turn too.
    payload_messages = [
        converted
        for converted in payload_messages
        if converted.get("role") != "assistant" or converted.get("content")
    ]
    _apply_message_cache_breakpoints(payload_messages, cache_control)
    payload: dict[str, JSONValue] = {
        "model": model,
        "max_tokens": resolved_max_tokens,
        "stream": True,
        "system": _anthropic_system(system, oauth_system_prompt, cache_control),
        "messages": cast("JSONValue", payload_messages),
    }
    if not thinking_disabled:
        if thinking_mode == "disabled":
            payload["thinking"] = {"type": "disabled"}
        elif thinking_mode == "adaptive" and thinking_effort is not None:
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}
            payload["output_config"] = {"effort": thinking_effort}
        elif thinking_budget_tokens is not None:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget_tokens,
            }
    if tools:
        # Some Anthropic-protocol gateways accept cache_control everywhere except
        # inside tool objects, so the tools breakpoint is separately suppressible.
        tools_cache_control = cache_control if cache_control_on_tools else None
        last_index = len(tools) - 1
        payload["tools"] = [
            _anthropic_tool(
                tool, cache_control=tools_cache_control if index == last_index else None
            )
            for index, tool in enumerate(tools)
        ]
    return payload


def _cache_ttl(
    cache_retention: CacheRetention,
    *,
    long_lived: bool,
    supports_long: bool = True,
    messages: list[AgentMessage] | None = None,
    now_ms: int | None = None,
    model: str | None = None,
) -> str | None:
    """Return the TTL one request's breakpoints ask for, or None when uncached.

    Anthropic serves a 5-minute request from a prefix written at either TTL,
    but a 1-hour request only from one written at 1 hour, so a warm
    conversation that flips from 5m to 1h rewrites everything it cached. The
    TTL therefore only moves to 1h when that costs no extra rewrite, and then
    stays there:

    - a long retention preference or a long-lived conversation (an interactive
      session waiting on its user) asks for 1h from the first request;
    - a conversation whose history already used 1h on this model keeps it, so
      a resumed conversation reads what it wrote and a switch to another model,
      whose cache starts empty, does not inherit it;
    - a conversation idle longer than a 5-minute entry lives (a run waiting on
      background work, a resumed session) has lost its short cache anyway, so
      the rewrite it pays now is written at 1h and later waits hit.

    None of it applies where the model cannot keep a 1-hour cache.
    """
    if cache_retention == CACHE_RETENTION_NONE:
        return None
    if not supports_long:
        return CACHE_TTL_DEFAULT
    if cache_retention == CACHE_RETENTION_LONG or long_lived:
        return CACHE_TTL_LONG
    last_request_ms: int | None = None
    for message in messages or ():
        if isinstance(message, AssistantMessage) and message.api == "anthropic-messages":
            if message.usage.cache_ttl == CACHE_TTL_LONG and model in (None, message.model):
                return CACHE_TTL_LONG
            last_request_ms = message.timestamp
    if (
        last_request_ms is not None
        and now_ms is not None
        and now_ms - last_request_ms > SHORT_CACHE_LIFETIME_MS
    ):
        return CACHE_TTL_LONG
    return CACHE_TTL_DEFAULT


def _cache_control(
    cache_retention: CacheRetention, cache_ttl: str | None = None
) -> dict[str, JSONValue] | None:
    """Return the cache_control marker for a retention preference, if enabled.

    Attach sites copy the result, so no two breakpoints share one dict. The
    default TTL is left implicit, so a short-cache request carries the plain
    ``{"type": "ephemeral"}`` marker; only the change of TTL alters the payload.
    """
    if cache_ttl is None:
        cache_ttl = _cache_ttl(cache_retention, long_lived=False)
    if cache_retention == CACHE_RETENTION_NONE or cache_ttl is None:
        return None
    if cache_ttl == CACHE_TTL_LONG:
        return {"type": "ephemeral", "ttl": CACHE_TTL_LONG}
    return {"type": "ephemeral"}


def _anthropic_system(
    system: str,
    oauth_system_prompt: str | None,
    cache_control: dict[str, JSONValue] | None,
) -> JSONValue:
    """Build the system field, marking its tail as a cache breakpoint when enabled.

    Only the final block is marked. A breakpoint on the OAuth identity block would
    cache a prefix already covered by the block after it, wasting one of the four
    breakpoints Anthropic allows.
    """
    if cache_control is None:
        if oauth_system_prompt:
            return [
                {"type": "text", "text": oauth_system_prompt},
                {"type": "text", "text": system},
            ]
        return system
    blocks: list[dict[str, JSONValue]] = []
    if oauth_system_prompt:
        blocks.append({"type": "text", "text": oauth_system_prompt})
    if system:
        blocks.append({"type": "text", "text": system})
    if not blocks:
        # An empty text block carrying cache_control is rejected outright.
        return system
    blocks[-1]["cache_control"] = dict(cache_control)
    return cast("JSONValue", blocks)


def _apply_message_cache_breakpoints(
    messages: list[dict[str, JSONValue]],
    cache_control: dict[str, JSONValue] | None,
) -> None:
    """Mark this request's tail and the previous request's tail, in place.

    Two breakpoints rather than one: Anthropic checks at most 20 block positions
    back from a breakpoint when searching for a reusable prefix, and one tau turn
    appends 2N+2 blocks for N tool calls. Marking where the previous request ended
    opens a second lookback window there, so a wide parallel-tool turn still gets
    a read hit instead of falling out of the window. Either position may be
    ineligible, in which case fewer breakpoints are emitted.
    """
    if cache_control is None or not messages:
        return
    indexes = {len(messages) - 1}
    boundary = _previous_request_boundary(messages)
    if boundary is not None:
        indexes.add(boundary)
    if len(indexes) > MESSAGE_CACHE_BREAKPOINTS:  # pragma: no cover - defensive
        raise AssertionError("message cache breakpoints exceed the Anthropic budget")
    for index in indexes:
        _mark_cache_breakpoint(messages[index], cache_control)


def _previous_request_boundary(messages: list[dict[str, JSONValue]]) -> int | None:
    """Return the index where the previous request's message list ended.

    Tau's transcript is append-only and every request stops immediately before the
    assistant message it produces, so the last user message preceding the final
    assistant turn is where the previous request's tail breakpoint was placed.

    Two cases return an older position than the literal previous request. A turn
    whose assistant message was empty and errored or aborted is filtered out of
    provider context, and consecutive assistant messages (a retained failure
    followed by a continue) leave no user message at the true boundary. Both only
    shorten the prefix this breakpoint can reuse; a marked position that was never
    written simply opens a lookback window that finds an older entry, and
    breakpoints themselves are not billed.
    """
    last_assistant = None
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            last_assistant = index
            break
    if last_assistant is None:
        return None
    for index in range(last_assistant - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None


def _mark_cache_breakpoint(
    message: dict[str, JSONValue],
    cache_control: dict[str, JSONValue],
) -> None:
    """Attach cache_control to a user message's final content block, if eligible."""
    if message.get("role") != "user":
        return
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            return
        message["content"] = [
            {"type": "text", "text": content, "cache_control": dict(cache_control)}
        ]
        return
    if not isinstance(content, list) or not content:
        return
    last_block = content[-1]
    if not isinstance(last_block, dict):
        return
    if last_block.get("type") not in CACHEABLE_BLOCK_TYPES:
        return
    if last_block.get("type") == "tool_result":
        # A breakpoint on a tool_result carrying no content risks the same
        # rejection as an empty text block.
        inner = last_block.get("content")
        if isinstance(inner, list) and not inner:
            return
    last_block["cache_control"] = dict(cache_control)


_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def _is_thinking_signature_rejection(*, status_code: int, body_text: str) -> bool:
    """Return whether a 400 names a replayed thinking block Anthropic rejects.

    Only signature/block_binding complaints about thinking blocks match, so
    an ordinary bad-request 400 stays terminal.
    """
    if status_code != 400:
        return False
    lowered = body_text.lower()
    if "thinking" not in lowered:
        return False
    return "signature" in lowered or "block_binding" in lowered or "block binding" in lowered


def _strip_thinking_from_message(message: dict[str, JSONValue]) -> None:
    content = message.get("content")
    if not isinstance(content, list):
        return
    message["content"] = [
        block
        for block in content
        if not (isinstance(block, Mapping) and block.get("type") in _THINKING_BLOCK_TYPES)
    ]


def _drop_thinking_blocks(messages: list[dict[str, JSONValue]]) -> None:
    """Remove every replayed thinking block from an Anthropic payload."""
    for message in messages:
        if message.get("role") == "assistant":
            _strip_thinking_from_message(message)


def _thinking_continuation_indexes(
    messages: list[dict[str, JSONValue]],
) -> set[int]:
    """Return the assistant indexes of the tool loop the request continues.

    Walk back from the end over tool_result messages and the assistant turns
    they answer, and stop at the first user message that is not tool results:
    the turn the loop is serving. Every assistant step since then keeps its
    thinking, so consecutive requests in one tool loop only ever append and
    the cached prefix stays byte-stable; each replayed block also goes out
    under exactly the prefix it was produced with.

    Thinking from before that user message is dropped. It is bound to a
    request prefix that compaction, injected context, resume or branch can
    change under it, and a replay under a changed prefix is rejected with a 400.
    """
    keep: set[int] = set()
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        role = message.get("role")
        if role == "assistant":
            keep.add(index)
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        if (
            role == "user"
            and blocks
            and all(
                isinstance(block, Mapping) and block.get("type") == "tool_result"
                for block in blocks
            )
        ):
            continue
        break
    return keep


def _prune_replayed_thinking(messages: list[dict[str, JSONValue]]) -> None:
    """Keep replayed thinking only for the tool loop the request continues."""
    keep = _thinking_continuation_indexes(messages)
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or index in keep:
            continue
        _strip_thinking_from_message(message)


def _anthropic_message(message: AgentMessage, *, supports_images: bool) -> dict[str, JSONValue]:
    if isinstance(message, UserMessage):
        text, images = text_and_images(
            message.content,
            supports_images=supports_images,
            image_placeholder=NON_VISION_USER_IMAGE_PLACEHOLDER,
        )
        if not images:
            return {"role": "user", "content": text}
        user_content: list[JSONValue] = []
        if text:
            user_content.append({"type": "text", "text": text})
        user_content.extend(_anthropic_image(image) for image in images)
        return {"role": "user", "content": user_content}
    if isinstance(message, AssistantMessage):
        content: list[JSONValue] = []
        for block in message.content:
            if isinstance(block, TextContent):
                content.append({"type": "text", "text": block.text})
            elif isinstance(block, ThinkingContent):
                # Thinking signatures are provider-owned opaque state. Replaying
                # an OpenAI/Google signature as an Anthropic thinking block makes
                # an otherwise portable model switch fail validation.
                if message.api != "anthropic-messages":
                    continue
                if block.redacted:
                    if block.thinking_signature is not None:
                        content.append(
                            {"type": "redacted_thinking", "data": block.thinking_signature}
                        )
                    continue
                thinking: dict[str, JSONValue] = {
                    "type": "thinking",
                    "thinking": block.thinking,
                }
                if block.thinking_signature is not None:
                    thinking["signature"] = block.thinking_signature
                content.append(thinking)
            elif isinstance(block, ToolCall):
                content.append(
                    {
                        "type": "tool_use",
                        "id": portable_tool_call_id(block.id),
                        "name": block.name,
                        "input": block.arguments,
                    }
                )
        return {"role": "assistant", "content": content}
    if isinstance(message, ToolResultMessage):
        text, images = text_and_images(
            message.content,
            supports_images=supports_images,
            image_placeholder=NON_VISION_TOOL_IMAGE_PLACEHOLDER,
        )
        result_content: list[JSONValue] = []
        if text:
            result_content.append({"type": "text", "text": text})
        result_content.extend(_anthropic_image(image) for image in images)
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": portable_tool_call_id(message.tool_call_id),
                    "content": result_content,
                    "is_error": bool(message.is_error),
                }
            ],
        }
    return _anthropic_message(message_to_user(message), supports_images=supports_images)


def _anthropic_image(image: ImageContent) -> dict[str, JSONValue]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": image.mime_type,
            "data": image.data,
        },
    }


def _anthropic_tool(
    tool: AgentTool,
    *,
    cache_control: dict[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    payload: dict[str, JSONValue] = {
        "name": tool.name,
        "description": tool.description,
        "input_schema": dict(tool.input_schema),
    }
    if cache_control is not None:
        payload["cache_control"] = dict(cache_control)
    return payload


def _answer_is_whole(
    content_parts: list[str], tool_builders: dict[int, _AnthropicToolBuilder]
) -> bool:
    """Whether `[DONE]` can end the reply: an answer arrived, and every tool call
    in it has arguments that parse, so none is cut off part way."""
    if not content_parts and not tool_builders:
        return False
    return all(builder.arguments_complete() for builder in tool_builders.values())


def _is_done_line(line: str) -> bool:
    line = line.strip()
    return line.startswith("data:") and line.removeprefix("data:").strip() == "[DONE]"


def _parse_sse_line(line: str) -> str | None:
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    data = line.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    return data


def _loads_object(text: str) -> dict[str, Any] | None:
    try:
        value = loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _string_or_empty(value: object) -> str:
    return value if isinstance(value, str) else ""


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _nonnegative_int_or_none(value: object) -> int | None:
    integer = _int_or_none(value)
    return integer if integer is not None and integer >= 0 else None


def _usage_from_message_start(raw: object) -> Usage:
    """Build a Usage from the ``message_start`` event's ``message.usage``.

    Ports Pi's anthropic-messages.ts message_start handling. Cost is left unset
    (None) because Tau has no per-model pricing table.
    """
    data = raw if isinstance(raw, Mapping) else {}
    cache_creation = data.get("cache_creation")
    cache_write_1h = (
        _nonnegative_int_or_none(cache_creation.get("ephemeral_1h_input_tokens"))
        if isinstance(cache_creation, Mapping)
        else None
    )
    input_tokens = _nonnegative_int_or_none(data.get("input_tokens")) or 0
    cache_read = _nonnegative_int_or_none(data.get("cache_read_input_tokens")) or 0
    cache_write = _nonnegative_int_or_none(data.get("cache_creation_input_tokens")) or 0
    usage = Usage(
        # Anthropic's input_tokens already excludes cache reads and writes.
        input=input_tokens,
        output=_nonnegative_int_or_none(data.get("output_tokens")) or 0,
        cache_read=cache_read,
        cache_write=cache_write,
        cache_write_1h=cache_write_1h,
    )
    usage.total_tokens = usage.input + usage.output + usage.cache_read + usage.cache_write
    return usage


def _apply_message_delta_usage(usage: Usage | None, raw: object) -> Usage | None:
    """Apply the ``message_delta`` event's ``usage`` onto the running Usage.

    Ports Pi's anthropic-messages.ts message_delta handling: only overwrite
    fields the provider reports (non-null), then recompute the token total.
    Anthropic's input_tokens already excludes cache reads and writes.
    """
    if not isinstance(raw, Mapping):
        return usage
    usage = usage or Usage()
    if (value := _nonnegative_int_or_none(raw.get("input_tokens"))) is not None:
        usage.input = value
    if (value := _nonnegative_int_or_none(raw.get("output_tokens"))) is not None:
        usage.output = value
    if (value := _nonnegative_int_or_none(raw.get("cache_read_input_tokens"))) is not None:
        usage.cache_read = value
    if (value := _nonnegative_int_or_none(raw.get("cache_creation_input_tokens"))) is not None:
        usage.cache_write = value
    details = raw.get("output_tokens_details")
    if isinstance(details, Mapping):
        thinking = _nonnegative_int_or_none(details.get("thinking_tokens"))
        if thinking is not None:
            usage.reasoning = thinking
    usage.total_tokens = usage.input + usage.output + usage.cache_read + usage.cache_write
    return usage
