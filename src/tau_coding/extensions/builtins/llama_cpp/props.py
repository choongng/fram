"""What a llama-server says in `/props` about the model it has loaded.

`/v1/models` lists models; only `/props` says how a model can think. On a
standard server it is at the server's root. A llama-swap host has none of its
own: it passes `/upstream/<model>/props` on to the llama-server of that model,
starting it first if it is not running. Discovery must never load a model, so
there only the models `/running` lists as ready are asked.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from urllib.parse import quote

import httpx2

from tau_coding.extensions.providers import ProviderModel
from tau_coding.thinking import THINKING_LEVELS, UPSTREAM_THINKING_LEVEL, ThinkingLevel

from .router import InputModalities, props_input_modalities

#: The bound on all of one discovery's `/props` requests together. A server
#: that is slow to describe a model must not make its model list fail.
PROPS_TIMEOUT_SECONDS = 3.0


@dataclass(frozen=True, slots=True)
class ServedDetails:
    """What `/props` says about a loaded model; None where it says nothing."""

    context_window: int | None = None
    input_modalities: InputModalities | None = None
    thinking_levels: tuple[ThinkingLevel, ...] | None = None


def served_details(props: object) -> ServedDetails:
    """Read the parts of a `/props` answer that a model's settings need."""
    if not isinstance(props, Mapping):
        return ServedDetails()
    settings = props.get("default_generation_settings")
    window = settings.get("n_ctx") if isinstance(settings, Mapping) else None
    return ServedDetails(
        context_window=(
            window
            if isinstance(window, int) and not isinstance(window, bool) and window > 0
            else None
        ),
        input_modalities=props_input_modalities(props),
        thinking_levels=_thinking_levels(props),
    )


def _thinking_levels(props: Mapping[str, object]) -> tuple[ThinkingLevel, ...] | None:
    """The levels the loaded model's chat template takes.

    `default` comes first: no thinking field is sent, and the server's own
    setting decides. A template with an on/off switch but no efforts gets `off`
    and `medium`, since llama-server reads any effort but `none` as on. The
    result is empty for a model without thinking, and None for a server too
    old to describe its template.
    """
    caps = props.get("chat_template_caps")
    if not isinstance(caps, Mapping):
        return None
    template = props.get("chat_template")
    levels: set[str] = set()
    if isinstance(template, str) and "enable_thinking" in template:
        levels.add("off")
    if caps.get("supports_reasoning_effort") is True:
        rejected = _strings(caps.get("reasoning_effort_rejected"))
        levels |= {
            "off" if effort == "none" else effort
            for effort in _strings(caps.get("reasoning_effort_levels")) - rejected
        }
    elif levels:
        levels.add("medium")
    offered = tuple(level for level in THINKING_LEVELS if level in levels)
    return (UPSTREAM_THINKING_LEVEL, *offered) if offered else ()


def _strings(value: object) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str))


def is_llama_swap(models_payload: Mapping[str, object]) -> bool:
    """Whether a `/v1/models` answer comes from llama-swap."""
    data = models_payload.get("data")
    return isinstance(data, list) and any(
        isinstance(item, Mapping) and item.get("owned_by") == "llama-swap" for item in data
    )


async def fetch_served_details(
    client: httpx2.AsyncClient,
    server_root: str,
    headers: Mapping[str, str],
    *,
    model_ids: Sequence[str],
    llama_swap: bool,
) -> dict[str, ServedDetails]:
    """Ask for the details of every model that is already loaded.

    Loads no model, and never fails: a model whose server does not answer in
    time is left out.
    """
    found: dict[str, ServedDetails] = {}

    async def ask(model_id: str, path: str) -> None:
        props = await _get_json(client, server_root + path, headers)
        if props is not None:
            found[model_id] = served_details(props)

    try:
        async with asyncio.timeout(PROPS_TIMEOUT_SECONDS):
            if llama_swap:
                running = await _get_json(client, server_root + "/running", headers)
                ready = _ready_models(running)
                await asyncio.gather(
                    *(
                        ask(model_id, f"/upstream/{quote(model_id, safe='/')}/props")
                        for model_id in model_ids
                        if model_id in ready
                    )
                )
            elif len(model_ids) == 1:
                # A standard server's `/props` is about its one loaded model.
                await ask(model_ids[0], "/props")
    except TimeoutError:
        pass
    return found


def _ready_models(running: object) -> frozenset[str]:
    entries = running.get("running") if isinstance(running, Mapping) else None
    if not isinstance(entries, list):
        return frozenset()
    return frozenset(
        entry["model"]
        for entry in entries
        if isinstance(entry, Mapping)
        and entry.get("state") == "ready"
        and isinstance(entry.get("model"), str)
    )


async def _get_json(client: httpx2.AsyncClient, url: str, headers: Mapping[str, str]) -> object:
    try:
        response = await client.get(url, headers=dict(headers))
        return response.json() if response.status_code == 200 else None
    except (httpx2.HTTPError, ValueError):
        return None


def with_details(
    model: ProviderModel, details: ServedDetails | None, remembered: ProviderModel | None
) -> ProviderModel:
    """Return `model` with what is known of it.

    The running server's own window wins over the model list's, and the list's
    inputs over `/props`, which old builds alone need. What was remembered from
    an earlier answer fills in what neither says now.
    """
    now = details or ServedDetails()
    before = remembered or ProviderModel(id=model.id)
    window = now.context_window or model.context_window or before.context_window
    inputs = model.input_modalities or now.input_modalities or before.input_modalities
    levels = now.thinking_levels
    if levels is None:
        # An empty tuple is an answer: the model has no thinking to control.
        levels = before.thinking_levels
    return replace(
        model,
        context_window=window,
        input_modalities=inputs,
        thinking_levels=levels,
        compat={**model.compat, **served_compat(levels)},
    )


def served_compat(thinking_levels: tuple[ThinkingLevel, ...] | None) -> dict[str, bool]:
    """Request options to use with a model whose thinking support is known.

    Only a llama-server new enough to report how far it has read a prompt
    describes its template, so knowing the levels is knowing it takes that.
    """
    return {} if thinking_levels is None else {"supportsPromptProgress": True}
