"""Inbound events as the model sees them: escaped envelopes.

Every wake starts with one `CustomMessage(custom_type="adapter_event")` that
holds the events the wake delivers, each with an id, `<wake>.<n>`, unique in
its scope, by which a tool such as `hand_off` names one. Their text is someone else's, so `&`, `<`
and `>` are escaped and a message cannot close its envelope. The envelope is a
hint to the model; what bounds a session is its tool set.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from tau_agent.messages import CustomMessage
from tau_coding.adapters.policy import WakeMode
from tau_coding.adapters.store import event_to_json
from tau_exec.adapters import InboundEvent, Line

ENVELOPE_TYPE = "adapter_event"

JOB_REPORT_KIND = "job_report"
"""The kind of a delegated job's report, which the host makes and no adapter may."""

RESUMED = "\n".join(
    (
        '<adapter_event kind="resumed">',
        "The last run stopped before it finished.",
        "</adapter_event>",
    )
)


def _attribute(name: str, value: str) -> str:
    return f' {name}="{escape(value, quote=True)}"'


def render_event(
    event: InboundEvent, event_id: str | None = None, *, handle: str | None = None
) -> str:
    attributes = _attribute("adapter", event.scope.adapter) + _attribute("kind", event.kind)
    if handle is not None:
        attributes += _attribute("handle", handle)
    if event_id is not None:
        attributes += _attribute("id", event_id)
    if event.title:
        attributes += _attribute("scope", event.title)
    if event.sender is not None:
        attributes += _attribute("sender", event.sender.display or event.sender.user)
    return f"<adapter_event{attributes}>\n{escape(event.text, quote=False)}\n</adapter_event>"


def _said(who: str, text: str) -> str:
    """One line of a conversation; a line its text breaks is indented."""
    body = escape(text.strip(), quote=False).replace("\n", "\n  ")
    return f"{escape(who, quote=False)}: {body}"


def render_conversation(
    events: Sequence[InboundEvent], earlier: Sequence[Line], *, handle: str
) -> str:
    """`events`, all of one scope, as the next part of its conversation.

    What was said just before them comes first, the robot's own words as
    "you"; then the events, each with its sender and, in brackets, its kind.
    """
    first = events[0]
    attributes = _attribute("adapter", first.scope.adapter) + _attribute("handle", handle)
    if first.title:
        attributes += _attribute("scope", first.title)
    lines = [f"<conversation{attributes}>"]
    if earlier:
        lines.append("before:")
        lines.extend(_said(line.who or "you", line.text) for line in earlier)
    lines.append("new:")
    for event in events:
        who = "someone" if event.sender is None else event.sender.display or event.sender.user
        lines.append(_said(f"{who} [{event.kind}]", event.text))
    lines.append("</conversation>")
    return "\n".join(lines)


def event_ids(wake: int, first: int, count: int) -> list[str]:
    """The ids of `count` events of wake `wake`, numbered from `first`."""
    return [f"{wake}.{first + index}" for index in range(count)]


def envelope(
    events: Sequence[InboundEvent], mode: WakeMode, *, wake: int, first: int = 1
) -> CustomMessage:
    """The message that delivers `events` in wake number `wake` of a scope's session.

    The events are numbered from `first`, so a message steered into a running
    wake continues its numbering.
    """
    ids = event_ids(wake, first, len(events))
    body = (
        "\n\n".join(
            render_event(event, event_id) for event, event_id in zip(events, ids, strict=True)
        )
        if events
        else RESUMED
    )
    return CustomMessage(
        custom_type=ENVELOPE_TYPE,
        content=body,
        details={
            "wake": wake,
            "mode": mode,
            "events": [event_to_json(e) for e in events],
            "ids": list(ids),
        },
    )


def is_envelope(message: object) -> bool:
    return isinstance(message, CustomMessage) and message.custom_type == ENVELOPE_TYPE


__all__ = [
    "ENVELOPE_TYPE",
    "JOB_REPORT_KIND",
    "RESUMED",
    "envelope",
    "event_ids",
    "is_envelope",
    "render_event",
]
