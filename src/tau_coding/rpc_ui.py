"""Extension dialogs as records of the RPC protocol (Pi's extension UI subprotocol).

An extension's `select`, `confirm`, `input` or `editor` becomes an
`extension_ui_request` record with a fresh `id`; the client answers with an
`extension_ui_response` carrying the same `id`. `notify`, `setStatus`,
`setWidget`, `setTitle` and `set_editor_text` are requests nobody answers. The
bridge knows nothing of transports: it is given a function that emits a record,
and is told of responses by whoever reads them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar
from uuid import uuid4

import anyio

from tau_agent.types import JSONValue
from tau_coding.extensions.api import NotifyLevel, NullUiBridge, Placement

_T = TypeVar("_T")

UiRecord = dict[str, JSONValue]

# Pi's names for where a widget goes.
_WIDGET_PLACEMENTS: dict[Placement, str] = {
    "above_prompt": "aboveEditor",
    "below_prompt": "belowEditor",
}


@dataclass(slots=True)
class _PendingDialog:
    request: UiRecord
    answered: anyio.Event = field(default_factory=anyio.Event)
    response: Mapping[str, object] | None = None


class RpcUiBridge(NullUiBridge):
    """Put extension dialogs to an RPC client and wait for its answers.

    `emit` sends one record to the client. `can_ask` says whether a dialog
    raised now could be answered at all; when it says no, the dialog resolves
    at once with the answer a headless run gives (`None`, `False`, `None`).
    A dialog also resolves that way when its timeout passes, when the client
    answers `cancelled`, and when `cancel_pending` is called.

    `on_resolved` is called with the `id` of each dialog that was put to the
    client, once it has resolved in any of these ways. With several clients,
    it is how the ones that did not answer learn to stop showing it.
    """

    def __init__(
        self,
        emit: Callable[[UiRecord], None],
        *,
        can_ask: Callable[[], bool] = lambda: True,
        on_resolved: Callable[[str], None] | None = None,
    ) -> None:
        self._emit = emit
        self._can_ask = can_ask
        self._on_resolved = on_resolved
        self._pending: dict[str, _PendingDialog] = {}

    @property
    def has_ui(self) -> bool:
        """Return True: an RPC client can show dialogs (as in Pi's RPC mode)."""
        return True

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        """Send the notification to the client; nothing is awaited."""
        self._tell("notify", {"message": message, "notifyType": level})

    def set_status(self, key: str, text: str | None) -> None:
        """Send a status entry; a record with no `statusText` clears the entry."""
        fields: UiRecord = {"statusKey": key}
        if text is not None:
            fields["statusText"] = text
        self._tell("setStatus", fields)

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        """Send a widget's lines; a record with no `widgetLines` clears the widget."""
        fields: UiRecord = {"widgetKey": key}
        if lines is not None:
            fields["widgetLines"] = list(lines)
        fields["widgetPlacement"] = _WIDGET_PLACEMENTS[placement]
        self._tell("setWidget", fields)

    def set_title(self, title: str) -> None:
        """Send the title the client's window or terminal tab should take."""
        self._tell("setTitle", {"title": title})

    def set_editor_text(self, text: str) -> None:
        """Send the text the client's prompt editor should hold."""
        self._tell("set_editor_text", {"text": text})

    def _tell(self, method: str, fields: UiRecord) -> None:
        self._emit({"type": "extension_ui_request", "id": uuid4().hex, "method": method, **fields})

    async def select(
        self,
        title: str,
        options: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Ask the client to pick one option; None on cancel or timeout."""
        return await self._ask(
            "select",
            {"title": title, "options": list(options)},
            timeout,
            default=None,
            parse=_string_value,
        )

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        """Ask the client to confirm; True only when it says so.

        `confirmLabel` and `destructive` are Tau's additions to Pi's record,
        sent only when set; a client that does not know them ignores them.
        """
        fields: UiRecord = {"title": title, "message": message}
        if confirm_label:
            fields["confirmLabel"] = confirm_label
        if destructive:
            fields["destructive"] = True
        return await self._ask(
            "confirm",
            fields,
            timeout,
            default=False,
            parse=lambda response: response.get("confirmed") is True,
        )

    async def input(
        self,
        title: str,
        placeholder: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Ask the client for a line of text; None on cancel or timeout."""
        fields: UiRecord = {"title": title}
        if placeholder:
            fields["placeholder"] = placeholder
        return await self._ask("input", fields, timeout, default=None, parse=_string_value)

    async def editor(
        self,
        title: str,
        prefill: str = "",
        *,
        timeout: float | None = None,
    ) -> str | None:
        """Ask the client for several lines of text; None on cancel or timeout."""
        fields: UiRecord = {"title": title}
        if prefill:
            fields["prefill"] = prefill
        return await self._ask("editor", fields, timeout, default=None, parse=_string_value)

    def resolve(self, response: Mapping[str, object]) -> bool:
        """Hand a client's `extension_ui_response` to the dialog it answers.

        Return whether it resolved a dialog. An answer to a dialog that has
        already timed out is not an error: the client could not have known. An
        answer that is not one the dialog can take (`problem_with` says why)
        resolves nothing, and the dialog goes on waiting for a proper one.
        """
        pending = self._waiting(response)
        if pending is None or _problem(pending.request, response) is not None:
            return False
        pending.response = response
        pending.answered.set()
        return True

    def problem_with(self, response: Mapping[str, object]) -> str | None:
        """Say why `resolve` would refuse this answer, None when it would not.

        An answer to no waiting dialog has no problem: it is dropped.
        """
        pending = self._waiting(response)
        return None if pending is None else _problem(pending.request, response)

    def _waiting(self, response: Mapping[str, object]) -> _PendingDialog | None:
        request_id = response.get("id")
        pending = self._pending.get(request_id) if isinstance(request_id, str) else None
        return None if pending is None or pending.response is not None else pending

    def cancel_pending(self) -> None:
        """Resolve every waiting dialog as cancelled."""
        for pending in self._pending.values():
            if pending.response is None:
                pending.response = {"cancelled": True}
                pending.answered.set()

    def pending_requests(self) -> list[UiRecord]:
        """Return the requests still waiting for an answer, oldest first."""
        return [dict(pending.request) for pending in self._pending.values()]

    async def _ask(
        self,
        method: str,
        fields: UiRecord,
        timeout: float | None,
        *,
        default: _T,
        parse: Callable[[Mapping[str, object]], _T],
    ) -> _T:
        if not self._can_ask():
            return default
        request_id = uuid4().hex
        request: UiRecord = {
            "type": "extension_ui_request",
            "id": request_id,
            "method": method,
            **fields,
        }
        if timeout is not None:
            # Pi's wire unit is milliseconds; the extension API's is seconds.
            request["timeout"] = int(timeout * 1000)
        pending = _PendingDialog(request)
        self._pending[request_id] = pending
        try:
            self._emit(request)
            with anyio.move_on_after(timeout):
                await pending.answered.wait()
        finally:
            del self._pending[request_id]
            if self._on_resolved is not None:
                self._on_resolved(request_id)
        response = pending.response
        if response is None or response.get("cancelled") is True:
            return default
        return parse(response)


def _string_value(response: Mapping[str, object]) -> str | None:
    value = response.get("value")
    return value if isinstance(value, str) else None


def _problem(request: UiRecord, response: Mapping[str, object]) -> str | None:
    """Say what is wrong with an answer to the dialog `request` asked."""
    if response.get("cancelled") is True:
        return None
    if request["method"] == "confirm":
        if isinstance(response.get("confirmed"), bool):
            return None
        return "A confirm is answered with a boolean 'confirmed', or with 'cancelled'"
    value = response.get("value")
    if not isinstance(value, str):
        return f"{request['method']} is answered with a string 'value', or with 'cancelled'"
    options = request.get("options")
    if isinstance(options, list) and value not in options:
        return "value is not one of the options"
    return None
