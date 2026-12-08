"""One session held by several frontends at once.

A `SessionClient` assumes one holder: `attach_frontend` replaces whoever was
attached, `aclose` closes the session, and two calls that each change the
session are run as they come. `SharedSession` stands between one client and
several holders. Each holder gets a view, a `SessionClient` of its own:

- Calls that change the session are made one at a time, in the order they
  were asked, whichever view asked. Two frontends that both send `/resume`
  get two resumes, one after the other, and not two interleaved.
- Each view may attach a frontend. What the session shows (a notification, a
  status entry, a widget, a title) is shown by all of them. What it asks (a
  choice, a confirmation, text) is asked of the one attached last, and text
  for the editor goes there too. A question not yet answered moves with
  them: to a frontend that attaches, and back when the one asked leaves.
- The status entries, widgets and title in force are remembered, and a
  frontend that attaches late is given them at once.
- Closing a view lets go of what that view attached. The session is closed
  by `SharedSession.aclose`, by whoever made it.

Not queued: `prompt`, the calls that queue, steer and cancel a run, and
everything that only reads. A session already says what a prompt does while
another runs (`streaming_behavior`), and cancelling must not wait behind the
call it is meant to cut short.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from typing import Any, cast

from tau_coding.extensions.api import NotifyLevel, Placement, confirm_options
from tau_coding.session_client import Frontend, SessionAttachment, SessionClient, SessionEvent
from tau_exec import Sink

#: The calls made one at a time across the views of one session.
QUEUED_CALLS = frozenset(
    {
        "handle_command",
        "reload",
        "save_resource_file",
        "compact",
        "compact_detailed",
        "set_auto_compaction_enabled",
        "set_auto_compact_token_threshold",
        "set_reasoning_guard",
        "set_cache_keepalive",
        "set_timed_compaction",
        "clear_setting",
        "export",
        "set_session_name",
        "select_model",
        "set_provider",
        "reload_provider_settings",
        "save_api_key_login",
        "save_oauth_login",
        "save_custom_provider",
        "forget_login",
        "refresh_model_catalogs",
        "save_provider_edit",
        "add_provider_models",
        "toggle_scoped_model",
        "cycle_scoped_model",
        "set_thinking_level",
        "cycle_thinking_level",
        "new_session",
        "resume",
        "set_label",
        "branch_to_entry",
        "archive_session",
        "unarchive_session",
        "archive_project",
        "unarchive_project",
        "run_terminal_command",
        "run_prompt_prefix",
    }
)


class SharedSession:
    """A session's client, shared out as views."""

    def __init__(self, client: SessionClient) -> None:
        self._client = client
        self._turn = asyncio.Lock()
        self._frontends: list[tuple[object, Frontend]] = []
        self._attached = False
        self._changed = asyncio.Event()
        self._status: dict[str, str] = {}
        self._widgets: dict[str, tuple[list[str], Placement]] = {}
        self._title: str | None = None
        self._closed = False

    @property
    def client(self) -> SessionClient:
        """The client the views share."""
        return self._client

    def view(self) -> SessionClient:
        """Return a client for one more holder of the session."""
        return cast(SessionClient, _View(self))

    async def aclose(self) -> None:
        """Close the session's client. Views still open are left with nothing."""
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    # -- frontends -------------------------------------------------------------

    async def _set_frontend(self, holder: object, frontend: Frontend | None) -> None:
        self._frontends = [entry for entry in self._frontends if entry[0] is not holder]
        self._changed.set()
        self._changed = asyncio.Event()
        if frontend is not None:
            self._frontends.append((holder, frontend))
            for key, text in self._status.items():
                _told(frontend.set_status, key, text)
            for key, (lines, placement) in self._widgets.items():
                _told(frontend.set_widget, key, list(lines), placement=placement)
            if self._title is not None:
                _told(frontend.set_title, self._title)
        wanted = bool(self._frontends)
        if wanted != self._attached and not self._closed:
            self._attached = wanted
            await self._client.attach_frontend(cast(Frontend, self) if wanted else None)

    def _asked(self, but: Sequence[Frontend] = ()) -> Frontend | None:
        """The frontend that is asked: the one attached last, leaving out `but`."""
        for _, frontend in reversed(self._frontends):
            if not any(frontend is other for other in but):
                return frontend
        return None

    def notify(self, message: str, level: NotifyLevel = "info") -> None:
        for _, frontend in tuple(self._frontends):
            _told(frontend.notify, message, level)

    async def select(
        self, title: str, options: Sequence[str], *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask("select", None, timeout, title, options))

    async def confirm(
        self,
        title: str,
        message: str,
        *,
        timeout: float | None = None,
        confirm_label: str | None = None,
        destructive: bool = False,
    ) -> bool:
        options = confirm_options(confirm_label, destructive)
        return cast(bool, await self._ask("confirm", False, timeout, title, message, **options))

    async def input(
        self, title: str, placeholder: str = "", *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask("input", None, timeout, title, placeholder))

    async def editor(
        self, title: str, prefill: str = "", *, timeout: float | None = None
    ) -> str | None:
        return cast("str | None", await self._ask("editor", None, timeout, title, prefill))

    async def _ask(
        self, dialog: str, unanswered: Any, timeout: float | None, *args: Any, **options: Any
    ) -> Any:
        """Ask the frontend attached last, and follow the question to whoever is next.

        A question outlives the frontend it was put to. When another attaches,
        the question is taken from the one being asked and put to the new
        one. When the one being asked leaves, fails or cancels its own
        dialog, the one attached before it is asked. So a frontend that attaches while the session
        waits for an answer is shown what it waits for.
        """
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        failed: list[Frontend] = []
        failure: Exception | None = None
        while True:
            frontend = self._asked(failed)
            if frontend is None:
                if failure is not None:
                    raise failure
                return unanswered
            left = None if deadline is None else deadline - loop.time()
            if left is not None and left <= 0:
                return unanswered
            asking = asyncio.ensure_future(
                getattr(frontend, dialog)(*args, timeout=left, **options)
            )
            withdrawn = False
            try:
                while not asking.done() and self._asked(failed) is frontend:
                    changed = asyncio.ensure_future(self._changed.wait())
                    try:
                        await asyncio.wait({asking, changed}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        changed.cancel()
            finally:
                if not asking.done():
                    withdrawn = True
                    asking.cancel()
                    await asyncio.wait({asking})
            if asking.cancelled():
                if not withdrawn:
                    # Its dialog was cancelled, and not by us: it cannot
                    # answer, and asking it again would only be cancelled again.
                    failed.append(frontend)
                continue
            error = asking.exception()
            if error is None:
                return asking.result()
            if not isinstance(error, Exception):
                raise error
            failure = error
            failed.append(frontend)

    def set_status(self, key: str, text: str | None) -> None:
        if text is None:
            self._status.pop(key, None)
        else:
            self._status[key] = text
        for _, frontend in tuple(self._frontends):
            _told(frontend.set_status, key, text)

    def set_widget(
        self,
        key: str,
        lines: Sequence[str] | None,
        *,
        placement: Placement = "above_prompt",
    ) -> None:
        if lines is None:
            self._widgets.pop(key, None)
        else:
            self._widgets[key] = (list(lines), placement)
        for _, frontend in tuple(self._frontends):
            _told(
                frontend.set_widget,
                key,
                None if lines is None else list(lines),
                placement=placement,
            )

    def set_title(self, title: str) -> None:
        self._title = title
        for _, frontend in tuple(self._frontends):
            _told(frontend.set_title, title)

    def set_editor_text(self, text: str) -> None:
        frontend = self._asked()
        if frontend is not None:
            _told(frontend.set_editor_text, text)


def _told(call: Any, *args: Any, **kwargs: Any) -> None:
    """Tell one frontend something. One that fails does not keep it from the rest."""
    with contextlib.suppress(Exception):
        call(*args, **kwargs)


class _View:
    """One holder's client of a shared session.

    Whatever is not defined here is the shared client's own: the reads, the
    run calls, and anything a client in the session's process offers beyond
    the interface.
    """

    def __init__(self, shared: SharedSession) -> None:
        self._shared = shared
        self._sinks: list[Sink[SessionEvent]] = []
        self._closed = False

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._shared.client, name)
        if name not in QUEUED_CALLS:
            return target

        async def in_turn(*args: Any, **kwargs: Any) -> Any:
            async with self._shared._turn:
                return await target(*args, **kwargs)

        return in_turn

    async def attach(self, events: Sink[SessionEvent]) -> SessionAttachment:
        attachment = await self._shared.client.attach(events)
        self._sinks.append(events)
        return attachment

    async def detach(self, events: Sink[SessionEvent]) -> None:
        self._sinks = [sink for sink in self._sinks if sink is not events]
        await self._shared.client.detach(events)

    async def attach_frontend(self, frontend: Frontend | None) -> None:
        await self._shared._set_frontend(self, frontend)

    async def aclose(self) -> None:
        """Let go of what this view attached. The session stays."""
        if self._closed:
            return
        self._closed = True
        sinks, self._sinks = self._sinks, []
        for sink in sinks:
            with contextlib.suppress(Exception):
                await self._shared.client.detach(sink)
        with contextlib.suppress(Exception):
            await self._shared._set_frontend(self, None)


__all__ = ["QUEUED_CALLS", "SharedSession"]
