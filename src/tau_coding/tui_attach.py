"""Start the terminal UI on a session that another process serves.

`tau serve` keeps a session behind a Unix socket. This connects to it over
the binary wire and runs the TUI against the `SessionClient` at the other
end. Nothing of the session is made here: no provider, no tools, no
extensions. Leaving the TUI closes the connection and leaves the session
running for whoever attaches next.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from tau_coding.rpc_serve import wire_socket_path
from tau_coding.session_client import SessionClient
from tau_coding.session_state import SessionStateFeed
from tau_coding.session_wire import RemoteSessionClient, connect_session
from tau_coding.tui.app import TauTuiApp, _configure_herdr_textual_mouse
from tau_coding.tui.config import load_tui_settings
from tau_coding.tui.themes import parse_custom_tui_themes, set_custom_tui_themes
from tau_wire import RemoteError, WireError, open_unix_link


class AttachError(RuntimeError):
    """The served session could not be reached."""


async def connect_served_session(
    socket_path: Path, *, token_file: Path | None = None
) -> RemoteSessionClient:
    """Connect to the session a `tau serve` keeps at `socket_path`.

    `socket_path` is the server's socket as it reports it; the wire is served
    beside it. `token_file` is the file the server wrote its token to.
    """
    token: bytes | None = None
    if token_file is not None:
        try:
            token = token_file.read_text(encoding="ascii").strip().encode("ascii")
        except (OSError, UnicodeError) as exc:
            raise AttachError(f"Cannot read the token in {token_file}: {exc}") from exc
    path = wire_socket_path(socket_path)
    try:
        link = await open_unix_link(str(path))
    except OSError as exc:
        raise AttachError(f"No server is listening on {path}: {exc.strerror or exc}") from exc
    try:
        return await connect_session(link, auth=token)
    except RemoteError as exc:
        await link.close()
        if exc.code == "version_mismatch":
            raise AttachError(
                "The server runs another build than this one; attach with the same build"
            ) from exc
        if exc.code == "denied":
            raise AttachError("The server requires its token; pass --token-file") from exc
        raise AttachError(f"The server refused the connection: {exc.message}") from exc
    except TimeoutError as exc:
        await link.close()
        raise AttachError(f"The server on {path} did not answer in time") from exc
    except (WireError, OSError) as exc:
        await link.close()
        raise AttachError(f"The connection to {path} was lost: {exc}") from exc


async def attached_tui_app(client: SessionClient, **options: Any) -> TauTuiApp:
    """Return the TUI app for a session held only through `client`.

    The app's state is what the client's events say. It also takes what the
    session's extensions ask of a frontend, as any `TauTuiApp` does.
    """
    feed = SessionStateFeed()
    state = feed.start(await client.attach(feed))
    app = TauTuiApp(client, session_state=state, **options)
    if isinstance(client, RemoteSessionClient):
        # What the connection delivers reaches widgets, and Textual finds the
        # app they belong to through the context of the task that touches them.
        client.deliver_within(app._context)
    return app


#: What the app's return code is when it left because the connection ended.
_DISCONNECTED = 70


async def leave_when_disconnected(app: TauTuiApp, client: RemoteSessionClient) -> None:
    """Leave the app when the connection to its session ends.

    Without a connection every call the app makes would fail, one by one.
    """
    connection = client.connection
    if connection is None:
        return
    await connection.wait_closed()
    app.exit(return_code=_DISCONNECTED)


async def run_attached_tui(socket_path: Path, *, token_file: Path | None = None) -> None:
    """Run the TUI on the session served at `socket_path` until the person leaves it.

    Raises `AttachError` when the session cannot be reached, and when the
    connection to it ends while the TUI is open.
    """
    _configure_herdr_textual_mouse()
    client = await connect_served_session(socket_path, token_file=token_file)
    try:
        try:
            try:
                files = await client.read_theme_files()
            except WireError:
                raise
            except Exception as exc:
                # Raised by the session, and raised again here as its type.
                raise AttachError(
                    f"The session could not read its themes: {type(exc).__name__}: {exc}"
                ) from exc
            themes, diagnostics = parse_custom_tui_themes(files)
            set_custom_tui_themes(themes)
            app = await attached_tui_app(
                client,
                tui_settings=load_tui_settings(),
                startup_notices=tuple(diagnostic.format() for diagnostic in diagnostics),
            )
        except WireError as exc:
            raise AttachError(f"The connection to the session was lost: {exc}") from exc
        watching = asyncio.create_task(leave_when_disconnected(app, client))
        try:
            await app.run_async()
        finally:
            watching.cancel()
            await asyncio.wait({watching})
        if app.return_code == _DISCONNECTED:
            raise AttachError("The connection to the session was lost.")
    finally:
        await client.aclose()


__all__ = [
    "AttachError",
    "attached_tui_app",
    "connect_served_session",
    "leave_when_disconnected",
    "run_attached_tui",
]
