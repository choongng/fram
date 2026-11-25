"""Start the terminal UI on a session that another process serves.

`tau serve` keeps a session behind a Unix socket. This connects to it over
the binary wire and runs the TUI against the `SessionClient` at the other
end. Nothing of the session is made here: no provider, no tools, no
extensions. Leaving the TUI closes the connection and leaves the session
running for whoever attaches next.
"""

from __future__ import annotations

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
    return TauTuiApp(client, session_state=state, **options)


async def run_attached_tui(socket_path: Path, *, token_file: Path | None = None) -> None:
    """Run the TUI on the session served at `socket_path` until the person leaves it."""
    _configure_herdr_textual_mouse()
    client = await connect_served_session(socket_path, token_file=token_file)
    try:
        themes, diagnostics = parse_custom_tui_themes(await client.read_theme_files())
        set_custom_tui_themes(themes)
        app = await attached_tui_app(
            client,
            tui_settings=load_tui_settings(),
            startup_notices=tuple(diagnostic.format() for diagnostic in diagnostics),
        )
        await app.run_async()
    finally:
        await client.aclose()


__all__ = ["AttachError", "attached_tui_app", "connect_served_session", "run_attached_tui"]
