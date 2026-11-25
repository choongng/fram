"""Add a small, host-framed status section to Tau's TUI sidebar.

The count is kept beside the model's loop, where turns end. The sidebar is
drawn by the frontend. The two halves talk over the extension event bus, in
plain data, so they keep working when they are not in one process.
"""

from tau_coding.extensions import ExtensionContext, FrontendAPI, LoopAPI

TURNS_CHANNEL = "sidebar_status:turns"


def setup_loop(tau: LoopAPI) -> None:
    """Count completed turns and publish the count; `None` ends the session."""
    turn_count = 0

    def on_session_start(event: object, context: ExtensionContext) -> None:
        nonlocal turn_count
        del event, context
        turn_count = 0
        tau.events.emit(TURNS_CHANNEL, turn_count)

    def on_turn_end(event: object, context: ExtensionContext) -> None:
        nonlocal turn_count
        del event, context
        turn_count += 1
        tau.events.emit(TURNS_CHANNEL, turn_count)

    def on_session_shutdown(event: object, context: ExtensionContext) -> None:
        del event, context
        tau.events.emit(TURNS_CHANNEL, None)

    tau.on("session_start", on_session_start)
    tau.on("turn_end", on_turn_end)
    tau.on("session_shutdown", on_session_shutdown)


def setup_frontend(tau: FrontendAPI) -> None:
    """Show the published count when the active frontend has a sidebar."""

    def show(turn_count: object) -> None:
        sidebar = tau.ui.sidebar
        if turn_count is None:
            sidebar.remove_section("turns")
        elif sidebar.supported:
            sidebar.set_section(
                "turns",
                title="extension status",
                content=[f"[green]{turn_count}[/green] completed turns"],
            )

    tau.events.on(TURNS_CHANNEL, show)
