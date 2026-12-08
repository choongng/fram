"""The session's executor in a rootless Podman container under gVisor.

A session started with ``--workspace sandbox`` runs its tools in a container
with no network, a read-only root, capped memory, CPU, processes and ``/tmp``,
and only the project directory mounted writable, at ``/workspace``. Tau
reaches the executor in it over a Unix socket, through the same attach path
as a ``tau-exec`` daemon of its own, and starts nothing outside the sandbox
when it cannot be used. See ``dev-notes/design/sandbox.md``.
"""

from tau_coding.sandbox.egress_settings import EgressSettings
from tau_coding.sandbox.executor import start_sandbox, workspace_id, workspace_token_key
from tau_coding.sandbox.podman import SandboxError, SandboxSettings, default_image

__all__ = [
    "EgressSettings",
    "SandboxError",
    "SandboxSettings",
    "default_image",
    "start_sandbox",
    "workspace_id",
    "workspace_token_key",
]
