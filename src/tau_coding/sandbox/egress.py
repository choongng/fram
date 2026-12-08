"""Tau's side of the sandbox's egress: one ``tau-egress`` process per container.

`EgressProcess.start` runs the proxy program (`tau_egress.main`) with an
empty environment, sends it its settings, and waits until it is ready. Then
it reads what the proxy says: each connection, each refusal, a full byte
window (a warning), and, in ``exit`` mode, requests for a certificate, which
it signs with the Tau home's authority for this container's attempt, and
for no other, until the attempt has ended. See
``dev-notes/design/sandbox-egress.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from tau_coding.sandbox.egress_settings import EgressSettings
from tau_coding.sandbox.podman import SandboxError
from tau_egress import certs

_log = logging.getLogger(__name__)

READY_SECONDS = 30.0
"""How long the proxy may take to be ready, its first certificate signed."""
STOP_SECONDS = 5.0
LOG_NAME = "egress.log"
"""Under ``<home>/sandbox``: the proxies' events and errors, one JSON line each."""
LOG_MAX_BYTES = 8 * 1024 * 1024
"""When the log is this big, it is moved to ``egress.log.1``, replacing that."""
LINES_PER_SECOND = 20.0
LINES_BURST = 200
"""How many lines each proxy may log: what the sandbox does decides how many
events there are, and beyond these they are counted, not written."""
_ALWAYS = frozenset({"ready", "capped", "error", "certificate", "csr"})
"""Events logged whatever the rate: few, and each one matters."""


def open_log(path: Path) -> IO[str]:
    """Open the log to append, readable by the user alone, moving it aside first
    if it has grown to `LOG_MAX_BYTES`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if os.lstat(path).st_size >= LOG_MAX_BYTES:
            os.replace(path, path.with_name(path.name + ".1"))
    except FileNotFoundError:
        pass
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


def authority(home: Path) -> Path:
    """Where the Tau home keeps the authority that signs its relays' certificates."""
    return home / "sandbox" / "egress"


def check(settings: EgressSettings, home: Path) -> None:
    """Refuse, before any container starts, egress that could not start."""
    if settings.mode != "exit":
        return
    ca = authority(home)
    if not (ca / certs.CA_CERT).is_file() or not (ca / certs.CA_KEY).is_file():
        raise SandboxError(
            f"sandbox.egress exit mode needs an authority in {ca}: make it with"
            f" `tau-egress init-ca {ca}`, and give the exit its {certs.CA_CERT}"
        )
    _openssl()


def _openssl() -> str:
    found = shutil.which("openssl")
    if found is None:
        raise SandboxError("sandbox.egress exit mode needs the openssl command, not found")
    return str(Path(found).resolve())


@dataclass(slots=True)
class EgressProcess:
    """A running ``tau-egress``, and the attempt it serves."""

    process: asyncio.subprocess.Process
    settings: EgressSettings
    attempt: str
    log: IO[str]
    log_path: Path
    ca: Path | None = None
    openssl: str = ""
    ended: bool = False
    signed: int = 0
    _tokens: float = LINES_BURST
    _tokens_at: float = field(default_factory=time.monotonic)
    _dropped: int = 0
    _reader: asyncio.Task[None] | None = field(default=None)
    _ready: asyncio.Future[None] | None = field(default=None)

    @classmethod
    async def start(
        cls,
        settings: EgressSettings,
        *,
        guest_socket: Path,
        state: Path,
        home: Path,
        attempt: str,
    ) -> EgressProcess:
        """Start the proxy for one container, whose forwarder binds `guest_socket`.

        `state` is a private directory of the container's, not mounted in it,
        for the relay's key. Raises `SandboxError` if it cannot start.
        """
        argv = [sys.executable, "-I", "-m", "tau_egress", settings.mode]
        ca: Path | None = None
        openssl = ""
        if settings.mode == "exit":
            check(settings, home)
            argv[-1] = "relay"
            ca = authority(home)
            openssl = _openssl()
            argv += ["--state", str(state)]
        argv += ["--guest-socket", str(guest_socket)]
        log_path = home / "sandbox" / LOG_NAME
        try:
            log = open_log(log_path)
        except OSError as error:
            raise SandboxError(f"the sandbox's egress log {log_path}: {error}") from error
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                env={},
                cwd="/",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
                limit=1024 * 1024,
            )
        except OSError as error:
            log.close()
            raise SandboxError(f"the sandbox's egress proxy did not start: {error}") from error
        egress = cls(process, settings, attempt, log, log_path, ca, openssl)
        try:
            await egress._begin(settings.proxy_config(openssl=openssl or None))
        except BaseException:
            await egress.stop()
            raise
        return egress

    async def _begin(self, config: dict[str, Any]) -> None:
        self._ready = asyncio.get_running_loop().create_future()
        self._send(config)
        self._reader = asyncio.create_task(self._read())
        try:
            async with asyncio.timeout(READY_SECONDS):
                await self._ready
        except TimeoutError:
            raise SandboxError(
                f"the sandbox's egress proxy was not ready in {READY_SECONDS:g}s"
            ) from None

    def _send(self, message: dict[str, Any]) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.is_closing():
            return
        stdin.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")

    def _note(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "csr":
            event = {"event": "csr", "id": event.get("id")}
        now = time.monotonic()
        self._tokens = min(LINES_BURST, self._tokens + (now - self._tokens_at) * LINES_PER_SECOND)
        self._tokens_at = now
        if kind not in _ALWAYS:
            if self._tokens < 1:
                self._dropped += 1
                return
            self._tokens -= 1
        if self._dropped:
            event = {**event, "dropped": self._dropped}
            self._dropped = 0
        with contextlib.suppress(OSError, ValueError):
            if os.fstat(self.log.fileno()).st_size >= LOG_MAX_BYTES:
                self.log.close()
                self.log = open_log(self.log_path)
            self.log.write(json.dumps({"attempt": self.attempt, **event}) + "\n")
            self.log.flush()

    async def _read(self) -> None:
        stdout = self.process.stdout
        assert stdout is not None
        exit_mode = self.settings.mode == "exit"
        ready = certified = False
        while line := await stdout.readline():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            self._note(event)
            kind = event.get("event")
            if kind == "csr":
                await self._sign(event)
            elif kind == "capped":
                _log.warning(
                    "the sandbox's egress carried its limit of %s MiB in %s minutes:"
                    " new connections are refused until the window moves on"
                    " (sandbox.egress.maxMb, windowMinutes)",
                    event.get("limitMb"),
                    event.get("windowMinutes"),
                )
            elif kind == "certificate" and not event.get("renewed"):
                _log.warning("the sandbox's egress certificate was not renewed")
            elif kind == "error":
                _log.error("the sandbox's egress proxy: %s", event.get("message"))
            ready = ready or kind == "ready"
            certified = certified or (kind == "certificate" and bool(event.get("renewed")))
            if ready and (certified or not exit_mode):
                self._settle(None)
        await self.process.wait()
        started = self._ready
        if (
            not self.ended
            and started is not None
            and started.done()
            and not started.cancelled()
            and started.exception() is None
        ):
            _log.warning(
                "the sandbox's egress proxy ended (status %s): the sandbox's programs"
                " cannot reach the network until a new sandbox starts; see %s",
                self.process.returncode,
                self.log_path,
            )
        self._settle(
            SandboxError(
                f"the sandbox's egress proxy ended (status {self.process.returncode});"
                f" see {self.log_path}"
            )
        )

    def _settle(self, error: BaseException | None) -> None:
        if self._ready is None or self._ready.done():
            return
        if error is None:
            self._ready.set_result(None)
        else:
            self._ready.set_exception(error)

    async def _sign(self, event: dict[str, Any]) -> None:
        ident, request = event.get("id"), event.get("request")
        if self.ended or self.ca is None or not isinstance(request, str):
            self._send({"id": ident, "refused": "the attempt has ended"})
            return
        try:
            signed = await asyncio.to_thread(
                certs.sign,
                self.ca,
                request,
                self.attempt,
                self.openssl,
                seconds=self.settings.cert_hours * 3600,
            )
        except certs.CertError as error:
            _log.warning("the sandbox's egress certificate could not be signed: %s", error)
            self._send({"id": ident, "refused": "not signed"})
            return
        if self.ended:
            self._send({"id": ident, "refused": "the attempt has ended"})
            return
        self.signed += 1
        self._send({"id": ident, "certificate": signed.pem, "notAfter": signed.not_after})

    async def stop(self) -> None:
        """End the attempt: sign nothing more, and stop the proxy."""
        self.ended = True
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            async with asyncio.timeout(STOP_SECONDS):
                await self.process.wait()
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()
        if self._reader is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._reader, STOP_SECONDS)
        self.log.close()


__all__ = ["LOG_MAX_BYTES", "LOG_NAME", "EgressProcess", "authority", "check", "open_log"]
