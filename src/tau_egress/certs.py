"""Keys and certificates for the relay and the exit, made with the ``openssl`` command.

Three kinds:

- The certificate authority, one per Tau home (`init_ca`). Its key stays
  where Tau runs; the exit is given its certificate and accepts the relays it
  signed, and no others.
- The exit's own key and self-signed certificate (`init_exit`). Relays pin
  its SHA-256 fingerprint (`fingerprint`) and dial it by address alone.
- A relay's certificate, one per sandbox container (an attempt), valid for a
  few hours (`sign`). The relay makes its key and asks Tau to sign for it
  (`make_request`), and asks again at half its life; Tau signs only for an
  attempt that is still running.

The standard library cannot sign a certificate, so the ``openssl`` command
does, always named by its absolute path: the proxy runs with no ``PATH``.
"""

from __future__ import annotations

import hashlib
import os
import ssl
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

CA_KEY = "ca.key"
CA_CERT = "ca.pem"
EXIT_KEY = "exit.key"
EXIT_CERT = "exit.pem"

DEFAULT_HOURS = 12.0
SKEW = timedelta(minutes=5)
"""How far back a certificate's validity starts, for clocks that disagree."""

_EC = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256"]


class CertError(Exception):
    """A key or certificate could not be made."""


def _run(openssl: str, *args: str, input: bytes | None = None) -> bytes:
    if not os.path.isabs(openssl):
        raise CertError(f"openssl must be named by an absolute path, not {openssl!r}")
    try:
        ran = subprocess.run(
            [openssl, *args], input=input, capture_output=True, check=False, env={}, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CertError(f"openssl could not be run: {error}") from error
    if ran.returncode != 0:
        said = ran.stderr.decode(errors="replace").strip()[-400:]
        raise CertError(f"openssl {args[0]} failed: {said}")
    return ran.stdout


def _private(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)


def fingerprint(der: bytes) -> str:
    """How a relay pins the exit's certificate: ``sha256:`` and the hex digest."""
    return "sha256:" + hashlib.sha256(der).hexdigest()


def pem_fingerprint(path: Path) -> str:
    return fingerprint(ssl.PEM_cert_to_DER_cert(path.read_text()))


def init_ca(directory: Path, openssl: str, *, name: str = "sandbox egress authority") -> Path:
    """Make the authority's key and certificate in `directory`, if they are not
    there. Returns the certificate's path: the file the exit is given."""
    _private(directory)
    cert = directory / CA_CERT
    if cert.exists():
        return cert
    _run(
        openssl, "req", "-x509", "-new", *_EC, "-nodes", "-days", "3650",
        "-keyout", str(directory / CA_KEY), "-out", str(cert), "-subj", f"/CN={name}",
        "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign",
    )  # fmt: skip
    (directory / CA_KEY).chmod(0o600)
    return cert


def init_exit(directory: Path, openssl: str) -> str:
    """Make the exit's key and certificate in `directory`, if they are not
    there. Returns the fingerprint relays pin."""
    _private(directory)
    cert = directory / EXIT_CERT
    if not cert.exists():
        _run(
            openssl, "req", "-x509", "-new", *_EC, "-nodes", "-days", "3650",
            "-keyout", str(directory / EXIT_KEY), "-out", str(cert),
            "-subj", "/CN=tau-egress-exit",
            "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "extendedKeyUsage=serverAuth",
        )  # fmt: skip
        (directory / EXIT_KEY).chmod(0o600)
    return pem_fingerprint(cert)


def make_request(directory: Path, openssl: str) -> tuple[Path, str]:
    """Make a fresh key in `directory` and a signing request for it.

    Returns the key's path and the request, in PEM. The request names no
    one: the authority names the certificate for the attempt it signs for.
    """
    _private(directory)
    handle, name = tempfile.mkstemp(prefix="key-", suffix=".pem", dir=directory)
    os.close(handle)
    key = Path(name)
    request = _run(
        openssl, "req", "-new", *_EC, "-nodes", "-keyout", str(key), "-subj", "/CN=relay"
    )
    key.chmod(0o600)
    return key, request.decode("ascii")


@dataclass(frozen=True, slots=True)
class Signed:
    """A relay's certificate, in PEM, and when it ends, in seconds since the epoch."""

    pem: str
    not_after: float


_CA_CONFIG = """\
[ca]
default_ca = egress
[egress]
database = {directory}/index.txt
new_certs_dir = {directory}
rand_serial = yes
default_md = sha256
policy = anything
unique_subject = no
copy_extensions = none
x509_extensions = client
[anything]
commonName = supplied
[client]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = clientAuth
"""


def _asn1(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%d%H%M%SZ")


def sign(
    ca: Path,
    request: str,
    attempt: str,
    openssl: str,
    *,
    seconds: float = DEFAULT_HOURS * 3600,
    now: datetime | None = None,
) -> Signed:
    """Sign `request` for `attempt` with the authority in `ca`, valid for `seconds`.

    The certificate names `attempt`, whatever the request said, so that the
    exit's log names the attempt each connection came from.
    """
    if not attempt.replace("-", "").replace("_", "").isalnum():
        raise CertError(f"{attempt!r} is not an attempt's name")
    start = (now or datetime.now(UTC)).replace(microsecond=0)
    end = start + timedelta(seconds=seconds)
    with tempfile.TemporaryDirectory(prefix="tau-egress-sign-") as scratch:
        work = Path(scratch)
        (work / "index.txt").write_text("")
        (work / "ca.cnf").write_text(_CA_CONFIG.format(directory=work))
        (work / "request.pem").write_text(request)
        _run(
            openssl, "ca", "-batch", "-notext", "-config", str(work / "ca.cnf"),
            "-cert", str(ca / CA_CERT), "-keyfile", str(ca / CA_KEY),
            "-in", str(work / "request.pem"), "-out", str(work / "cert.pem"),
            "-subj", f"/CN={attempt}",
            "-startdate", _asn1(start - SKEW), "-enddate", _asn1(end),
        )  # fmt: skip
        pem = (work / "cert.pem").read_text()
    return Signed(pem, end.timestamp())


__all__ = [
    "CA_CERT",
    "CA_KEY",
    "DEFAULT_HOURS",
    "EXIT_CERT",
    "EXIT_KEY",
    "CertError",
    "Signed",
    "fingerprint",
    "init_ca",
    "init_exit",
    "make_request",
    "pem_fingerprint",
    "sign",
]
