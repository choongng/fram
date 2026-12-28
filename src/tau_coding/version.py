"""Package version helpers."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

PYPI_PACKAGE_NAME = "tau"
#: The installed distribution whose version this is; the fram command changes it.
_DISTRIBUTION_NAME = PYPI_PACKAGE_NAME
_UNKNOWN_VERSION = "0+unknown"


def current_version() -> str:
    """Return Tau's installed package version from package metadata."""
    try:
        return version(_DISTRIBUTION_NAME)
    except PackageNotFoundError:
        return _UNKNOWN_VERSION
