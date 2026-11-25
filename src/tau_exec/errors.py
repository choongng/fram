"""Errors that cross the workspace interface."""

from __future__ import annotations


class ToolInputError(ValueError):
    """Raised when a tool receives invalid structured arguments."""


__all__ = ["ToolInputError"]
