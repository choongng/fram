"""The old home of the line anchors, which moved to `tau_exec.line_anchors`.

The anchors are part of what a workspace does to a file, so they live with the
workspace. This module re-exports them so that code written against
`tau_coding.line_anchors` (an extension, say) keeps working. New code imports
from `tau_exec.line_anchors`.
"""

from tau_exec.line_anchors import (
    ANCHOR_HEX,
    WRAP_SLACK,
    WRAP_WIDTH,
    anchor_hash,
    anchored_rows,
    key,
    line_rows,
    row_line_number,
    strip_row_prefixes,
    wrap_line,
)

__all__ = [
    "ANCHOR_HEX",
    "WRAP_SLACK",
    "WRAP_WIDTH",
    "anchor_hash",
    "anchored_rows",
    "key",
    "line_rows",
    "row_line_number",
    "strip_row_prefixes",
    "wrap_line",
]
