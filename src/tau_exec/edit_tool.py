"""The `edit` tool: exact text replacements in one file.

Each edit holds `oldText` and `newText`. Every `oldText` must be non-empty,
occur exactly once in the file as it was, and not overlap another edit. All of
them are checked before anything is written, so a call that fails leaves the
file as it was. The matching, the handling of line endings and byte-order
marks, and the retry of text copied from `read` output with its row prefixes
are `tau_exec.edits`, reached through `Workspace.edit_file`.

`prepare_edit_arguments` runs before the arguments are checked against the
schema. It accepts the older top-level `oldText`/`newText` form and an `edits`
list sent as a JSON string, and puts a `path` sent inside the edits where it
belongs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from tau_exec.errors import ToolInputError
from tau_exec.executor import JSONValue, TextPart, ToolCallContext, ToolOutcome, ToolSpec
from tau_exec.file_refs import HEAD_BYTES, file_refs
from tau_exec.tool_args import str_arg
from tau_exec.workspace import TextEdit

EDIT_TOOL_SPEC = ToolSpec(
    name="edit",
    label="edit",
    description=(
        "Edit a single file using exact text replacement. Every edits[].oldText must match "
        "a unique, non-overlapping region of the original file. If two changes affect the "
        "same block or nearby lines, merge them into one edit instead of emitting overlapping "
        "edits. Do not include large unchanged regions just to connect distant changes."
    ),
    prompt_snippet=(
        "Make precise file edits with exact text replacement, including multiple disjoint "
        "edits in one call"
    ),
    prompt_guidelines=(
        "Use edit for precise changes (edits[].oldText must match exactly)",
        "When changing multiple separate locations in one file, use one edit call with "
        "multiple entries in edits[] instead of multiple edit calls",
        "Each edits[].oldText is matched against the original file, not after earlier "
        "edits are applied. Do not emit overlapping or nested edits. Merge nearby "
        "changes into one edit.",
        "Keep edits[].oldText as small as possible while still being unique in the file. "
        "Do not pad with large unchanged regions.",
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to edit"},
            "edits": {
                "type": "array",
                "description": "One or more targeted replacements.",
                "items": {
                    "type": "object",
                    "properties": {
                        "oldText": {"type": "string"},
                        "newText": {"type": "string"},
                    },
                    "required": ["oldText", "newText"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["path", "edits"],
        "additionalProperties": False,
    },
    changes_workspace=True,
    has_prepare=True,
    # An edit cannot be stopped part-way, so a call is left to say what it did.
    abort_on_cancel=False,
)


async def edit(
    arguments: Mapping[str, object], ctx: ToolCallContext, *, lists_refs: bool = False
) -> ToolOutcome:
    """Run one `edit` call against the calling session's workspace."""
    prepared = prepare_edit_arguments(arguments)
    raw_path = str_arg(prepared, "path")
    edits = _edits_arg(prepared)
    result = await ctx.workspace.edit_file(raw_path, edits)
    listed: dict[str, JSONValue] = {}
    if lists_refs and not ctx.cancel.is_set():
        # The file as it now is, listed as a ref to attach. The edit is made,
        # so whatever stops the file being read back (a lost connection, a
        # cancel) only leaves it unlisted: failing the call would have the
        # model edit again.
        try:
            root = (await ctx.workspace.info()).root
            head = await ctx.workspace.read_file(result.path, limit=HEAD_BYTES)
            listed = file_refs(root, result.path, head.data, whole=len(head.data) < HEAD_BYTES)
        except Exception:
            listed = {}
    return ToolOutcome(
        content=[TextPart(f"Successfully replaced {len(edits)} block(s) in {result.path}.")],
        details={
            "path": result.path,
            "edits": len(edits),
            "diff": result.diff,
            "patch": result.patch,
            "first_changed_line": result.first_changed_line,
            **listed,
        },
    )


def prepare_edit_arguments(arguments: object) -> Mapping[str, object]:
    prepared: dict[str, object] = dict(arguments) if isinstance(arguments, Mapping) else {}
    edits_value = prepared.get("edits")
    if isinstance(edits_value, str):
        try:
            parsed = json.loads(edits_value)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, list):
            prepared["edits"] = parsed

    old_text = prepared.get("oldText")
    new_text = prepared.get("newText")
    if isinstance(old_text, str) and isinstance(new_text, str):
        edits = prepared.get("edits")
        edit_list = edits if isinstance(edits, list) else []
        prepared["edits"] = [*edit_list, {"oldText": old_text, "newText": new_text}]
        prepared.pop("oldText", None)
        prepared.pop("newText", None)
    _hoist_shared_edit_path(prepared)
    # Refused here rather than in the tool: the loop checks prepared arguments
    # against the schema before the tool runs, and its generic "missing
    # required" would not show where `path` goes.
    if "path" not in prepared:
        raise ToolInputError(_edit_without_path_error(prepared))
    edits = prepared.get("edits")
    if isinstance(edits, list):
        prepared["edits"] = [
            {key: value for key, value in item.items() if key != "path"}
            if isinstance(item, dict)
            else item
            for item in edits
        ]
    return prepared


#: The edit call's form, as the refusals of a misplaced `path` spell it out.
EDIT_FORM_EXAMPLE = '{"path": "%s", "edits": [{"oldText": "...", "newText": "..."}]}'


def _hoist_shared_edit_path(prepared: dict[str, object]) -> None:
    """Move a `path` every edit object shares to the top level, where it belongs.

    Only a call with no top-level `path`, whose edits are all objects naming the
    same one file, is changed.
    """
    edits = prepared.get("edits")
    if "path" in prepared or not isinstance(edits, list) or not edits:
        return
    if not all(isinstance(item, dict) for item in edits):
        return
    paths = {item.get("path") for item in edits if isinstance(item, dict)}
    if len(paths) != 1:
        return
    (shared,) = paths
    if not isinstance(shared, str) or not shared:
        return
    prepared["path"] = shared
    prepared["edits"] = [
        {key: value for key, value in item.items() if key != "path"}
        for item in edits
        if isinstance(item, dict)
    ]


def _edit_without_path_error(prepared: Mapping[str, object]) -> str:
    """Why an edit call has no top-level `path`, and the form that has one.

    A bare "`path` is missing" doesn't show where it goes when the path was sent
    inside `edits`, so the model tends to resend the same call.
    """
    edits = prepared.get("edits")
    items = edits if isinstance(edits, list) else []
    strays = [item for item in items if not isinstance(item, dict)]
    named = [item.get("path") for item in items if isinstance(item, dict) and "path" in item]
    if strays:
        shown = ", ".join(f"`{json.dumps(item)}`" for item in strays[:4])
        problem = (
            f"`edits` holds {len(strays)} value(s) that are not oldText/newText objects "
            f"({shown}), and the call has no top-level `path`"
        )
    elif len(set(map(str, named))) > 1:
        problem = "the edits name different files in `path`; one edit call changes one file"
    else:
        carried = ", ".join(f"`{key}`" for key in prepared) or "no arguments"
        problem = f"`path` is missing: the call carried {carried}"
    guess = next((item for item in strays if isinstance(item, str)), None)
    if guess is None:
        guess = next((item for item in named if isinstance(item, str)), "path/to/file")
    example = EDIT_FORM_EXAMPLE % guess.replace('"', '\\"')
    return (
        f"{problem}; nothing was run. Put `path` at the top level, once, beside an "
        f"`edits` list holding only oldText/newText objects: {example}"
    )


def _edits_arg(arguments: Mapping[str, object]) -> list[TextEdit]:
    value = arguments.get("edits")
    if not isinstance(value, list) or not value:
        raise ToolInputError(
            "Edit tool input is invalid. edits must contain at least one replacement."
        )

    edits: list[TextEdit] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ToolInputError(f"edits[{index}] must be an object")
        old_text = item.get("oldText")
        new_text = item.get("newText")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ToolInputError(
                f"edits[{index}].oldText and edits[{index}].newText must be strings"
            )
        edits.append(TextEdit(old_text=old_text, new_text=new_text))
    return edits


__all__ = ["EDIT_FORM_EXAMPLE", "EDIT_TOOL_SPEC", "edit", "prepare_edit_arguments"]
