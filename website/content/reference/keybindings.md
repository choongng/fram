---
title: Keyboard shortcuts
description: Default keys for the Tau TUI, and how to remap them.
---

These are the default keys in the interactive [TUI](/guides/tui/). Run
`/hotkeys` in-session to see them, and remap them in `~/.tau/tui.json` (see
[Configuration](/reference/configuration/#tui-settings)).

## Prompting

| Key | Action |
| --- | --- |
| `Enter` | Accept a highlighted non-file completion; otherwise submit the prompt exactly as typed (including `@` file-reference text). A suggested command value with none of it typed is accepted only after choosing it with the arrow keys. |
| `Ctrl+J` | Insert a newline |
| `Esc` | Cancel the active run |
| `Enter` (while running) | Queue text as steering for the current run |
| `/queue <prompt>` | Queue a follow-up that waits until the run would stop (a command, not a key) |
| `Up` (empty prompt, running) | Edit the most recently queued follow-up |

## Navigation & pickers

| Key | Action |
| --- | --- |
| `Ctrl+K` | Open the command palette |
| `Ctrl+R` | Open the session picker |
| `Tab` | Accept any highlighted completion, including `@` file references |
| `Down` / `Up` | Move through completions |
| `Ctrl+E` (in `/prompts`) | Edit the selected prompt template |
| `Ctrl+S` (while editing a prompt template) | Save and reload resources |

## Models & thinking

| Key | Action |
| --- | --- |
| `Ctrl+P` | Cycle starred models forward (star them in `/model`) |
| `Shift+Ctrl+P` | Cycle starred models backward |
| `Shift+Tab` | Cycle the thinking mode |
| `Ctrl+T` | Toggle display of thinking/reasoning tokens |
| `Ctrl+B` | Show or hide the session sidebar (session-only, like `/sidebar`) |

## Output & session

| Key | Action |
| --- | --- |
| `Ctrl+O` | Toggle exact tool commands and full output (vs. compact previews) |
| `PgUp` / `PgDn` | Page the transcript, even while the prompt has focus |
| `Ctrl+C` | Clear the prompt input |
| `Ctrl+D` | Quit |
| `Ctrl+Z` | Suspend to the shell; `fg` resumes (not supported on Windows) |
| `Ctrl+_` or `Ctrl+/` | Undo in the prompt and text editors (`Ctrl+Y` redoes) |

## Dialogs

These keys mean the same thing in every dialog. Every dialog ends in a row of
buttons, and every button can be clicked or reached with `Tab`; the help line at
the foot of a dialog names the keys its buttons do not show.

| Key | Action |
| --- | --- |
| `Enter` | Press the default (rightmost) button: commit, run the highlighted row's action, or open what it leads to; on a group in the Models tree, open or close it. It never changes a value. In the settings list, where each row is its own control, it opens or edits the highlighted row, and finishes an inline edit |
| `Esc` | Press the cancel button: `Cancel`, so nothing changes; `Close`, keeping what you did; or `Back` one step in the login flow |
| `Space` | Change the highlighted row in place: switch a setting or an extension, tick a model's `Starred` box. In the settings list it opens or edits any other row, as `Enter` does |
| `←` / `→` | Choose among the highlighted row's values (a setting's choices, a model's default thinking level); in the session picker, move between projects and sessions; on the buttons, move between them |
| `Delete` | In the settings list, return the highlighted setting to its default; `Backspace` does the same |
| `Ctrl+S` | Save or submit what you have written; apply the extensions screen |
| `Ctrl+D` | Close the login flow from any step (always Ctrl+D, even if `quit` is remapped) |
| `Tab` | Move to the next field or section, and last to the buttons, where `▸` marks the button `Enter` or `Space` presses; `Shift+Tab` goes back. In an alert, the next button. Tab never chooses a row |
| `Ctrl+F` (in the session picker) | Switch between active and archived sessions |
| `Ctrl+O` | Show or hide tool calls in the session tree |

In the session picker's archived view, `Enter` restores the session and resumes
it; the `Unarchive` button only restores it. The extensions screen holds your
changes until `Apply`, and `Esc` throws them away; the Models dialog saves each
change as you make it. In the settings list a click on a switch's or a choice's
value changes it.

The session tree follows a remapped `toggle_tool_results` key.

> [!NOTE] Remapping
> Keys use Textual's syntax (`ctrl+k`, `shift+tab`, `down`, `f2`, …). Tau rejects
> unknown names, empty keys, and duplicate assignments so mistakes fail early. A
> `tui.json` that gives another action a key now used by a default, such as
> `ctrl+b`, `ctrl+j` or `ctrl+z`, is rejected until one of the two is remapped. Any
> key you don't set keeps its default. `Ctrl+B` is also tmux's prefix, where only
> `Ctrl+B Ctrl+B` reaches Tau, so tmux users may prefer another `"toggle_sidebar"`
> key in `~/.tau/tui.json`. To insert newlines with a different key, set
> `insert_newline`:
>
> ```json
> {
>   "keybindings": {
>     "insert_newline": "f2"
>   }
> }
> ```
