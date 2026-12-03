# Dialog consistency

Status: built, both rounds. The second round (buttons, Enter and the Models
dialog) departed from this note in places; see "As built" at the end.

The TUI has 29 modal screens and a sidebar editor. They were written one at a
time, and each made its own choices about what Escape is called, which choice
starts highlighted, how the help line is written and which key does what. The
settings list (`settings-and-command-args.md`) is the newest and the most
careful, and the older dialogs drift from it and from each other.

This note borrows the two core ideas of the 1990s Macintosh Human Interface
Guidelines and applies them to Tau's dialogs:

1. **Consistency.** A key, a word or a layout means one thing everywhere. Once a
   user has learned a dialog they have learned them all.
2. **Dialog construction.** Every dialog is built from the same parts: a
   statement of the situation, buttons named for what they do, one safe default,
   and a Cancel that has no effect.

It leaves out what does not carry over to a terminal: menu bars, window chrome
and alert icons (a symbol's width is unreliable across terminals).

The first round (rules 1 to 6) left buttons to alerts, on the reasoning that
Enter on a highlighted row does a button's job. That lost three things the
Macintosh gets from its buttons: a user sees what a dialog can do without
reading a muted help line, can finish it with the mouse, and can see which
action Enter will take. The second round (rules 7 and 8) puts a row of buttons
on every dialog and stops Enter from doing two kinds of thing.

## Rules

### 1. Kinds of dialog

Each dialog is one of these kinds, and the kind decides what Escape does.

| Kind   | What it is                                         | Escape    |
| ------ | -------------------------------------------------- | --------- |
| Alert  | A question with two or three answers               | Cancels   |
| Picker | A list; Enter on a row commits that row and closes | Cancels   |
| Form   | Fields or switches, applied once by a button       | Cancels   |
| Editor | Multi-line text, saved with Ctrl+S                 | Cancels   |
| Panel  | Changes apply as you make them, or on closing      | Closes    |
| Viewer | Text to read; nothing to change                    | Closes    |
| Step   | One screen of a multi-screen flow, like login      | Cancels   |

**Cancel** means nothing happened: the dialog leaves no trace. **Close** means
the dialog is done and what you changed stays. On a step Escape cancels the
whole flow, as in a CUA wizard or a Mac sheet. **Back** is a button beside
Cancel, shown only when the step has a step before it, and returns there; a step
opened on its own, such as `/login custom`, has none. (The branch summary's
instructions, reached from the session tree, still go back with Escape.)

The HIG's rule is that Cancel becomes Done once something has been committed. So
a list that changes anything in place, as the session picker archives and the
session tree labels, is a panel, and Escape closes it, even though Enter on a
row also commits and closes.

A binding's description is the word in that column (`Cancel`, `Close` or
`Back`), and so is the button Escape presses (rule 7). The project trust prompt
that runs before Tau starts says more because more happens: cancelling it exits
Tau (`Esc exits Tau`).

### 2. Alerts

An alert is built from:

- a **title** that states the question, such as `Reset local backend?`;
- a **message** that says what will happen and anything the user should know;
- two or three **buttons**, each named for what it does (`Reset`, `Cancel`),
  never `Yes` and `No`.

Each button has a role:

- The **default** button starts highlighted and is what Enter does. It is the
  safe answer or the likely one.
- The **cancel** button is what Escape does. It has no effect.
- A **destructive** button, one that removes or overwrites something, is never
  the default and is drawn in the error colour. When the confirmed action is
  destructive, the highlight starts on Cancel. "Don't Save" is the exception, as
  on the Macintosh: it loses only edits the alert has just named, and colouring
  it would make the everyday save-on-close look like a warning.

The buttons sit in one row at the bottom right: the confirming button rightmost
and Cancel to its left. The positions stay fixed and only the starting highlight
moves, so a destructive alert looks like any other with Cancel lit. Left and
Right, Tab and Shift+Tab, and Up and Down move between the buttons.

An alert holds two or three buttons, on one line. A question with more answers,
or answers too long to share the line, is a list. Backends ask their questions
through `LocalConfirmationRequest`, which allows any number of answers of any
length; two or three that fit are drawn as an alert and any others as a list, so
the backend's question decides the kind.

One component, `ChoiceDialog` in `tau_coding.tui.dialogs`, draws every alert, so
these rules are written once.

### 3. Keys

A key means the same thing in every dialog. These are reserved:

| Key       | Meaning in a dialog                                            |
| --------- | -------------------------------------------------------------- |
| Esc       | Cancel, close or go back, by the dialog's kind (rule 1)        |
| Enter     | Press the default button: commit, or open (rule 8)             |
| Space     | Change the highlighted row in place: switch, tick or star      |
| ←/→       | Choose among the highlighted row's values (rule 8)             |
| Ctrl+S    | Save: an editor's default button                               |
| Tab       | Move to the next field, section or the button row              |
| Ctrl+F    | Switch the session picker between active and archived          |
| Ctrl+O    | Show or hide tool calls (as in the transcript)                 |
| Ctrl+T    | Show or hide thinking (as in the transcript)                   |

No key Tau gives is an F-key or an Alt combination. Many laptops do not send
F-keys without Fn, and tmux, window managers and terminals take Alt combinations
for themselves, so a key built on either may never reach Tau. (Ctrl+Enter is out
for a like reason: many terminals send it as plain Enter.) A row's second
action, such as archiving a session or showing a skill in full, is a button,
which Tab reaches (rule 7); it used to be Alt+Enter. The session picker's other
view moves from F2 to Ctrl+F, which it takes before the search field's own
Ctrl+F. The Alt word moves in the prompt stay, unshown, as aliases of the Ctrl
ones.

This departs from Pi, whose Alt+Enter queues a follow-up. In Tau, Enter while
the agent runs steers it, and `/queue <prompt>` queues a follow-up; there is no
key for it. Ctrl+Q was considered and refused, since in many programs it quits.

Ctrl+O and Ctrl+T are the defaults of the configurable `toggle_tool_results` and
`toggle_thinking` keybindings; dialogs read the configured key, not the default.
Ctrl+D is the default `quit` key, and on the main screen it quits. A dialog
gives it no meaning; in a text field it deletes the character after the cursor.
The login flow used to take it to close the flow, which Escape now does.

The session tree's tool-call switch moves from Ctrl+T, which means thinking
everywhere else, to the configured tool-output key. Ctrl+T keeps working there
for one release and is not shown. Submitting the branch summary instructions
moves from Ctrl+Enter to Ctrl+S, the key every other editor uses.

Keys a single dialog uses for its own actions, such as `L` for a label in the
session tree, are fine as long as they do not take a reserved key.

### 4. Help lines

A dialog has one help line for the keys its buttons do not show, written the
same way everywhere; an alert, whose buttons are all it has, has none:

    12 starred · Ctrl+S applies · Ctrl+F shows archived

- Each entry is a key and a verb in the third person (`selects`, `closes`).
- Keys are written as `Esc`, `Enter`, `Tab`, `Space`, `Ctrl+S`, `↑/↓`. Arrow
  keys are left out unless they do something other than move.
- Entries are separated by ` · `.
- A status, such as `No matching skills` or `12 starred`, comes first, as its
  own entry, in sentence case.
- Enter and Esc are left out where the dialog has buttons (rule 7): the
  highlighted button is what Enter does and the cancel button is what Escape
  does. Every other key stays, even one that also has a button.

`key_help()` in `tau_coding.tui.dialogs` builds every help line from
`(key, verb)` pairs and any statuses, so the format lives in one place. Tests
hold the TUI to it: no string joins keys with ` - ` or spells out Escape, every
help Static takes its text from code, and no help line names Enter or Esc where
the dialog has a button row.

### 5. Ellipsis

An action that needs more information from the user before it acts ends with
`…`, as the HIG's `Save As…` does: `C branches with instructions…`, `L labels…`.
An action that only opens another screen, or acts at once, has none.

A key that toggles names what pressing it does next, as a `Show`/`Hide` menu
item does: `Ctrl+L shows times`, then `Ctrl+L hides times`.

### 6. Titles and colour

Titles are in sentence case with no final full stop: `Session tree`, not
`Session Tree`. An alert's title may end with a question mark.

Dialogs take their colours from the theme's variables (`$tau-chrome-background`,
`$tau-border`, `$tau-muted-text`, and so on), never from literal colours, so
they follow the theme the user picked.

### 7. Buttons

Every dialog ends with a row of buttons at the bottom right, as an alert does
(rule 2), and the button roles are the same:

- The **default** button is rightmost and starts highlighted, and Enter presses
  it from anywhere in the dialog. (In a destructive alert the confirming button
  is rightmost and the highlight starts on Cancel, rule 2.) In a multi-line
  editor Enter types a new line, so Ctrl+S presses it there.
- The **cancel** button is named for the dialog's kind (`Cancel`, `Close` or
  `Back`, rule 1), and Escape presses it.
- Any other button sits between them. Tab reaches it, and a key of its own,
  where it has one, is in the help line (`Ctrl+S` for Done).

Buttons are named for what they do (`Save`, `Resume`, `Apply`, `Use Model`),
never `OK`. The row at the bottom is for the dialog as a whole: its cancel
button and the buttons that commit the dialog, the default and any other way to
finish with the highlighted row (`Branch with Summary` beside `Branch`). Their
labels never change with the row, as a menu item's never do. A button that does
nothing for the highlighted row, or with the list empty, is dimmed rather than
renamed, and Enter does nothing then, save on a row that holds others, such as a
project or a group of models, which Enter opens as a tree opens a folder. A
viewer with nothing to open has one button, `Close`, which is the default as
well as the cancel button.

A command on the highlighted row alone, one that leaves the dialog open, is not
in that row. It sits just under the list in a row of its own, `item_buttons`, or
in the row's detail pane: the prompt templates' `Edit…`, the session picker's
`Archive`, the session tree's `Label…`, the Models dialog's `Starred` box. Its
buttons are plain, so it draws no default, and it is its own stop in the Tab
order, between the list and the dialog's buttons. While it has the focus the
dialog's default gives up its highlight, so the dialog shows one default at a
time. Keys that only change what the list shows (archived sessions, timestamps,
tool calls) have no button; they stay in the help line.

A list whose rows are controls in their own right, as the settings list's are,
has no default button: Enter acts on the row itself, and the one button,
`Close`, is drawn as a default only while the Tab focus is on it. A row's own
buttons belong beside the row, as the inline edit's `Cancel` and `Apply` do.

Every button can be clicked, and every button can be reached from the keyboard.
The button row is the last stop in a dialog's Tab order, after its fields and
sections, and Shift+Tab goes back. While the row has the focus, ←/→ move a mark
across the buttons, passing over dimmed ones, and Enter or Space presses the
marked one. The mark is a pointer on the left, `▸Cancel`, and the default's
highlight moves with it, as in Windows' Common User Access: while the row has
the focus there is one highlighted button, and it is the one Enter presses. (At
first the highlight stayed on the default, so two buttons looked chosen and the
highlighted one was not what Enter pressed.) When the focus leaves the row the
mark and the highlight go back to the default, which Enter presses from anywhere
else in the dialog. In an alert the row is all there is, so it has the focus
from the start and Tab moves the mark as ← and → do.

Tab never presses or chooses anything. In a picker it used to choose the
highlighted row, as completing a prompt does; now it only moves on, as it does
everywhere else in the dialog.

`ButtonRow` in `tau_coding.tui.dialogs` draws every row, the alert's included.

### 8. Enter commits or opens

Enter presses the default button, so it does one kind of thing: it commits the
dialog, runs the highlighted row's action, or opens what the row leads to. It
never changes a row's value and leaves the dialog open. Changing a value has its
own keys:

- **Space** changes the highlighted row: switches an extension, ticks a setting
  or the Models dialog's `Starred` box.
- **←/→** choose among the row's values, as for the thinking level. In a list of
  two columns, like the session picker's projects and sessions, they move
  between the columns instead.
- A row's second action, such as archiving a session, is a button (rule 3).

Two things keep Enter where it is. An inline edit, like the settings list's text
rows, is a one-field form inside the row, and Enter finishes it. A drop-down
field opens on Enter, which is opening what the field leads to.

A form with one field, like a login's key or an OAuth code, dims its default
button while the field is empty, so Enter does nothing until there is something
to submit. A form with several fields saves from any field: Tab moves to the
next field and Enter presses the default button. The form's check runs as it
does now, and a required field left empty is refused with the field marked, as a
field that fails the check is. Enter no longer moves to the next field, so the
help line says `Tab moves to the next field`.

A dialog whose switches used to apply as they were switched now holds them until
its default button is pressed, and its cancel button throws them away. That
makes the dialog a form, not a panel: Escape cancels.

## Audit, first round

What each dialog does now, and what changes. "Esc" is the binding's description;
"help" is what the help line says Escape does. Every help line also moves to
`key_help()` (rule 4), which the table does not repeat.

| Dialog                       | Kind   | Now                                                 | Change                                                |
| ---------------------------- | ------ | --------------------------------------------------- | ----------------------------------------------------- |
| `ExtensionSelectScreen`      | Picker | Esc Cancel, help cancels                            |                                                       |
| `ExtensionConfirmScreen`     | Alert  | `Yes`/`No` list, `Yes` highlighted                  | `ChoiceDialog`; `ui.confirm` names its button (below) |
| `ExtensionInputScreen`       | Form   | Esc Cancel                                          |                                                       |
| `ExtensionEditorScreen`      | Editor | Ctrl+S submits                                      |                                                       |
| `ToolsReferenceScreen`       | Viewer | Esc Close; its search input's Esc says Cancel       | Input's Esc says Close                                |
| `PromptTemplatePickerScreen` | Picker | Esc Cancel, help closes                             | `Esc cancels`                                         |
| `PromptTemplateEditorScreen` | Editor | Help "returns without saving"                       | `Esc cancels`                                         |
| `SidebarFileEditor`          | Panel  | Esc Close; saves with Ctrl+S                        |                                                       |
| `SessionPickerScreen`        | Panel  | Esc Cancel, help closes; Ctrl+Enter archives        | Esc Close; Alt+Enter archives                         |
| `SkillPickerScreen`          | Picker | Help closes, or no Esc; Ctrl+Enter shows full skill | `Esc cancels`; Alt+Enter shows full skill             |
| `TreePickerScreen`           | Panel  | `Session Tree`; Ctrl+T tool calls; `Esc close`      | `Session tree`; tool-output key; ellipses; Esc Close  |
| `BranchSummaryInstructions…` | Step   | Ctrl+Enter submits; Esc Cancel                      | Ctrl+S submits; Esc Back, `Esc goes back`             |
| `CommandOutputScreen`        | Viewer | Enter or Esc closes                                 |                                                       |
| `LoginMethodPickerScreen`    | Step   | First step; Esc Cancel; help `Escape/Ctrl+D closes` | `Esc cancels`                                         |
| `LoginProviderPickerScreen`  | Step   | Esc Cancel returning back; help closes              | Esc Back, `Esc goes back`; as Logout's picker cancels |
| `CustomProviderLoginScreen`  | Step   | Esc Back, Ctrl+D Close                              |                                                       |
| `LoginScreen`                | Step   | Esc Back, Ctrl+D Close                              |                                                       |
| `OAuthLoginScreen`           | Step   | Esc Back, Ctrl+D Close                              |                                                       |
| `ThemePickerScreen`          | Picker | Esc Cancel, help closes                             | `Esc cancels`                                         |
| `ExtensionsScreen`           | Panel  | Esc Close, applies on closing                       |                                                       |
| `ModelPickerScreen`          | Picker | No Esc in help; lower-case status                   | Esc by mode (below); status in sentence case          |
| `LocalBackendPickerScreen`   | Picker | Esc Cancel, help closes                             | `Esc cancels`                                         |
| `LocalBackendScreen`         | Panel  | Esc Close                                           |                                                       |
| `LocalConfigureScreen`       | Form   | Help `Enter advances/saves`                         |                                                       |
| `LocalConfirmScreen`         | Alert  | `Yes`/`No` list, `No` highlighted                   | `ChoiceDialog`: `Cancel` and destructive `Reset`      |
| `LocalChoiceConfirmScreen`   | Alert  | Backend's answers as a list                         | `ChoiceDialog` for up to three answers (rule 2)       |
| `LocalSearchResultsScreen`   | Picker | Esc Cancel                                          |                                                       |
| `LocalModelActionScreen`     | Form   | Esc Cancel                                          |                                                       |
| `SettingsScreen`             | Panel  | Esc Close                                           |                                                       |
| `ProjectTrustScreen`         | Alert  | Literal colours; `Escape exits Tau` standalone      | Theme variables; `Esc exits Tau`                      |

The sidebar file editor saves in place with Ctrl+S and stays open, so once it
has saved, Escape no longer undoes anything: it is a panel and Escape closes it,
by the Cancel-becomes-Done rule. With unsaved edits, though, closing throws them
away, so Escape over a changed buffer first asks "Save changes to AGENTS.md?"
with Don't Save, Cancel and Save, Save being the default.

The model picker is two dialogs in one. Choosing the active model is a picker
(`Esc cancels`). Editing the scoped models toggles rows in place and stays open,
so in that mode it is a panel (`Esc closes`). The second round replaces both
with one Models dialog, a form.

Two dialogs change kind with how they were opened: the model picker, and the
login provider picker, which is a step of the login flow but stands alone as
Logout's picker. Their help lines follow the mode. Their Escape bindings are
declared on the class, so each keeps one description (`Cancel` and `Back`). Tau
draws no footer, so the help line is the only place the verb is shown.

## The Models dialog

`/model` and `/scoped-models` opened one screen class with two titles, the same
list, and two meanings for Enter: in one it chose the active model, in the other
it added or removed a scoped model and stayed open. They are now one dialog,
`Models`, and `/scoped-models` is gone.

```
Models
┌ Search models ──────────────────────┐
│ ▼ Starred · Ctrl+P cycles these     │  Claude Opus 5.5
│ ├ ★ ● anthropic:claude-opus-5-5     │  anthropic
│ └ ★   llama:qwen3-coder             │
│ ▼ anthropic                         │  [x] Starred
│ ├ ★ ● claude-opus-5-5               │  Default thinking  ‹ medium ›
│ ├     claude-sonnet-5-5             │
│ └     claude-haiku-5-5              │  Context   1,000,000
│ ▶ llama                             │  Output    128,000
│ ▶ openai                            │  Input     text, image
│                                     │  Cost      $5 in · $25 out
└─────────────────────────────────────┘
                                          Close   Use Model
12 starred · Tab moves to details
```

- **The tree** holds every model of every usable provider, as `/model` did, in a
  group for each provider, after a `Starred` group of the models Ctrl+P cycles
  through. A starred model is in both, so the provider's group still lists all
  its models. `★` marks a starred model and `●` the active one. A starred model
  of a stable dynamic provider that the provider no longer lists stays, marked
  unavailable; the session already drops other unavailable starred models. The
  Starred group and the active model's provider start open. A search opens every
  group with a match and leaves out the others; clearing it restores the groups
  as the user left them. Enter on a group's header opens or closes it, and the
  default button is dimmed there. With nothing starred there is no Starred
  group.
- **The detail pane** follows the highlighted model: its name, provider, whether
  it is starred, its default thinking level, its context window and output
  limit, what it takes as input, and its price per million tokens when the
  catalog has one. Tab moves into the pane and back. In the pane ↑/↓ move
  between the two controls, Space ticks `Starred` and ←/→ choose the default
  thinking level. A model with one thinking level, or none, shows the level and
  offers no choice.
- **Starring from the list.** The search field has the focus, and model names
  have spaces, so Space types a space there. Tab moves into the pane, where
  Space ticks `Starred`, and Shift+Tab comes back.
- **Buttons.** `Use Model` switches to the highlighted model and closes; it is
  dimmed on an unavailable model and on a group. `Close` (Escape) keeps the
  active model. However the dialog was opened, `Use Model` is the default.
- **Kind.** The dialog saves each star and default as it is made, so it is a
  panel (rule 8): Escape closes.
- **Narrow terminals.** Under 90 columns the pane sits below the list.

Stars and thinking defaults are saved as they are made, one at a time in the
order made, by the app, so a save made just before the dialog closes still
lands. Saving a star reads the session's starred models afresh and calls
`toggle_scoped_model` only when the star differs from what the dialog asks, so a
list that changed while the dialog was open is not flipped the wrong way. A
model the session cannot star (a dynamic provider that does not keep stable
references, a session that saves no provider settings) has its `Starred` box
dimmed, from a `can_star` field on `ModelInfo`, which is false also for a model
the session cannot use, since `toggle_scoped_model` refuses those. If a save is
still refused, the dialog puts the control back and a notice names the refusal;
if the dialog has closed meanwhile, an alert names it.

**Default thinking** is the level a session uses for a model when it has no
other level to keep: a session that starts on the model starts there. A switch
keeps the current level when the new model offers it; when it does not, the
switch today falls to the provider's default, and step 7 makes it use the
model's default first, passing it to `_coerced_thinking_level` at both switch
sites in `session.py`. The control is dimmed where the default cannot be kept: a
dynamic provider, which has no `thinking_defaults`, or a session that saves no
provider settings. Tau keeps the default per model in `providers.json`
(`thinking_defaults`). The TUI's Shift+Tab and settings list change the current
level without writing it; only a committed change from an RPC client does. The
label says `Default` so that it is not taken for the current level. `ModelInfo`,
which `describe_models` returns, gains the model's thinking levels, its default
and `can_star`, and the session gains `set_thinking_default(choice, level)` on
the client and the wire, to write a default without making the model active.

Measured speed and a written description of the model would fit the pane, but
neither reaches the frontend today: the speed is in the model profile on the
session's machine and the catalog has no description. They are left for later.

### Starred, not scoped

The UI calls these models **starred**: the Model row's count, the tree's marks
and group, and the help lines. Pi calls them scoped models, and Tau keeps Pi's
name where it is stored or sent, so a configuration file and the session API
stay as they are: the `scoped_models` key in `providers.json`, and
`toggle_scoped_model` and `cycle_scoped_model` on the session and the session
wire.

Pi opens its scoped-models editor with `/scoped-models`. Tau drops that command,
and its two-word form `/scoped models`, and edits stars in the Models dialog, a
deviation the TUI guide, the slash-command reference and the packaged docs under
`src/tau_coding/data/docs/` note. The providers-and-models and local-inference
guides, which tell the reader to press Space in the `/model` picker, and the
`/help` text in `commands.py` change with them. The settings row
`Ctrl+P rotation` goes: the Model row opens the one dialog and shows the starred
count, `openai:gpt-5.4 · 3 starred`, so there is one way into the model list.

## Audit, second round

What each dialog's buttons are, from left to right with the default last, and
what Enter does where it changes. Keys other than Enter and Escape stay in the
help line.

| Dialog                       | Kind   | Buttons                         | Enter and Space                          |
| ---------------------------- | ------ | ------------------------------- | ---------------------------------------- |
| `ExtensionSelectScreen`      | Picker | Cancel · Select                 |                                          |
| `ExtensionInputScreen`       | Form   | Cancel · Submit                 |                                          |
| `ExtensionEditorScreen`      | Editor | Cancel · Submit                 |                                          |
| `ToolsReferenceScreen`       | Viewer | Close · Open                    | A viewer with something to open          |
| `PromptTemplatePickerScreen` | Picker | Cancel · Insert                 | `Edit…` sits under the list              |
| `PromptTemplateEditorScreen` | Editor | Cancel · Save                   |                                          |
| `SidebarFileEditor`          | Panel  | Close · Save                    |                                          |
| `SessionPickerScreen`        | Panel  | Close · Resume                  | `Archive` and `Unarchive` sit under the  |
|                              |        |                                 | list, the one the view has no use for    |
|                              |        |                                 | dimmed. Archived view: Enter resumes,    |
|                              |        |                                 | not unarchives. On a project row         |
|                              |        |                                 | `Resume` is dimmed and Enter opens its   |
|                              |        |                                 | sessions                                 |
| `SkillPickerScreen`          | Picker | Cancel · Show Full · Insert     | The highlighted skill's description      |
|                              |        |                                 | shows under the list; F1 opened it       |
| `TreePickerScreen`           | Panel  | Close · Branch with Summary ·   | `Label…` sits under the list: it leaves  |
|                              |        | Branch                          | the tree open                            |
| `BranchSummaryInstructions…` | Step   | Back · Branch                   |                                          |
| `CommandOutputScreen`        | Viewer | Close                           |                                          |
| `LoginProviderPickerScreen`  | Step   | Cancel · Continue               | The flow's first step: one list, a row   |
|                              |        |                                 | per way in, Other last; the method       |
|                              |        |                                 | picker before it is gone                 |
| `CustomProviderLoginScreen`  | Step   | Cancel · Back · Add             | Add dimmed until the form can be saved;  |
|                              |        |                                 | Enter adds, or goes to the field that    |
|                              |        |                                 | needs something; Back only after a step  |
| `LoginScreen`                | Step   | Cancel · Back · Save            | Dimmed while the key is empty; Back only |
|                              |        |                                 | after a step                             |
| `OAuthLoginScreen`           | Step   | Cancel · Back · Submit Code     | Dimmed while the code is empty; Back     |
|                              |        |                                 | only after a step                        |
| `ThemePickerScreen`          | Picker | Cancel · Use Theme              |                                          |
| `ExtensionsScreen`           | Form   | Cancel · Apply                  | Space switches; Enter applies and closes |
| `ModelsScreen`               | Panel  | Close · Use Model               | The Models dialog (above)                |
| `LocalBackendPickerScreen`   | Picker | Cancel · Open                   |                                          |
| `LocalBackendScreen`         | Panel  | Close                           | Each model and action row is a command   |
|                              |        |                                 | that Enter or a click runs; the help     |
|                              |        |                                 | line names what Enter does on the row    |
| `LocalConfigureScreen`       | Form   | Cancel · Save                   | Saves from any field but a drop-down     |
| `LocalChoiceConfirmScreen`   | Picker | Cancel · Choose                 |                                          |
| `LocalSearchResultsScreen`   | Picker | Cancel · Continue               |                                          |
| `LocalModelActionScreen`     | Form   | Cancel · Continue               | Dimmed while the field is empty          |
| `SettingsScreen`             | Panel  | Close                           | Each row is its own control: Enter opens |
|                              |        |                                 | or edits it, Space or ←/→ change a       |
|                              |        |                                 | switch or choice. An inline edit shows   |
|                              |        |                                 | its own Cancel · Apply beside the input  |

Alerts (`ChoiceDialog`, `ProjectTrustScreen`) keep their rows.

## The login flow

`/login` used to ask for a method (Subscription / OAuth, API key, or custom)
before it showed a provider, so finding a provider meant knowing first how it
signs in, and Back walked through a screen the user had chosen nothing on. It
now opens one list, `Add provider`, with a row for each way into each provider,
such as `Anthropic — API key` and `Anthropic — sign in with your account`, and
with `Other (OpenAI-compatible)…` last. Every row leads to exactly one step, and
Back from that step returns to the list with its row highlighted. Other stays in
the list whatever the search, since an unlisted name is what it is for.

The OAuth step shows its code field only while the flow asks for one, as
Anthropic's and OpenAI's pasted-code fallback does. GitHub Copilot's device
login has nothing to type once the domain is answered, so it shows no field.

The custom provider form, titled `Add an API endpoint` as its Settings row is,
puts a label beside each field and asks only for what it cannot work out:

- **Name**, as it is shown. The id used in commands and config is derived from
  it (`Nebius AI Studio` is `nebius-ai-studio`) and shown under the field; the
  separate id and display-name fields are gone.
- **URL**, **Models** (separated by commas) and **API key**.
- **Default**, a choice among the models listed, changed with ←/→. It starts on
  the first, where it used to be typed again and checked against the list.
- **Key variable**, optional. Left empty it is derived from the id
  (`NEBIUS_AI_STUDIO_API_KEY`), which its placeholder shows.

Add is dimmed until the form can be saved. A field not yet filled in is not
named as a problem; a value the check refuses, such as a built-in provider's
name, is named under the fields as it is typed, and its field is marked. The
help line keeps its instruction. Enter adds from any field once Add is enabled,
and otherwise moves to the field the check is waiting on.

## Confirmations from extensions

`context.ui.confirm(title, message)` gets two optional keywords:

    await ctx.ui.confirm(
        "Delete branch?",
        "The branch and its summaries are removed.",
        confirm_label="Delete",
        destructive=True,
    )

`confirm_label` names the confirming button; without it the button reads `OK`.
`destructive=True` starts the highlight on Cancel and draws the confirming
button in the error colour.

The keywords reach the frontend three ways:

- **In process.** The extension API forwards a keyword to the `UiBridge` only
  when the extension set it, so a bridge written before these keywords existed
  keeps working for every call that does not use them.
- **RPC.** The `extension_ui_request` record for `confirm` gains optional
  `confirmLabel` and `destructive` fields, sent only when set. A client that
  does not know them ignores them and shows its own confirmation.
- **Session wire.** Both ends of the session wire run the same Tau (a peer of
  another version is refused with `version_mismatch`), so
  `FrontendCalls.confirm` simply gains the two arguments; there is no older peer
  to allow for.

## How it maps to Pi

Pi's TUI has the same dialogs behind `ctx.ui`: `select`, `confirm`, `input` and
`editor`, and Tau's `UiBridge` mirrors them. Pi's `confirm` takes a title, a
message and options for a signal and a timeout; it has no button label or
destructive flag. `confirm_label` and `destructive`, in Python and as
`confirmLabel` and `destructive` on the RPC record, are Tau additions. An
extension that uses them still runs under Pi's RPC protocol, whose clients
ignore the extra fields. The rest of this note changes only how Tau's TUI draws
its dialogs, which Pi leaves to each frontend.

Pi's `/scoped-models` command has no counterpart in Tau: the Models dialog stars
models instead, and the UI says starred where Pi says scoped. The stored and
wire names stay Pi's (see "Starred, not scoped").

## Order of work

Each step is one commit, apart from the code and its documentation.

1. This note.
2. `tau_coding.tui.dialogs`: `ChoiceDialog` and `key_help()`. The local backend
   confirmations move to `ChoiceDialog`.
3. `ui.confirm` gains `confirm_label` and `destructive`, and the extension
   confirmation moves to `ChoiceDialog`.
4. The reserved keys: Alt+Enter for second actions, the tree's tool-output key,
   the branch summary's Ctrl+S.
5. Escape: each dialog's binding and help line say what rule 1 gives its kind.
6. Help lines through `key_help()`, with a test that no help line is written
   another way.
7. Titles, ellipses and theme colours.
8. The TUI guide, the keybindings reference and the extensions guide.

A test reads every dialog's bindings, and those of the inputs inside it, and
checks that Escape is described as `Cancel`, `Close` or `Back`.

### Second round

All done; the commit for each step follows it.

1. This note. (`d7c4d9530`)
2. `ButtonRow` in `tau_coding.tui.dialogs`, drawn by every alert. (`494ad2e53`)
3. Buttons on forms, editors and steps; a form saves from any field.
   (`0078fbd95`)
4. Buttons on pickers and viewers. (`c9f5d2843`)
5. Buttons on panels, with their Enter changes, one commit per panel: the
   session picker (`65c209b22`), the session tree (`8ec88cbaf`), the settings
   list (`49409eac2`), the local backend screen (`5b3a02788`) and the sidebar
   editor (`17f279975`).
6. The extensions screen becomes a form: Space switches, Apply applies.
   (`e4e9fab20`, `06988a8f2`)
7. The session: `ModelInfo` gains thinking levels, the default and `can_star`;
   `set_thinking_default` writes a default, on the client and the wire; a switch
   to a model that does not offer the current level uses its default.
   (`1f20764b0`)
8. The Models dialog; `/scoped-models` and `/scoped models` go, and the settings
   row becomes `Starred models`. The packaged docs changed with it.
   (`cca8c6ac9`)
9. The TUI guide, the keybindings reference, the slash-command reference, the
   providers, local-inference and configuration pages, with the deviation from
   Pi. (This docs commit.)

## As built

Where the second round departed from the note above:

- **The default thinking control** cycles `not set` and then the model's levels.
  The note did not say how to clear a default; saving `not set` clears it, and
  the provider's default applies again.
- **Space and ←/→ do one thing each.** In the Models dialog's pane Space acts
  only on `Starred` and ←/→ only on `Default thinking`, so no key changes the
  other control. A model unstarred in the dialog keeps its row in the Starred
  group until the dialog closes, so starring again cannot reach a different
  model.
- **A tree, not a list with a starred view.** The first build listed every model
  flat, with F2 to show the starred ones only, and a `Starred models` settings
  row that opened that view. Rule 3 drops F-keys, and two ways into one list
  that showed it two ways were one too many, so the list became a Textual `Tree`
  with the Starred group first. The search field keeps the focus and passes Up
  and Down to the tree, as it did to the list.
- **Changes are saved as they are made.** The first build held them in the
  dialog, a form with `Cancel`, `Done` (Ctrl+S) and `Use Model`, and applied
  them after it closed. That put a button for the pane's controls in the row of
  buttons for the dialog, where a row's buttons should only close it, so the
  dialog now saves each change at once, as a control panel does, and `Done`
  goes. A refusal is named in a notice and undone, or, once the dialog has
  closed, in an alert with `Open Models` and `Close` (an alert needs two
  buttons).
- **`Use Model` keeps its name.** On a group's header it read `Expand` or
  `Collapse`; a button whose name follows the row confuses what the dialog's
  buttons are for, so it is dimmed there and Enter opens the group.
- **When the models' settings cannot be read**, the dialog still works: the
  catalog refresh runs anyway, starring follows the session's own permission,
  and the default control is dimmed. A refresh re-reads every model, and saves
  pending for a model the refresh removed are dropped.
- **The session picker restores before it resumes.** Only the active index
  resumes, so Enter in the archived view unarchives the session and then resumes
  it. If the picker closed or was covered meanwhile, the restore stands and
  nothing resumes.
- **The extensions form judges success by re-read state.** A row counts as
  switched when the extension ends in the wanted state, read back from the
  session, so one switched elsewhere meanwhile is not an error. Refused rows
  stay marked with the reason and the screen stays open.

Left for later:

- At 80x16 and below, some dialogs do not fit: their buttons can fall outside
  the box. The fit tests cover 80x20 and up.
- Pressing Enter quickly on a settings list's text row can reopen the edit just
  finished.
- The Models dialog's pane has no speed or description yet.
