# Dialog consistency

Status: built.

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

It leaves out what does not carry over to a terminal: menu bars, window chrome,
OK buttons under a list (Enter on the highlighted row does that job), and alert
icons (a symbol's width is unreliable across terminals).

## Rules

### 1. Kinds of dialog

Each dialog is one of these kinds, and the kind decides what Escape does.

| Kind   | What it is                                         | Escape    |
| ------ | -------------------------------------------------- | --------- |
| Alert  | A question with two or three answers               | Cancels   |
| Picker | A list; Enter on a row commits that row and closes | Cancels   |
| Form   | One or more text fields, submitted once            | Cancels   |
| Editor | Multi-line text, saved with Ctrl+S                 | Cancels   |
| Panel  | Changes apply as you make them, or on closing      | Closes    |
| Viewer | Text to read; nothing to change                    | Closes    |
| Step   | One screen of a multi-screen flow, like login      | Goes back |

**Cancel** means nothing happened: the dialog leaves no trace. **Close** means
the dialog is done and what you changed stays. **Back** returns to the previous
step of the flow; in the login flow Ctrl+D closes the whole flow from any step.

The HIG's rule is that Cancel becomes Done once something has been committed. So
a list that changes anything in place, as the session picker archives and the
session tree labels, is a panel, and Escape closes it, even though Enter on a
row also commits and closes.

A binding's description is the word in that column (`Cancel`, `Close` or
`Back`), and the help line uses its verb (`Esc cancels`, `Esc closes`,
`Esc goes back`). Two help lines say more because more happens: the extensions
screen applies its switches on closing (`Esc applies and closes`; you back out
of a switch by switching it back), and the project trust prompt that runs before
Tau starts exits Tau when cancelled (`Esc exits Tau`).

### 2. Alerts

An alert is built from:

- a **title** that states the question, such as `Reset local backend?`;
- a **message** that says what will happen and anything the user should know;
- two or three **buttons**, each named for what it does (`Reset`, `Cancel`),
  never `Yes` and `No`;
- a **help line**.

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

| Key       | Meaning in a dialog                                       |
| --------- | --------------------------------------------------------- |
| Esc       | Cancel, close or go back, by the dialog's kind (rule 1)   |
| Enter     | The default action: the highlighted row or default button |
| Alt+Enter | The highlighted row's second action                       |
| Ctrl+S    | Save or submit what has been written, from any field      |
| Ctrl+D    | Close the login flow from any step                        |
| Tab       | Move to the next tab, section or button                   |
| F2        | Switch between a list's active and archived views         |
| Ctrl+O    | Show or hide tool calls (as in the transcript)            |
| Ctrl+T    | Show or hide thinking (as in the transcript)              |

Alt+Enter is the second action on a row: archive or unarchive a session, show a
skill in full in the transcript. On the main screen Alt+Enter is the other way
to send a prompt (queue it as a follow-up), so in a list it is the other thing
to do with a row. Ctrl+Enter did this job, but many terminals send Ctrl+Enter as
plain Enter, so a user trying to archive a session would resume it instead.
Ctrl+Enter stays as an alias where the terminal tells them apart. Over a dialog
with no second action Alt+Enter does nothing: it never sends the prompt hidden
behind the dialog, as it used to.

Ctrl+O and Ctrl+T are the defaults of the configurable `toggle_tool_results` and
`toggle_thinking` keybindings; dialogs read the configured key, not the default.
Ctrl+D is the default `quit` key: on the main screen it quits, and in the login
flow it closes the flow, the nearest thing to quitting a dialog. The login flow
still binds Ctrl+D itself rather than the configured `quit` key; following a
remapped `quit` there is left for later.

The session tree's tool-call switch moves from Ctrl+T, which means thinking
everywhere else, to the configured tool-output key. Ctrl+T keeps working there
for one release and is not shown. Submitting the branch summary instructions
moves from Ctrl+Enter to Ctrl+S, the key every other editor uses.

Keys a single dialog uses for its own actions, such as `L` for a label in the
session tree, are fine as long as they do not take a reserved key.

### 4. Help lines

Every dialog has one help line, written the same way:

    Enter selects · Alt+Enter archives · Esc closes

- Each entry is a key and a verb in the third person (`selects`, `closes`).
- Keys are written as `Esc`, `Enter`, `Tab`, `Space`, `Ctrl+S`, `F2`, `↑/↓`.
  Arrow keys are left out unless they do something other than move.
- Entries are separated by ` · `.
- Esc comes last.
- A status, such as `No matching skills` or `12 scoped`, comes first, as its own
  entry, in sentence case.

`key_help()` in `tau_coding.tui.dialogs` builds every help line from
`(key, verb)` pairs and any statuses, so the format lives in one place. Tests
hold the TUI to it: no string joins keys with ` - ` or spells out Escape, every
help Static takes its text from code, and Esc is the last key in each call.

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

## Audit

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
so in that mode it is a panel (`Esc closes`).

Two dialogs change kind with how they were opened: the model picker, and the
login provider picker, which is a step of the login flow but stands alone as
Logout's picker. Their help lines follow the mode. Their Escape bindings are
declared on the class, so each keeps one description (`Cancel` and `Back`). Tau
draws no footer, so the help line is the only place the verb is shown.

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
