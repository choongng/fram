# Adapters: handing a request off to its sender's own scope

A design note for the step after the adapters base (`adapters.md`). Private to
Fram for now. Workspaces, the step after this one, are in
`adapters-workspace.md`.

## 1. The problem

A shared thread is planned as its channel (`adapters.md` section 9): its tools,
reach and memory are the channel's, whoever spoke. That keeps one member's
private data out of a shared channel, but it means a request like this cannot be
done where it is asked:

> @bot please summarise what I missed in my DMs

The work needs the sender's own reach, and later their workspace, and neither
may enter a run whose output the whole channel sees. So the thread's run hands
the request off to a scope that is the sender's alone, and the sender confirms
it there before anything starts.

## 2. What must hold

1. Work done for a person runs only in a scope whose audience is exactly that
   person, and only after that person has confirmed, in that scope, the very
   request they were shown.
2. No one can make a request look like someone else's. The person a request is
   for is the authenticated sender of a message the host delivered, mapped
   through the correlation table; never a name the model or a message gives.
3. The sender's words reach the private scope verbatim. The thread robot's
   one-line reading of them comes too, marked as its reading. The sender sees
   both before confirming, so both enter the private scope by their consent;
   neither gains anything without it.
4. Nothing flows back to the shared thread on its own.

## 3. The flow

1. **Message ids.** Each event in an envelope gets an `id` attribute,
   `<wake>.<n>`, unique in its scope. A run keeps the events it delivered by id,
   steered ones included. A run can hand off only what it delivered, so a
   resumed run, whose envelope says only that the last run stopped, cannot.
2. **The tool.** A plan names the event kinds that may be handed off,
   `hand_off=frozenset({"message", "mention"})`, and then gets the host tool
   `hand_off(message, task)`. `message` is an id; `task` is one line, at most
   200 characters. Kinds matter because `Sender` is whoever caused an event: a
   reaction or an edit by Alice may carry Bob's text.
3. **The host checks**:
   - the id is one this run delivered, of a kind the plan names, and not handed
     off already by this run;
   - the event has a sender, and the table knows `(adapter, sender.user)`;
   - the adapter offers private scopes (section 4), has one for that user, and
     it is not the scope the run is in;
   - opened, that scope's audience is exactly `{sender.user}`.

   Any failure, an adapter's own errors included, gives the model one plain
   refusal, and the reason goes to the log, so the channel does not learn why.
   It can still tell success from refusal, so whether a sender is known and
   reachable; that is the price of the feature.
4. **The pending hand-off.** The host saves it on the private scope, in
   `handoff.json`: a fresh four-character code, the user, the source scope and
   its title, the sender's text verbatim, the task, and when it was made. One
   per private scope; a newer one replaces an older one, and with it its code.
5. **The question.** The host sends, through the adapter, to the private scope:

   ```text
   You asked in #general › t1: "please summarise what I missed in my DMs"
   The robot there read it as: summarise Alice's unread direct messages
   Reply "yes k7q2" to start it here.
   ```

   If `send` fails, the pending hand-off is deleted and the model told.
6. **The answer.** When an event in that scope is routed, the host looks at the
   pending hand-off first:
   - from its user, a message or mention with text `yes <code>` (case, spaces,
     and a trailing `.` or `!` aside): the host appends a `handoff` event to the
     backlog, then deletes `handoff.json`, then wakes the scope `engaged` with
     the reply, whatever the policy would route. If the scope is running, the
     two are steered in as one envelope;
   - from its user, `yes` and some other code, or after a day: answered "that
     code is not the latest", and not routed, so the scope's robot never acts on
     a request its user did not confirm. An expired one is deleted;
   - anything else: routed as usual, and the hand-off stays pending.

   A confirmation for a run still waiting for a slot makes that run engaged.
7. **The work** is an ordinary run of the private scope, planned by its policy
   and checked by the audience rule. The host also refuses a run that carries a
   `handoff` event unless its audience is exactly that event's user. The event
   reads:

   ```text
   <adapter_event kind="handoff" sender="alice" id="4.1">
   Asked in #general › t1:
   please summarise what I missed in my DMs

   The robot there read it as:
   summarise Alice's unread direct messages
   </adapter_event>
   ```

Confirmation is the host's, not a model's. No `handoff` event exists until the
sender has typed the code of the question they read, in their own scope, so no
run can start the work on the strength of thread text. An adapter cannot report
a `handoff` event itself; the host drops one, and logs it.

**Crashes.** The `handoff` event is appended before `handoff.json` is deleted,
so a crash between the two leaves both. When the reply is read again, the host
looks for a `handoff` event with that code in the backlog and in the transcript,
since a resumed run may have delivered it meanwhile, and does not add another. A
reply reported twice after the file is gone is an ordinary message.

A hand-off whose question could not be sent is deleted only if it is still that
one, so a newer hand-off saved meanwhile survives.

## 4. The adapter's part

A second, optional protocol in `tau_exec.adapters`:

```python
@runtime_checkable
class PrivateScopes(Protocol):
    async def private_scope(self, user: str) -> ScopeRef | None: ...
    async def send(self, ref: ScopeRef, text: str) -> None: ...
```

`private_scope` returns this adapter's scope private to its user `user`, such as
the direct-message channel with them, or None; on a real platform it may open
one. `send` posts the host's text to such a scope literally, with no mentions,
markup or link previews. The host calls `send` only on a scope it got from
`private_scope` and has checked. Both take the adapter's own ids only. The host
opens the private scope to check its audience, possibly while a run of it holds
it open too; an adapter must allow that.

## 5. Not in this step

- Posting a result back to the shared thread. The person shares it.
- Hand-offs across adapters (asked on GitHub, done on Slack).
- Several pending hand-offs per person.
- Workspaces (`adapters-workspace.md`).
- Expiring a confirmed hand-off that a refused run leaves in the backlog.
- A limit on how often one thread may ask someone to confirm.

## 6. How to test it

Against the fake chat, with a correlation table:

- a hand-off asks in the sender's direct message with a code, and `yes <code>`
  there runs it with the request in the envelope, even in a declined scope;
- a bare `yes`, a wrong code, an expired hand-off, and a reply from someone else
  do not; a newer hand-off replaces an older one's code;
- a sender the table does not know, an id not delivered by the run, a kind the
  plan does not name, a second hand-off of one message, an adapter with no
  private scopes, and a private scope whose audience is not the sender are
  refused alike;
- a confirmation steered into a running scope arrives as one envelope;
- an adapter's own `handoff` event is dropped;
- a crash between appending the event and deleting the file adds no second
  event.
