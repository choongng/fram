# run_tool: an extension runs its tool for the person

## What was added

`ExtensionContext.run_tool(name, arguments)` runs a tool that an extension
registered, outside any turn, and returns its `AgentToolResult`. Nothing is
added to the conversation. An extension that answers a prompt itself can run its
own tool this way and show the result with `send_custom_message`.

## Why

`!` runs `bash` for the person without asking the model. An extension that adds
its own prompt prefix needs the same thing for its own tools. Calling the tool's
function directly would skip what the session gives a call: the workspace, the
environment, the model hints, and the hooks other extensions put around every
call.

## How it works

- `ExtensionRuntime.run_extension_tool` looks the tool up among the extension
  tools. A name no extension registered raises `KeyError`; built-in tools are
  not offered.
- The call takes the steps a model's call takes in `tau_agent/loop.py`. The
  tool's `prepare_arguments` runs, and the result is checked against the tool's
  parameters. Then the call goes through `_hooked_call`, the same function
  `_wrap_tool` wraps every composed tool in: `tool_call` hooks may change or
  block it, and `tool_result` hooks see the result. A hook that asks the person
  to confirm a call therefore asks for these calls too.
- A model reads a blocked call or bad arguments as an error result. Here they
  raise `ToolReportedError`, as an error result does, so the caller handles one
  exception for every way the call can fail.
- An executor tool runs through the proxy the loop calls, with the session's
  workspace, environment and model hints.
- Cancelling the awaiting task sets the call's cancel signal. The tool has
  `CANCEL_GRACE_SECONDS` to end, then its task is cancelled, and a tool still
  running as long again after that is abandoned. This is the bound a proxied
  tool's call has, applied to a tool that runs in the loop's process too.

## How it maps to Pi

Pi's `!` runs a shell command for the person, outside the agent loop. `run_tool`
gives an extension the same for its own tools.

## How to test it

`uv run pytest tests/test_prompt_cells.py -k run_tool` covers the result, the
errors, the hooks, prepared and checked arguments, and cancelling a loop tool
and a proxied tool.
