# DeepSeek's own API

Requests to `api.deepseek.com` (the `deepseek` provider) follow DeepSeek's docs
of 2026-12-14. **None of this has been tried on the live API**: the tests in
`tests/test_deepseek_direct.py` check what is sent, not that it is accepted.

- **Output limit.** The docs name only `max_tokens`, so the limit goes there and
  not in `max_completion_tokens`.
- **Earlier reasoning.** In thinking mode, a request with tools is refused (400)
  if an earlier reply lacks `reasoning_content`. Fram replays reasoning under
  the name it came with, and a session begun on OpenRouter has `reasoning`. The
  `reasoningContentOnEveryReply` compat value, on for this provider, renames it
  and gives a reply with none an empty one. With thinking off no empty one is
  added.

The catalogs also carry `requiresReasoningContentOnAssistantMessages`, from Pi.
Nothing reads it. It is set on gateways too, so obeying it would change requests
that work today.

## To check with a key

1. The docs do not say that an empty `reasoning_content` is accepted. Send a
   session with tools in which one reply had no reasoning.
2. Begin a session on OpenRouter, switch to `deepseek:deepseek-v4-flash`, and go
   on.
3. Take a few tool calls in a row, with thinking on.
4. Check that the catalog's output limit (384,000 tokens) is accepted beside a
   long prompt: the server did not see a limit before.
5. A reply cut for looping is sent back without its reasoning, so its field is
   empty too, though it did think.

If the first fails, the server's message should say what it wants in place of
the empty text.
