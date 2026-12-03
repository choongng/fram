"""Optional provider capability: restart a prompt cache entry's lifetime."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tau_agent.messages import AgentMessage, Usage
from tau_agent.tools import AgentTool


@runtime_checkable
class PromptCacheRefresher(Protocol):
    """A provider that can resend a request just to read its cached prefix.

    A long-lived session uses it to keep its cache from expiring while it
    waits on its user; see ``dev-notes/design/idle-prompt-cache.md``.
    """

    async def refresh_prompt_cache(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        cache_ttl: str,
    ) -> Usage | None:
        """Send the request these arguments make, stopping as its reply starts.

        ``cache_ttl`` is the lifetime the original request's cache entries were
        written with, as its reply's usage records it: a request that asks for
        another lifetime writes the prefix instead of reading it.

        Returns the request's usage (``cache_read`` is what was kept warm,
        ``cache_write`` what had to be written), or None when it failed.
        """
        ...
