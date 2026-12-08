"""The sandbox's way out: an HTTPS proxy in a process of its own.

A sandboxed workspace has no network. With egress on, the programs in it reach
HTTPS hosts through a proxy outside it, which decides where they may go: one
program, ``tau-egress``, run in one of three modes.

- ``local``: the proxy on the user's own machine. It resolves each name the
  guest asks for, refuses every address that is not public (`policy`), and
  connects to the address it checked.
- ``relay``: on the same machine, but it resolves and dials nothing except an
  exit, by its pinned address, over mutual TLS with a short-lived certificate.
- ``exit``: the proxy at the far end of a relay, on a host of its own, which
  applies the same policy there.

Everything here is the standard library alone, and nothing imports Tau: the
program runs with an empty environment, apart from the process that holds the
user's credentials, and the exit runs it on a host with nothing else of Tau's.
See ``dev-notes/design/sandbox-egress.md``.
"""
