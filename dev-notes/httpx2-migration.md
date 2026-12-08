# From httpx to httpx2

Tau's HTTP client is `httpx2`, Pydantic's maintained fork of `httpx` 0.28.1,
which `encode/httpx` had stopped releasing. Its API is the same as `httpx`'s
under a new name: `import httpx2`, and `httpcore2` for the transport below it.
Nothing else Tau depends on uses `httpx`, so there is one HTTP stack, and an
`import httpx` anywhere fails at once rather than mixing the two (`httpx2`
refuses an `httpx.Timeout`, for example).

## What changed besides the name

- **Certificates come from the system**, not `certifi`'s bundle: the trust store
  (`truststore`) on macOS and Windows, and on Linux OpenSSL's compiled-in CA
  paths or a common bundle file such as `/etc/ssl/certs/ca-certificates.crt`. A
  root installed system-wide, such as a corporate TLS proxy's, is now trusted. A
  Linux host or container without a CA bundle now fails every HTTPS request
  (install `ca-certificates`, or set `SSL_CERT_FILE`), and on Python 3.13 and
  later the checks are strict X.509, which some home-made certificates fail.
- **`aiter_lines` stops at 1 MiB a line** by default and raises `DecodingError`.
  A provider's event stream can carry a whole response in one event (OpenAI's
  `response.completed`, an image inline), so provider streams pass
  `max_line_length=PROVIDER_LINE_LIMIT` (`tau_ai/http.py`), which is no limit:
  the provider is one Tau chose to call. The llama.cpp router lifts it too, and
  skips an event past its own bound of a million characters.
- **Logger names** are `httpx2` and `httpcore2`.
- The generic `socks://` proxy scheme is still refused, so Tau still rewrites it
  to `socks5://` (`dev-notes/architecture/socks-proxy-support.md`).

## Merging upstream Tau

Upstream still uses `httpx`. A merge that brings new `httpx` code conflicts
where it touches renamed lines, and fails to import where it does not; either
way the gates catch it. Rename what it brings (`httpx` to `httpx2`, `httpcore`
to `httpcore2`) and pass `PROVIDER_LINE_LIMIT` to any new provider stream.

## How to test

`uv run pytest -q tests/test_provider_long_lines.py` checks that an event over 1
MiB is read whole, and that `httpx2`'s default would refuse it.
