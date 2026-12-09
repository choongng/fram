# The sandbox's egress

A sandboxed workspace has no network (`dev-notes/design/sandbox.md`). That keeps
hostile code, such as a stranger's pull request under test, away from the user's
network, and it also means `pip install` cannot work. Egress gives the sandbox's
programs one way out, an HTTPS proxy outside the sandbox, without giving them a
network. This note explains what was added, why it is shaped the way it is, and
how to test it. The user's side is the "Installing packages: egress" section of
`website/content/guides/sandbox.md`, and the settings are in
`website/content/reference/configuration.md`.

## What was added

| Where                                       | What                                                     |
| ------------------------------------------- | -------------------------------------------------------- |
| `src/tau_egress/policy.py`                  | Where a connection may go: names before DNS, addresses after |
| `src/tau_egress/proxy.py`, `wire.py`        | The `CONNECT` proxy, its limits and its canned answers   |
| `src/tau_egress/pool.py`                    | Connections dialled into the sandbox's socket            |
| `src/tau_egress/relay.py`, `certs.py`       | The relay, the exit, and their certificates              |
| `src/tau_egress/main.py`                    | `tau-egress`: `local`, `relay`, `exit`, `init-ca`, `init-exit` |
| `src/tau_exec/egress_forwarder.py`          | In the sandbox: `127.0.0.1:4750` to the socket           |
| `src/tau_coding/sandbox/egress_settings.py` | The `sandbox.egress` setting                             |
| `src/tau_coding/sandbox/egress.py`          | Starting `tau-egress` for a container; signing its certificates |
| `src/tau_coding/sandbox/podman.py`          | The guest's proxy variables; runsc's own loopback        |

`tau_egress` is a new top-level package beside `tau_exec`, packaged wherever
`tau_exec` is. It imports the standard library alone
(`tests/test_egress_layering.py`), because it runs where nothing else of Tau's
should be: in a process with an empty environment on the user's machine, and on
an exit host.

## How it maps to Pi's design

Pi's harness does not know where its tools run; Tau's sandbox moved the tools
into a container without the harness noticing. Egress is the same kind of
change: the workspace gains a way out, and nothing in `tau_agent` or the session
knows. The harness still reaches its model provider from the user's machine, as
before; that traffic is out of egress's scope.

## The path of a connection

```text
program in the guest  --HTTPS_PROXY-->  127.0.0.1:4750 (tau-exec's forwarder)
  --/run/tau/egress, a Unix socket the guest binds-->  host pool (tau-egress)
  --local:  policy, resolve, connect
  --exit:   mutual TLS to the pinned exit IP, which applies the policy there
```

The guest binds the socket, and the host dials it, the same way Tau reaches the
executor: `runsc --host-uds=create` lets a socket made in the sandbox be a host
socket, while the sandbox can still connect to no host socket. Letting the guest
dial out (`--host-uds=open`) was rejected: it applies to every mount, so the
guest could connect to any socket that appears in the read-write project, a
database's or a container engine's. The pool keeps a few connections dialled in,
waiting for programs, and opens each through `O_PATH` so a symbolic link in the
socket directory cannot redirect it.

The forwarder listens on loopback, so the sandbox needs one. Under rootless
Podman with `--network none`, runsc copies the namespace's interfaces, whose
loopback is down, and the sandbox has none; so the container is started with
`--runtime-flag network=none`, which gives gVisor a network stack of its own
holding only loopback. That is done whatever the egress, since the sandbox's own
programs need loopback too (`workspace-ssh.md`). The daemon refuses to run when
the forwarder cannot listen.

## The policy

Before DNS: the target must be a well-formed name, not an IP literal, on port
443, and in `allow`, which has no default (`"registries"`, names, `*.name`, or
`*`). These refusals are distinct, since they depend only on the request.

After DNS, which the proxy does itself on a thread pool of its own: every
address the name resolves to must be outside IANA's special-purpose blocks and
outside every network the machine reaches other than through a default route,
read from every routing table (`/proc/net/fib_trie`, `ipv6_route`, `if_inet6`),
so a LAN, a VPN, a Tailscale or WireGuard network are all refused, as is the /64
of each global IPv6 address, which a DHCPv6 address's /128 would not show. If
the tables cannot be read, or lack `127.0.0.0/8` as every real one has, the
proxy does not start, and a later read that fails refuses every address: a proxy
that could not tell the LAN from the internet would otherwise fail open. `deny`
adds what routes cannot show, such as the router's public address, which hairpin
NAT forwards back to the LAN, and the rest of a delegated IPv6 prefix. The proxy
connects to the address it checked, not to the name again. Every outcome here, a
refused address, a missing name, an unreachable host, is one `502` sent at a
fixed floor delay, so the guest cannot use the proxy to probe.

Names are logged as the allow entry they matched, or, under `*`, as an HMAC
keyed per process, never as the guest wrote them.

## Local and exit

`local` resolves and connects from the user's machine. Every site, and the
user's resolver, sees the user's address, so it is for code the user trusts;
`untrusted: true` refuses it, and also refuses `sandbox.hostTools`, whose tools
run in Tau's process and would reach the network from the user's machine
whatever the egress mode.

`exit` is for hostile code. The proxy on the user's machine (`relay`) resolves
nothing and dials only the exit, by its IP address, checking the exit
certificate's SHA-256 pin (`tests/test_egress_relay.py` asserts there is no
`getaddrinfo` and no connection but to the exit). If the exit cannot be reached,
the guest gets the same `502`; there is no fallback.

The relay authenticates with a certificate for the attempt, the container's
name, signed by a CA in `~/.tau/sandbox/egress`. The relay makes its key and a
CSR, sends the CSR up its control pipe, and Tau signs it for `certHours` (12 by
default). The relay renews at about half the lifetime, with jitter; open streams
keep going, new ones use the new certificate. When the session ends, Tau refuses
to sign, and the certificate runs out. A stolen certificate is hours of proxy
use, and the exit's address.

Certificates come from the `openssl` command, because `cryptography` is not one
of Tau's dependencies and `ssl` cannot make keys. The CA and the exit are EC
P-256; certificates are backdated five minutes for clock skew. TLS streams
cannot be half-closed, so a tunnel with TLS on either side ends at the first
EOF, where a plain one closes one direction at a time.

## Limits

Each proxy process caps the bytes moved in a window (`maxMb` per
`windowMinutes`, then `429`), closes idle connections (`idleSeconds`), and
bounds open connections (`maxConnections`, more wait). A full window is a
warning in Tau's log and an entry in `~/.tau/sandbox/egress.log`, and the guest
sees the `429` reason in its tool output.

The guest decides how many events there are, so neither Tau's log nor its loop
may grow with them. Refusals before DNS cost the guest nothing, so the proxy
counts them and emits one `refused` event a kind every 10 seconds (and when it
stops). On Tau's side each proxy may write about 20 lines a second to
`egress.log`, with a burst of 200, and counts the rest as `dropped` on the next
line written; `ready`, `capped`, `error` and certificate events always are. The
log is opened `0600` with `O_NOFOLLOW` and moved to `egress.log.1` at 8 MiB. A
proxy that ends while its sandbox runs is a warning.

The pool dials the guest's socket again after a connection closes unused, so a
guest that accepts and closes at once would have it dial in a loop; each such
close doubles a delay, from 0.1 s to the pool's ceiling, until a connection
carries data.

The exit accepts plain TCP and starts TLS itself, so it can bound what an
unauthenticated peer holds: at most `maxConnections` (256) connections, at most
64 of them in their handshake, and 10 seconds for each handshake.

## What was left out

- Plain HTTP and anything but `CONNECT` on 443.
- Credentials for private registries.
- Checking the TLS name inside the tunnel, so a CDN that fronts an allowed name
  also fronts others.
- An exit's byte window is shared by every relay, so one sandbox can fill it for
  the others; each relay's own window is per attempt.
- An open TLS stream outlives its certificate: the exit checks it at the
  handshake.
- Multi-host wiring: workers on other machines, and their configuration.
- Host-side fetchers: Tau's own `fetch`-style tools and extension tools running
  in Tau's process reach the network from the user's machine without the proxy.
  `untrusted` refuses `hostTools`; routing such tools through the exit is future
  work.
- The router's public address and a delegated IPv6 prefix cannot be read from
  the host's routes; the user lists them in `deny`.

## How to test it

```bash
uv run pytest -q tests/test_egress_*.py tests/test_sandbox_egress*.py
```

The unit tests run the proxy, the relay and a real exit on loopback, with a fake
container whose forwarder runs in-process. `tests/test_sandbox_egress_gvisor.py`
runs on a machine set up for the sandbox, and with PyPI reachable: it installs a
package with pip through `local` mode, checks the LAN and loopback are refused,
and installs again through a `tau-egress exit` on the same machine.
