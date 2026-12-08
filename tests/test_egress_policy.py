"""Where the sandbox's egress may go: `tau_egress.policy`."""

from __future__ import annotations

import ipaddress

import pytest

from tau_egress.policy import (
    LITERAL,
    NAME,
    NOT_ALLOWED,
    PORT,
    REGISTRIES,
    Allow,
    LocalRoutes,
    Policy,
    Refused,
    RoutesUnreadable,
    normalise_host,
    parse_deny,
    read_local_routes,
    routes_from_fib_trie,
    routes_from_if_inet6,
    routes_from_ipv6_route,
    special,
)

FIB_TRIE = """\
Main:
  +-- 0.0.0.0/0 3 0 4
     |-- 0.0.0.0
        /0 universe UNICAST
     +-- 192.168.1.0/24 2 0 2
        |-- 192.168.1.0
           /24 link UNICAST
        |-- 192.168.1.7
           /32 host LOCAL
Local:
  +-- 0.0.0.0/0 3 0 4
     +-- 127.0.0.0/8 2 0 2
        |-- 127.0.0.0
           /8 host LOCAL
     |-- 198.51.100.9
        /32 host LOCAL
Id 52:
  +-- 100.64.0.0/10 2 0 2
     |-- 100.101.102.103
        /32 link UNICAST
     |-- 44.0.0.0
        /8 link UNICAST
     |-- 0.0.0.0
        /1 universe UNICAST
"""

IPV6_ROUTE = (
    "2a01049800000000000000000000000000 40 "  # deliberately malformed (34 digits)
    "00000000000000000000000000000000 00 00000000000000000000000000000000 "
    "00000100 00000001 00000000 00000001 eth0\n"
    "2a010498000000000000000000000000 40 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 00000100 00000001 00000000 00000001 eth0\n"
    "26000000000000000000000000000000 30 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 00000100 00000001 00000000 00000001 wg0\n"
    "00000000000000000000000000000000 00 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 ffffffff 00000001 00000000 00200200 lo\n"
)

IF_INET6 = (
    "2a0104980000000102030405060708aa 02 40 00 80 eth0\n"
    "fe800000000000000000000fffe00010f 02 40 20 80 eth0\n"
)


@pytest.mark.parametrize(
    "address",
    [
        "0.1.2.3", "10.1.2.3", "100.64.0.1", "100.127.255.254", "127.0.0.1", "169.254.169.254",
        "172.16.0.1", "172.31.255.255", "192.0.0.9", "192.0.2.1", "192.88.99.1",
        "192.168.0.1", "198.18.0.1", "198.19.255.255", "198.51.100.1", "203.0.113.1",
        "224.0.0.1", "239.255.255.250", "240.0.0.1", "255.255.255.255",
        "::", "::1", "::ffff:127.0.0.1", "::ffff:8.8.8.8", "::127.0.0.1", "64:ff9b::808:808",
        "64:ff9b:1::1", "100::1", "2001::1", "2001:db8::1", "2002:7f00:1::1", "3fff::1",
        "fc00::1", "fd00:ec2::254", "fe80::1", "fec0::1", "ff02::1", "4000::1", "1::1",
    ],
)  # fmt: skip
def test_every_special_purpose_address_is_refused(address: str) -> None:
    assert special(ipaddress.ip_address(address)) is not None


@pytest.mark.parametrize("address", ["8.8.8.8", "151.101.0.223", "2a04:4e42::223", "2606:4700::1"])
def test_public_addresses_pass(address: str) -> None:
    assert special(ipaddress.ip_address(address)) is None


def test_the_routes_of_every_table_are_read_but_not_default_routes() -> None:
    found = {str(network) for network in routes_from_fib_trie(FIB_TRIE)}
    assert {
        "192.168.1.0/24", "192.168.1.7/32", "198.51.100.9/32", "100.101.102.103/32",
        "44.0.0.0/8", "0.0.0.0/0", "0.0.0.0/1", "127.0.0.0/8",
    } == found  # fmt: skip


def test_ipv6_routes_and_interface_prefixes_are_read() -> None:
    routes = {str(network) for network in routes_from_ipv6_route(IPV6_ROUTE)}
    assert routes == {"2a01:498::/64", "2600::/48", "::/0"}
    addresses = {str(network) for network in routes_from_if_inet6(IF_INET6)}
    assert "2a01:498:0:1::/64" in addresses
    assert "2a01:498:0:1:203:405:607:8aa/128" in addresses


def test_short_prefixes_are_taken_for_default_routes(tmp_path: object) -> None:
    from pathlib import Path

    proc = Path(str(tmp_path))
    (proc / "fib_trie").write_text(FIB_TRIE)
    (proc / "ipv6_route").write_text(IPV6_ROUTE)
    (proc / "if_inet6").write_text(IF_INET6)
    found = {str(network) for network in read_local_routes(proc)}
    assert "0.0.0.0/0" not in found and "0.0.0.0/1" not in found and "::/0" not in found
    assert {"44.0.0.0/8", "2600::/48", "2a01:498:0:1::/64"} <= found


def _policy(*networks: str, allow: tuple[str, ...] = ("*",)) -> Policy:
    parsed = [ipaddress.ip_network(net) for net in networks]
    return Policy(Allow.parse(allow), LocalRoutes(read=lambda: parsed))


def test_an_on_link_ipv6_prefix_is_refused() -> None:
    policy = _policy("2a01:498:0:1::/64")
    assert policy.check_address(ipaddress.ip_address("2a01:498:0:1::99")) == "on a local network"
    assert policy.check_address(ipaddress.ip_address("2a01:498:0:2::99")) is None


def test_a_public_address_routed_by_a_vpn_table_is_refused() -> None:
    policy = _policy(*(str(net) for net in routes_from_fib_trie(FIB_TRIE) if net.prefixlen >= 8))
    assert policy.check_address(ipaddress.ip_address("44.1.2.3")) == "on a local network"
    assert policy.check_address(ipaddress.ip_address("198.51.100.9")) is not None
    assert policy.check_address(ipaddress.ip_address("45.1.2.3")) is None


def test_this_hosts_own_networks_are_refused() -> None:
    policy = Policy(Allow.parse(["*"]))
    for network in read_local_routes():
        if network.version == 4 and not network.is_private:
            assert policy.check_address(network.network_address) is not None


def test_a_scoped_address_is_refused() -> None:
    assert _policy().check_address(ipaddress.ip_address("2a04:4e42::223%eth0")) == "scoped"


def test_the_routes_are_read_again_after_a_while() -> None:
    reads = []
    now = [0.0]

    def read() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
        reads.append(now[0])
        return []

    routes = LocalRoutes(read=read, clock=lambda: now[0])
    routes.covers(ipaddress.ip_address("8.8.8.8"))
    now[0] = 10.0
    routes.covers(ipaddress.ip_address("8.8.8.8"))
    now[0] = 31.0
    routes.covers(ipaddress.ip_address("8.8.8.8"))
    assert reads == [0.0, 31.0]


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.1", "0x7f.0.0.1", "0177.0.0.1", "2130706433", "0x7f000001", "[::1]",
     "::1", "fe80::1%eth0", "1.2.3.4", "10.0.0.1.", "a.b.0x10", "8.8.8.8"],
)  # fmt: skip
def test_ip_literals_are_refused_in_every_form(host: str) -> None:
    with pytest.raises(Refused) as caught:
        normalise_host(host)
    assert caught.value.kind == LITERAL


@pytest.mark.parametrize(
    "host",
    ["localhost", "printer", "nas.local", "x.localhost", "router.lan", "db.internal",
     "nas.home.arpa", "1.0.0.127.in-addr.arpa", "a..b", "-a.com", "a_b.com", "a b.com",
     "x" * 64 + ".com", ".com", "", "evil.com\r\nx"],
)  # fmt: skip
def test_names_only_a_local_network_knows_and_bad_names_are_refused(host: str) -> None:
    with pytest.raises(Refused) as caught:
        normalise_host(host)
    assert caught.value.kind == NAME


def test_names_are_normalised() -> None:
    assert normalise_host("PyPI.Org.") == "pypi.org"
    assert normalise_host("bücher.example.de") == "xn--bcher-kva.example.de"


def test_the_allow_list_is_required_and_checked_before_dns() -> None:
    assert Allow.parse([]).empty
    policy = _policy(allow=("registries", "*.example.org", "only.example.net"))
    assert policy.check_target("PyPI.org", 443) == ("pypi.org", "pypi.org")
    assert policy.check_target("a.b.example.org", 443) == ("a.b.example.org", "*.example.org")
    assert policy.check_target("only.example.net", 443)[1] == "only.example.net"
    for host in ("example.org", "evil.com", "sub.only.example.net", "pypi.org.evil.com"):
        with pytest.raises(Refused) as caught:
            policy.check_target(host, 443)
        assert caught.value.kind == NOT_ALLOWED
    assert "pypi.org" in REGISTRIES


def test_only_port_443_is_allowed() -> None:
    for port in (80, 22, 8443, 0):
        with pytest.raises(Refused) as caught:
            _policy().check_target("pypi.org", port)
        assert caught.value.kind == PORT


@pytest.mark.parametrize("entry", ["localhost", "10.0.0.1", "*.local", "a b", "*.", "**.com"])
def test_an_allow_entry_that_is_not_a_public_name_is_refused(entry: str) -> None:
    with pytest.raises(ValueError):
        Allow.parse([entry])


def test_routes_that_cannot_be_read_are_not_taken_for_none(tmp_path: object) -> None:
    from pathlib import Path

    proc = Path(str(tmp_path))
    with pytest.raises(RoutesUnreadable, match="fib_trie"):
        read_local_routes(proc)
    # Readable, but not this host's tables: every table has loopback.
    (proc / "fib_trie").write_text("Main:\n  +-- 0.0.0.0/0 3 0 4\n")
    with pytest.raises(RoutesUnreadable, match="127.0.0.0/8"):
        read_local_routes(proc)


def test_while_the_routes_cannot_be_read_every_address_is_local() -> None:
    reads = []
    now = [0.0]
    readable = [False]

    def read() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
        reads.append(now[0])
        if not readable[0]:
            raise RoutesUnreadable("hidden")
        return []

    policy = Policy(Allow.parse(["*"]), LocalRoutes(read=read, clock=lambda: now[0]))
    public = ipaddress.ip_address("151.101.0.223")
    assert policy.check_address(public) == "on a local network"
    now[0] = 1.0
    readable[0] = True
    assert policy.check_address(public) is None
    assert reads == [0.0, 1.0]


def test_a_global_ipv6_address_refuses_its_whole_64() -> None:
    # A /128 from DHCPv6: the /64 it sits in is still the user's.
    found = routes_from_if_inet6("2a0104980000000102030405060708aa 02 80 00 80 eth0\n")
    assert ipaddress.ip_network("2a01:498:0:1::/64") in found


def test_denied_networks_are_refused_after_dns() -> None:
    policy = Policy(
        Allow.parse(["*"]),
        LocalRoutes(read=list),
        deny=parse_deny(["203.0.113.7", "2001:4860:4860::/48"]),
    )
    assert policy.check_address(ipaddress.ip_address("203.0.113.7")) is not None
    assert policy.check_address(ipaddress.ip_address("151.101.0.223")) is None
    assert policy.check_address(ipaddress.ip_address("2001:4860:4860::8888")) == "denied"


@pytest.mark.parametrize("entry", ["not an address", "10.0.0.0/33", 7])
def test_a_deny_entry_that_is_not_a_network_is_refused(entry: object) -> None:
    with pytest.raises(ValueError, match="deny entry"):
        parse_deny([entry])
