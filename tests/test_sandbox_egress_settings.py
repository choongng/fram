"""The ``sandbox.egress`` setting: parsed, checked, and read from the Tau home alone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tau_coding.paths import TauPaths
from tau_coding.sandbox import EgressSettings
from tau_coding.shell_config import (
    ShellConfigError,
    load_shell_settings,
    shell_settings_from_json,
)

PIN = "sha256:" + "ab" * 32


def _egress(egress: object) -> EgressSettings:
    return shell_settings_from_json({"sandbox": {"egress": egress}}).sandbox.egress


def test_egress_is_off_unless_it_is_set() -> None:
    assert shell_settings_from_json({}).sandbox.egress == EgressSettings()
    assert EgressSettings().mode == "off" and not EgressSettings().on
    assert "sandbox" not in shell_settings_from_json({}).to_json()


def test_the_local_and_exit_modes_are_read_and_written_back() -> None:
    local = {"mode": "local", "allow": ["registries", "*.example.com"], "maxMb": 512}
    settings = shell_settings_from_json({"sandbox": {"egress": local}})
    assert settings.sandbox.egress.allow == ("registries", "*.example.com")
    assert settings.to_json() == {"sandbox": {"egress": local}}
    exit = {"mode": "exit", "allow": ["*"], "exit": "192.0.2.7:4750", "pin": PIN,
            "certHours": 2, "untrusted": True}  # fmt: skip
    egress = _egress(exit)
    assert (egress.exit, egress.pin, egress.cert_hours) == ("192.0.2.7:4750", PIN, 2)
    assert shell_settings_from_json({"sandbox": {"egress": exit}}).to_json() == {
        "sandbox": {"egress": exit}
    }


@pytest.mark.parametrize(
    ("egress", "said"),
    [
        ([], "sandbox.egress must be a JSON object"),
        ({"mode": "on"}, "sandbox.egress.mode must be off, local or exit"),
        ({"mode": "local"}, "sandbox.egress.allow must list what may be reached"),
        ({"mode": "local", "allow": "registries"}, "sandbox.egress.allow must be a list"),
        ({"mode": "local", "allow": ["*.com"]}, "sandbox.egress.allow:"),
        ({"mode": "local", "allow": ["10.0.0.1"]}, "sandbox.egress.allow:"),
        ({"mode": "local", "allow": ["*"], "untrusted": True}, "cannot be local when untrusted"),
        ({"mode": "exit", "allow": ["*"], "pin": PIN}, "sandbox.egress.exit:"),
        ({"mode": "exit", "allow": ["*"], "exit": "exit.example.com:4750", "pin": PIN},
         "must be an IP address"),
        ({"mode": "exit", "allow": ["*"], "exit": "192.0.2.7:4750"}, "sandbox.egress.exit:"),
        ({"mode": "exit", "allow": ["*"], "exit": "192.0.2.7:4750", "pin": "ab"}, "pin"),
        ({"maxMb": 0}, "sandbox.egress.maxMb must be a positive whole number"),
        ({"windowMinutes": 1.5}, "sandbox.egress.windowMinutes must be a positive whole"),
        ({"maxConnections": True}, "sandbox.egress.maxConnections must be a positive whole"),
        ({"idleSeconds": "5"}, "sandbox.egress.idleSeconds must be a positive number"),
        ({"certHours": 0.1}, "sandbox.egress.certHours must be from 0.25 to 168"),
        ({"untrusted": "yes"}, "sandbox.egress.untrusted must be true or false"),
        ({"proxy": "http://x"}, "sandbox.egress.proxy is not a setting"),
        ({"deny": "192.0.2.1"}, "sandbox.egress.deny must be a list"),
        ({"deny": ["router.example"]}, "sandbox.egress.deny:"),
    ],
)  # fmt: skip
def test_an_egress_setting_that_cannot_be_used_says_which_key(egress: object, said: str) -> None:
    with pytest.raises(ShellConfigError) as raised:
        _egress(egress)
    assert said in str(raised.value)


def test_the_proxy_is_given_its_settings_and_never_the_untrusted_flag() -> None:
    egress = EgressSettings(
        mode="exit", allow=("registries",), exit="192.0.2.7:4750", pin=PIN, untrusted=True
    )
    config: dict[str, Any] = egress.proxy_config(openssl="/usr/bin/openssl")
    assert config == {
        "allow": ["registries"],
        "idleSeconds": 300.0,
        "maxMb": 4096,
        "windowMinutes": 60,
        "maxConnections": 32,
        "exit": "192.0.2.7:4750",
        "pin": PIN,
        "openssl": "/usr/bin/openssl",
    }
    local = EgressSettings(mode="local", allow=("*",)).proxy_config(openssl="/usr/bin/openssl")
    assert "exit" not in local and "openssl" not in local
    denied = EgressSettings(mode="local", allow=("*",), deny=("203.0.113.7", "2001:db8::/48"))
    assert denied.proxy_config()["deny"] == ["203.0.113.7", "2001:db8::/48"]


def test_deny_is_read_and_written_back() -> None:
    egress = {"mode": "local", "allow": ["registries"], "deny": ["203.0.113.7/32"]}
    assert _egress(egress).deny == ("203.0.113.7/32",)
    assert shell_settings_from_json({"sandbox": {"egress": egress}}).to_json() == {
        "sandbox": {"egress": egress}
    }


def test_untrusted_egress_refuses_tools_in_taus_own_process() -> None:
    exit = {"mode": "exit", "allow": ["*"], "exit": "192.0.2.7:4750", "pin": PIN}
    with pytest.raises(ShellConfigError) as raised:
        shell_settings_from_json(
            {"sandbox": {"hostTools": True, "egress": {**exit, "untrusted": True}}}
        )
    assert "sandbox.hostTools cannot be true while sandbox.egress.untrusted is" in str(raised.value)
    trusted = shell_settings_from_json({"sandbox": {"hostTools": True, "egress": exit}})
    assert trusted.sandbox.host_tools


def test_a_project_cannot_turn_egress_on(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    paths = TauPaths(home=home, agents_home=tmp_path / ".agents")
    project = tmp_path / "project" / paths.project_dirname
    project.mkdir(parents=True)
    (project / "settings.json").write_text(
        json.dumps({"sandbox": {"egress": {"mode": "local", "allow": ["*"]}}})
    )
    assert load_shell_settings(paths).sandbox.egress.mode == "off"
    (home / "settings.json").write_text(
        json.dumps({"sandbox": {"egress": {"mode": "local", "allow": ["registries"]}}})
    )
    assert load_shell_settings(paths).sandbox.egress.mode == "local"
