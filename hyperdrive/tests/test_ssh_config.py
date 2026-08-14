"""Tests for ~/.ssh/config resolution + ProxyJump in ClusterConnection.

These cover the ssh-mode transport resolution added for laptop-driven
multi-cluster launches (see hyperdrive/connection.py). No real network is used:
proxy tests patch paramiko.SSHClient.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from hyperdrive.config import ClusterConnectionConfig
from hyperdrive.connection import ClusterConnection


SSH_CONFIG = """\
Host myalias
    HostName real.example.com
    User bob
    Port 2222
    IdentityFile ~/.ssh/id_special

Host jumpalias
    HostName bastion.example.com
    User jane
    IdentityFile ~/.ssh/id_jump

Host viajump
    HostName behind.example.com
    User bob
    ProxyJump jumpalias

Host idonly
    HostName idonly.example.com
    IdentityFile ~/.ssh/id_only
    IdentitiesOnly yes
"""


@pytest.fixture
def ssh_config_file(tmp_path):
    p = tmp_path / "config"
    p.write_text(SSH_CONFIG)
    return p


def _conn(hostname, ssh_config_file, **kw):
    cfg = ClusterConnectionConfig(mode="ssh", hostname=hostname, base_dir="/x", **kw)
    c = ClusterConnection(cfg)
    c.ssh_config_path = ssh_config_file
    return c


def test_lookup_resolves_alias(ssh_config_file):
    c = _conn("myalias", ssh_config_file)
    d = c._lookup_ssh_config("myalias")
    assert d["hostname"] == "real.example.com"
    assert d["user"] == "bob"
    assert d["port"] == "2222"
    # paramiko may or may not expanduser the identityfile depending on version.
    assert len(d["identityfile"]) == 1 and d["identityfile"][0].endswith("id_special")


def test_resolve_params_inherits_from_ssh_config(ssh_config_file):
    c = _conn("myalias", ssh_config_file)
    p = c._resolve_ssh_params()
    assert p["hostname"] == "real.example.com"
    assert p["username"] == "bob"          # $USER default -> ssh-config User wins
    assert p["port"] == 2222
    assert p["key_filename"] == [os.path.expanduser("~/.ssh/id_special")]


def test_explicit_yaml_overrides_ssh_config(ssh_config_file):
    c = _conn(
        "myalias",
        ssh_config_file,
        username="explicituser",
        port=2200,
        key_file="/explicit/key",
    )
    p = c._resolve_ssh_params()
    # hostname still resolves via ssh-config (alias is the lookup key)...
    assert p["hostname"] == "real.example.com"
    # ...but explicit user/port/key win over ssh-config values.
    assert p["username"] == "explicituser"
    assert p["port"] == 2200
    assert p["key_filename"] == ["/explicit/key"]


def test_use_ssh_config_false_uses_literal_hostname(ssh_config_file):
    c = _conn("myalias", ssh_config_file, use_ssh_config=False)
    p = c._resolve_ssh_params()
    assert p["hostname"] == "myalias"       # not resolved
    assert p.get("look_for_keys") is True   # no key -> agent/default keys
    assert "sock" not in p


def test_identities_only_disables_key_search(ssh_config_file):
    c = _conn("idonly", ssh_config_file)
    p = c._resolve_ssh_params()
    assert p["key_filename"] == [os.path.expanduser("~/.ssh/id_only")]
    assert p["look_for_keys"] is False
    assert p["allow_agent"] is False


def test_no_ssh_config_file_falls_back_to_literal(tmp_path):
    c = _conn("myalias", tmp_path / "does_not_exist")
    p = c._resolve_ssh_params()
    assert p["hostname"] == "myalias"
    assert p.get("look_for_keys") is True


def test_proxyjump_builds_sock(ssh_config_file):
    with patch("hyperdrive.connection.paramiko.SSHClient") as MockClient:
        inst = MagicMock()
        sentinel = object()
        inst.get_transport.return_value.open_channel.return_value = sentinel
        MockClient.return_value = inst

        c = _conn("viajump", ssh_config_file)
        p = c._resolve_ssh_params()

        # dest is the resolved final host; sock is the forwarded channel.
        assert p["hostname"] == "behind.example.com"
        assert p["sock"] is sentinel

        # the jump client connected to the resolved bastion as jane.
        _, kwargs = inst.connect.call_args
        assert kwargs["hostname"] == "bastion.example.com"
        assert kwargs["username"] == "jane"
        assert kwargs["key_filename"] == [os.path.expanduser("~/.ssh/id_jump")]

        # channel opened toward (dest_host, dest_port)
        inst.get_transport.return_value.open_channel.assert_called_once()
        ch_args = inst.get_transport.return_value.open_channel.call_args.args
        assert ch_args[0] == "direct-tcpip"
        assert ch_args[1] == ("behind.example.com", 22)

        # jump client is tracked for cleanup on disconnect.
        assert c._jump_clients == [inst]


def test_explicit_proxy_jump_overrides_config(ssh_config_file):
    with patch("hyperdrive.connection.paramiko.SSHClient") as MockClient:
        inst = MagicMock()
        inst.get_transport.return_value.open_channel.return_value = object()
        MockClient.return_value = inst

        # myalias has no ProxyJump in ssh-config; set one explicitly in YAML.
        c = _conn("myalias", ssh_config_file, proxy_jump="jumpalias")
        p = c._resolve_ssh_params()
        assert "sock" in p
        _, kwargs = inst.connect.call_args
        assert kwargs["hostname"] == "bastion.example.com"


def test_non_ssh_mode_ignores_ssh_config(ssh_config_file):
    cfg = ClusterConnectionConfig(mode="local", base_dir="/x")
    c = ClusterConnection(cfg)
    c.ssh_config_path = ssh_config_file
    # local mode has no hostname; resolution should not consult ssh-config.
    p = c._resolve_ssh_params()
    assert p["hostname"] in (None, "")
