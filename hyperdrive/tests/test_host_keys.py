# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
"""Host-key verification for ssh-mode connections (see hyperdrive/connection.py).

Hyperdrive follows ~/.ssh/config: StrictHostKeyChecking decides what happens to
a server with no recorded key, and leaving it unset refuses the server. No real
network is used; connection tests patch paramiko.SSHClient.
"""

from unittest.mock import MagicMock, patch

import paramiko
import pytest

from hyperdrive.config import ClusterConnectionConfig
from hyperdrive.connection import (
    ClusterConnection,
    _RecordNewHost,
    _RejectUnknownHost,
    _apply_host_key_policy,
)


SSH_CONFIG = """\
Host strict
    HostName strict.example.com
    UserKnownHostsFile {kh}

Host viajump
    HostName behind.example.com
    ProxyJump jumphost
    UserKnownHostsFile {kh}

Host jumphost
    HostName bastion.example.com
    StrictHostKeyChecking accept-new
    UserKnownHostsFile {kh}
"""


@pytest.fixture
def key():
    return paramiko.ECDSAKey.generate()


@pytest.fixture
def ssh_config_file(tmp_path):
    p = tmp_path / "config"
    p.write_text(SSH_CONFIG.format(kh=tmp_path / "known_hosts"))
    return p


def _conn(hostname, ssh_config_file, **kw):
    cfg = ClusterConnectionConfig(mode="ssh", hostname=hostname, base_dir="/x", **kw)
    c = ClusterConnection(cfg)
    c.ssh_config_path = ssh_config_file
    return c


def _policy_for(ssh_cfg):
    client = MagicMock()
    _apply_host_key_policy(client, ssh_cfg, "myalias")
    (policy,), _ = client.set_missing_host_key_policy.call_args
    return policy


def test_unknown_host_is_refused_by_default(tmp_path, key):
    policy = _policy_for({"userknownhostsfile": str(tmp_path / "known_hosts")})
    assert isinstance(policy, _RejectUnknownHost)
    with pytest.raises(paramiko.SSHException, match=r"run `ssh myalias` once"):
        policy.missing_host_key(paramiko.SSHClient(), "real.example.com", key)


@pytest.mark.parametrize("mode", ["yes", "ask", "YES", "not-a-mode"])
def test_strict_ask_and_unrecognized_values_refuse(tmp_path, mode):
    policy = _policy_for(
        {"stricthostkeychecking": mode, "userknownhostsfile": str(tmp_path / "kh")}
    )
    assert isinstance(policy, _RejectUnknownHost)


@pytest.mark.parametrize("mode", ["accept-new", "no", "off"])
def test_accept_new_and_no_record_the_key(tmp_path, key, mode):
    known_hosts = tmp_path / "ssh" / "known_hosts"
    policy = _policy_for(
        {"stricthostkeychecking": mode, "userknownhostsfile": str(known_hosts)}
    )
    assert isinstance(policy, _RecordNewHost)

    client = paramiko.SSHClient()
    policy.missing_host_key(client, "[real.example.com]:2222", key)

    assert known_hosts.read_text() == (
        f"[real.example.com]:2222 {key.get_name()} {key.get_base64()}\n"
    )
    assert client.get_host_keys().lookup("[real.example.com]:2222")[key.get_name()] == key


def test_recorded_name_is_hashed_when_configured(tmp_path, key):
    known_hosts = tmp_path / "known_hosts"
    policy = _policy_for(
        {
            "stricthostkeychecking": "accept-new",
            "hashknownhosts": "yes",
            "userknownhostsfile": str(known_hosts),
        }
    )
    policy.missing_host_key(paramiko.SSHClient(), "real.example.com", key)
    line = known_hosts.read_text()
    assert line.startswith("|1|")
    assert "real.example.com" not in line


def test_recording_keeps_an_unterminated_last_line_intact(tmp_path, key):
    known_hosts = tmp_path / "known_hosts"
    known_hosts.write_text("other.example.com ssh-ed25519 AAAA")
    policy = _policy_for(
        {"stricthostkeychecking": "accept-new", "userknownhostsfile": str(known_hosts)}
    )
    policy.missing_host_key(paramiko.SSHClient(), "real.example.com", key)
    lines = known_hosts.read_text().splitlines()
    assert lines[0] == "other.example.com ssh-ed25519 AAAA"
    assert lines[1].startswith("real.example.com ")


def test_known_hosts_files_named_in_ssh_config_are_loaded(tmp_path):
    first, spaced = tmp_path / "a", tmp_path / "b c"
    first.write_text("")
    spaced.write_text("")
    missing = tmp_path / "missing"
    client = MagicMock()
    _apply_host_key_policy(
        client, {"userknownhostsfile": f'{first} "{spaced}" {missing}'}, "myalias"
    )
    loaded = [c.args[0] for c in client.load_system_host_keys.call_args_list]
    assert str(first) in loaded
    assert str(spaced) in loaded
    assert str(missing) not in loaded


def test_connect_refuses_unknown_hosts(ssh_config_file):
    with patch("hyperdrive.connection.paramiko.SSHClient") as MockClient:
        inst = MagicMock()
        MockClient.return_value = inst
        _conn("strict", ssh_config_file).connect()
    (policy,), _ = inst.set_missing_host_key_policy.call_args
    assert isinstance(policy, _RejectUnknownHost)
    assert policy.alias == "strict"


def test_host_keys_are_verified_without_ssh_config(ssh_config_file):
    with patch("hyperdrive.connection.paramiko.SSHClient") as MockClient:
        inst = MagicMock()
        MockClient.return_value = inst
        _conn("strict", ssh_config_file, use_ssh_config=False).connect()
    (policy,), _ = inst.set_missing_host_key_policy.call_args
    assert isinstance(policy, _RejectUnknownHost)


def test_jump_host_follows_its_own_ssh_config_entry(ssh_config_file):
    main, jump = MagicMock(), MagicMock()
    with patch("hyperdrive.connection.paramiko.SSHClient", side_effect=[main, jump]):
        _conn("viajump", ssh_config_file).connect()
    (main_policy,), _ = main.set_missing_host_key_policy.call_args
    (jump_policy,), _ = jump.set_missing_host_key_policy.call_args
    assert isinstance(main_policy, _RejectUnknownHost)
    assert isinstance(jump_policy, _RecordNewHost)


def test_refusal_reaches_the_user_with_the_fix(ssh_config_file, key):
    with patch("hyperdrive.connection.paramiko.SSHClient") as MockClient:
        inst = MagicMock()
        MockClient.return_value = inst

        def connect(**kwargs):
            (policy,), _ = inst.set_missing_host_key_policy.call_args
            policy.missing_host_key(inst, kwargs["hostname"], key)

        inst.connect.side_effect = connect
        with pytest.raises(
            ConnectionError, match=r"strict\.example\.com is not known; run `ssh strict` once"
        ):
            _conn("strict", ssh_config_file).connect()
