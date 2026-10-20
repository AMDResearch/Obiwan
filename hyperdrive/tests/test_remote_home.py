# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
"""Resolution of a leading ~ in an ssh-mode base_dir (see ClusterManager._get_base_dir).

SLURM's --output takes ~ literally, so the manager resolves it against the
remote home directory before rendering the batch script.
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from hyperdrive.config import ClusterConfig, ClusterConnectionConfig
from hyperdrive.connection import ClusterConnection, expand_remote_home, is_home_relative
from hyperdrive.experiment import ExperimentConfig, ExperimentMetadata, TaskConfig
from hyperdrive.manager import ClusterManager


HOME = "/home/alice"


def _ssh_manager(base_dir, state_manager):
    cfg = ClusterConfig(
        cluster=ClusterConnectionConfig(
            mode="ssh", hostname="h", username="alice", base_dir=base_dir, remote_branch="dev"
        )
    )
    return ClusterManager(cfg, state_manager=state_manager, config_name="c")


def _fake_connection():
    conn = MagicMock()
    conn.__enter__ = Mock(return_value=conn)
    conn.__exit__ = Mock(return_value=False)
    conn.home_directory.return_value = HOME
    conn.execute_command.return_value = (0, "Submitted batch job 7", "")
    return conn


def _experiment():
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="unit-exp"),
        task=TaskConfig(script="main.py", config_name="cfg"),
    )


@pytest.mark.parametrize(
    "path, expected",
    [
        ("~", HOME),
        ("~/proj", f"{HOME}/proj"),
        ("~/proj/", f"{HOME}/proj/"),
        ("$HOME/proj", f"{HOME}/proj"),
        ("${HOME}", HOME),
        ("$HOMEDIR/proj", "$HOMEDIR/proj"),
        ("/srv/proj", "/srv/proj"),
        ("~bob/proj", "~bob/proj"),
        ("proj/~/x", "proj/~/x"),
    ],
)
def test_expand_remote_home(path, expected):
    assert expand_remote_home(path, HOME) == expected
    assert is_home_relative(path) == (path != expected)


def test_home_directory_asks_the_remote_shell():
    conn = ClusterConnection(ClusterConnectionConfig(mode="ssh", hostname="h", base_dir="~/p"))
    conn.execute_command = Mock(return_value=(0, HOME, ""))
    assert conn.home_directory() == HOME
    conn.execute_command.assert_called_once_with('printf %s "$HOME"')


def test_home_directory_refuses_a_non_absolute_answer():
    conn = ClusterConnection(ClusterConnectionConfig(mode="ssh", hostname="h", base_dir="~/p"))
    conn.execute_command = Mock(return_value=(0, "", "HOME not set"))
    with pytest.raises(RuntimeError, match="remote home directory: HOME not set"):
        conn.home_directory()


def test_tilde_base_dir_resolves_once_per_manager(state_manager):
    manager = _ssh_manager("~/proj", state_manager)
    with patch.object(manager, "_get_connection", return_value=_fake_connection()) as get_conn:
        assert manager._get_base_dir() == f"{HOME}/proj"
        assert manager._get_base_dir() == f"{HOME}/proj"
    get_conn.assert_called_once()


def test_absolute_base_dir_needs_no_connection(state_manager):
    manager = _ssh_manager("/srv/proj", state_manager)
    with patch.object(manager, "_get_connection", side_effect=AssertionError("connected")):
        assert manager._get_base_dir() == "/srv/proj"


def test_configured_value_without_connecting(state_manager):
    manager = _ssh_manager("~/proj", state_manager)
    with patch.object(manager, "_get_connection", side_effect=AssertionError("connected")):
        assert manager._get_base_dir(resolve_remote=False) == "~/proj"


@patch("hyperdrive.manager.ClusterConnection")
def test_submit_renders_resolved_paths(mock_conn_class, state_manager):
    manager = _ssh_manager("~/proj", state_manager)
    manager.git_sync = Mock(**{"sync_to_cluster.return_value": "abc", "get_current_branch.return_value": "dev"})
    manager._write_local_run_dir = Mock(return_value=Path("runs/fake"))
    conn = _fake_connection()
    mock_conn_class.return_value = conn

    job = manager.submit_experiment(_experiment())

    assert job.remote_workdir.startswith(f"{HOME}/proj/runs/")
    (script,) = [c.args[1] for c in conn.write_file.call_args_list if c.args[0].endswith("job.slurm")]
    assert f"#SBATCH --output={HOME}/proj/runs/" in script
    assert "~/proj" not in script


@patch("hyperdrive.manager.ClusterConnection")
def test_dry_run_stays_offline(mock_conn_class, state_manager):
    manager = _ssh_manager("~/proj", state_manager)
    manager.git_sync = Mock()
    manager._write_local_run_dir = Mock()

    manager.submit_experiment(_experiment(), dry_run=True)

    mock_conn_class.assert_not_called()
