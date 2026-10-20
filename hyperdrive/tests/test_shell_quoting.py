# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
"""Quoting of values hyperdrive interpolates into shell commands and scripts.

Remote commands go through a login shell, and the batch script and launcher
are shell scripts, so every path, ID, override, and display string has to
reach the shell as a literal. Where it matters these tests run the generated
shell through bash in a scratch directory and check that nothing executed.
"""

import os
import shlex
import shutil
import subprocess
from unittest.mock import MagicMock, Mock

import pytest

from hyperdrive.config import ClusterConnectionConfig
from hyperdrive.connection import ClusterConnection, quote_remote_path
from hyperdrive.experiment import ExperimentConfig, ExperimentMetadata, ResourceOverrides, TaskConfig
from hyperdrive.job import ClusterJob
from hyperdrive.manager import ClusterManager
from hyperdrive.state import JobType

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

HOSTILE_PATHS = [
    "/srv/a b",
    "/srv/it's",
    "/srv/$(touch pwned)",
    "/srv/`touch pwned`",
    "/srv/a;touch pwned",
    "/srv/*",
    '/srv/"q"',
]


def _bash(script, cwd, home="/home/alice"):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": home}
    return subprocess.run(
        ["bash", "-c", script], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout


def _ssh_connection():
    conn = ClusterConnection(ClusterConnectionConfig(mode="ssh", hostname="h", base_dir="/srv"))
    conn._connected = True
    conn.client = MagicMock()
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = 0
    stdout.read.return_value = b""
    stderr = MagicMock()
    stderr.read.return_value = b""
    conn.client.exec_command.return_value = (MagicMock(), stdout, stderr)
    return conn


@needs_bash
@pytest.mark.parametrize("path", HOSTILE_PATHS)
def test_quoted_paths_reach_the_shell_literally(tmp_path, path):
    assert _bash(f"printf %s {quote_remote_path(path)}", tmp_path) == path
    assert not (tmp_path / "pwned").exists()


@needs_bash
@pytest.mark.parametrize(
    "path, expected",
    [("~/proj/a b", "/home/alice/proj/a b"), ("$HOME/x y", "/home/alice/x y"), ("${HOME}", "/home/alice")],
)
def test_home_prefix_stays_expandable(tmp_path, path, expected):
    assert _bash(f"printf %s {quote_remote_path(path)}", tmp_path) == expected


@needs_bash
def test_build_command_passes_every_override_through_literally(tmp_path):
    overrides = [
        "seed=1",
        "prompt=a|b",
        "caption=`touch pwned`",
        "glob=*.png",
        "redirect=a>pwned",
        "quote=it's",
        'quoted="A cat"',
        "~model.drop",
        "+model.extra=1",
    ]
    exp = ExperimentConfig(
        experiment=ExperimentMetadata(name="q"),
        task=TaskConfig(script="main.py", config_name="cfg", overrides=overrides),
    )
    cmd = exp.build_command(output_dir="/runs/x")

    expected = ["main.py", "--config-name=cfg", *overrides, "output_dir=/runs/x"]
    assert shlex.split(cmd)[1:] == expected
    assert " seed=1 " in cmd
    echoed = _bash("printf '%s\\n' " + cmd.split(" ", 1)[1], tmp_path)
    assert echoed.splitlines() == expected
    assert list(tmp_path.iterdir()) == []


def test_get_logs_quotes_paths_and_coerces_the_count(test_config, state_manager):
    job = ClusterJob("j", JobType.EXPERIMENT, test_config, state_manager,
                     slurm_job_id="42", remote_workdir="/srv/a b/runs/1")
    conn = Mock()
    conn.execute_command.return_value = (0, "out", "")

    job.get_logs(conn, tail_lines=20)

    assert [c.args[0] for c in conn.execute_command.call_args_list] == [
        "tail -n 20 '/srv/a b/runs/1/slurm-42.out'",
        "tail -n 20 '/srv/a b/runs/1/slurm-42.err'",
    ]


def test_get_logs_never_runs_a_non_numeric_count(test_config, state_manager):
    job = ClusterJob("j", JobType.EXPERIMENT, test_config, state_manager,
                     slurm_job_id="42", remote_workdir="/srv/runs/1")
    conn = Mock()

    logs = job.get_logs(conn, tail_lines="5; touch pwned")

    conn.execute_command.assert_not_called()
    assert logs == {"stdout": "", "stderr": ""}


def test_ssh_commands_quote_the_working_directory():
    conn = _ssh_connection()
    conn.execute_command("ls", workdir="/srv/a b")
    (command,), _ = conn.client.exec_command.call_args
    assert command == "cd '/srv/a b' && ls"


@needs_bash
def test_write_file_content_cannot_end_the_heredoc(tmp_path):
    conn = ClusterConnection(ClusterConnectionConfig(mode="ssh", hostname="h", base_dir="/srv"))
    conn.execute_command = Mock(return_value=(0, "", ""))
    content = "line one\nHYPERDRIVE_EOF\ntouch pwned\nliteral $HOME `id`"
    target = tmp_path / "out dir" / "job.slurm"
    target.parent.mkdir()

    conn.write_file(str(target), content)

    heredoc = conn.execute_command.call_args_list[-1].args[0]
    _bash(heredoc, tmp_path)
    assert target.read_text() == content + "\n"
    assert not (tmp_path / "pwned").exists()


@needs_bash
def test_batch_script_quotes_paths_and_display_strings(tmp_path, test_config, state_manager):
    manager = ClusterManager(test_config, state_manager=state_manager)
    job = ClusterJob.create(job_type=JobType.EXPERIMENT, config=test_config, state_manager=state_manager)
    params = manager._prepare_slurm_params(job=job, job_name="j", resources=ResourceOverrides())
    params["experiment_name"] = "exp $(touch pwned)"
    command = "python main.py 'prompt=`touch pwned`'"
    script = manager.jinja_env.get_template("experiment.slurm.j2").render(
        **params, base_dir="/srv/a b", log_dir="/srv/a b/runs/1", script_command=command
    )

    assert 'cd "/srv/a b"' in script
    assert 'mkdir -p "/srv/a b/runs/1/output"' in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    display = [line for line in script.splitlines()
               if line.startswith(('echo "Command: "', 'echo "Experiment: "'))]
    out = _bash("\n".join(display), tmp_path)
    assert out.splitlines() == ["Experiment: exp $(touch pwned)", f"Command: {command}"]
    assert not (tmp_path / "pwned").exists()


@needs_bash
def test_subprocess_launcher_quotes_its_paths(test_config, state_manager):
    manager = ClusterManager(test_config, state_manager=state_manager)
    script = manager._build_launcher_script(
        base_dir="/srv/a b", run_dir="/srv/a b/runs/$(id)", script_command="python main.py",
        merged_res=ResourceOverrides(),
    )
    assert "RUN_DIR='/srv/a b/runs/$(id)'" in script
    assert "BASE_DIR='/srv/a b'" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
