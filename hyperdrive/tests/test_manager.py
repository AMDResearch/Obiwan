"""Tests for cluster manager (experiment-centric API)."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from hyperdrive.manager import ClusterManager
from hyperdrive.experiment import ExperimentConfig, ExperimentMetadata, TaskConfig, ResourceOverrides
from hyperdrive.state import JobType, JobStatus


def test_manager_init(test_config, state_manager):
    """Test initializing cluster manager."""
    manager = ClusterManager(test_config, state_manager=state_manager)
    
    assert manager.config == test_config
    assert manager.state_manager == state_manager
    assert manager.git_sync is not None
    assert manager.monitor is not None


def test_batch_templates_render_without_html_escaping(test_config, state_manager):
    """Autoescape applies to HTML/XML templates only; shell scripts render verbatim."""
    env = ClusterManager(test_config, state_manager=state_manager).jinja_env
    assert env.autoescape("experiment.slurm.j2") is False
    assert env.autoescape("report.html") is True


def test_manager_from_config(temp_dir, test_config):
    """Test creating manager from configuration name."""
    # Save test config
    config_path = temp_dir / "test_cluster.yaml"
    test_config.save(config_path)
    
    manager = ClusterManager.from_config(
        config_name="test_cluster",
        config_dir=temp_dir,
    )
    
    assert manager.config.cluster.hostname == "test.cluster.edu"
    # from_config records the cluster config name for per-job DB binding.
    assert manager.config_name == "test_cluster"


def _make_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="unit-exp", tags=["t"]),
        task=TaskConfig(script="main.py", config_name="cfg", overrides=["seed=1"]),
        cluster="test_cluster",
    )


@patch("hyperdrive.manager.ClusterConnection")
def test_submit_experiment(mock_conn_class, test_config, state_manager):
    """submit_experiment (ssh mode) syncs, renders, sbatches, and parses the id."""
    manager = ClusterManager(test_config, state_manager=state_manager, config_name="test_cluster")

    # Mock git sync (git strategy is the default)
    mock_sync = Mock()
    mock_sync.sync_to_cluster.return_value = "abc123def"
    mock_sync.get_current_branch.return_value = "dev"
    mock_sync.get_commit_hash.return_value = "abc123def"
    manager.git_sync = mock_sync

    # Avoid writing the laptop-side runs/<id>/ snapshot during the test.
    manager._write_local_run_dir = Mock(return_value=Path("runs/fake"))

    # Mock the SSH connection/context manager.
    mock_conn = MagicMock()
    mock_conn.__enter__ = Mock(return_value=mock_conn)
    mock_conn.__exit__ = Mock(return_value=False)
    mock_conn.execute_command.return_value = (0, "Submitted batch job 12345", "")
    mock_conn_class.return_value = mock_conn

    job = manager.submit_experiment(_make_experiment())

    assert job.job_type == JobType.EXPERIMENT
    assert job.slurm_job_id == "12345"
    assert job.commit_hash == "abc123def"
    assert job.cluster_config == "test_cluster"
    mock_sync.sync_to_cluster.assert_called_once()
    # sbatch was the submit command.
    assert any("sbatch" in call.args[0] for call in mock_conn.execute_command.call_args_list)


@patch("hyperdrive.manager.ClusterConnection")
def test_submit_experiment_dry_run_no_sbatch(mock_conn_class, test_config, state_manager):
    """dry_run renders the script but neither syncs nor submits."""
    manager = ClusterManager(test_config, state_manager=state_manager, config_name="test_cluster")
    manager.git_sync = Mock()
    manager._write_local_run_dir = Mock()

    job = manager.submit_experiment(_make_experiment(), dry_run=True)

    assert job is not None
    mock_conn_class.assert_not_called()
    manager.git_sync.sync_to_cluster.assert_not_called()


def test_prepare_slurm_params(test_config, state_manager):
    """_prepare_slurm_params merges ResourceOverrides over cluster defaults."""
    manager = ClusterManager(test_config, state_manager=state_manager)

    from hyperdrive.job import ClusterJob
    job = ClusterJob.create(
        job_type=JobType.EXPERIMENT,
        config=test_config,
        state_manager=state_manager,
    )

    resources = ResourceOverrides(
        nodes=2,
        gpus_per_node=4,
        time_limit="24:00:00",
        partition="gpu_a100",
        cpus_per_task=16,
    )
    params = manager._prepare_slurm_params(job=job, job_name="test_job", resources=resources)

    assert params["job_name"] == "test_job"
    assert params["nodes"] == 2
    assert params["gpus_per_node"] == 4
    assert params["time_limit"] == "24:00:00"
    assert params["partition"] == "gpu_a100"
    assert params["cpus_per_task"] == 16


def test_prepare_slurm_params_defaults_from_cluster(test_config, state_manager):
    """With empty overrides, params fall back to the cluster SLURM defaults."""
    manager = ClusterManager(test_config, state_manager=state_manager)
    from hyperdrive.job import ClusterJob
    job = ClusterJob.create(
        job_type=JobType.EXPERIMENT, config=test_config, state_manager=state_manager
    )
    params = manager._prepare_slurm_params(
        job=job, job_name="j", resources=ResourceOverrides()
    )
    assert params["partition"] == test_config.slurm.partition
    assert params["nodes"] == test_config.slurm.default_nodes
    assert params["time_limit"] == test_config.slurm.default_time_limit


def test_list_jobs(test_config, state_manager):
    """Test listing jobs."""
    manager = ClusterManager(test_config, state_manager=state_manager)
    
    # Create test jobs
    for i in range(3):
        state_manager.save_job(
            job_id=f"test_job_{i}",
            job_type=JobType.TRAINING,
            status=JobStatus.PENDING,
        )
    
    jobs = manager.list_jobs()
    
    assert len(jobs) == 3


def test_get_job_status(test_config, state_manager, mock_connection):
    """Test getting job status."""
    manager = ClusterManager(test_config, state_manager=state_manager)
    
    # Create test job
    from hyperdrive.job import ClusterJob
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    job.save_to_db()
    
    # Mock connection
    with patch("hyperdrive.manager.ClusterConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.__enter__ = Mock(return_value=mock_connection)
        mock_conn.__exit__ = Mock(return_value=False)
        mock_conn_class.return_value = mock_conn
        
        mock_connection.execute_command.return_value = (
            0,
            "RUNNING|2026-01-20T10:00:00|Unknown",
            ""
        )
        
        status = manager.get_job_status(job.job_id)
        
        assert status == JobStatus.RUNNING


@patch("hyperdrive.manager.subprocess.run")
@patch("hyperdrive.manager.ClusterConnection")
def test_rsync_to_cluster_builds_command(mock_conn_class, mock_run, state_manager):
    """rsync strategy shells out to rsync -e ssh with excludes and dest."""
    from hyperdrive.config import ClusterConfig, ClusterConnectionConfig, SlurmConfig, SyncConfig

    cfg = ClusterConfig(
        cluster=ClusterConnectionConfig(mode="ssh", hostname="mycluster", base_dir="/remote/repo"),
        slurm=SlurmConfig(),
        sync=SyncConfig(strategy="rsync"),
    )
    manager = ClusterManager(cfg, state_manager=state_manager, config_name="mycluster")
    mock_run.return_value = Mock(returncode=0, stdout="", stderr="")

    conn = Mock()
    manager._rsync_to_cluster(conn, "/remote/repo")

    conn.create_directory.assert_called_once_with("/remote/repo")
    args = mock_run.call_args.args[0]
    assert args[0] == "rsync"
    assert "-e" in args
    assert args[-1] == "mycluster:/remote/repo/"
    # .git/ and runs/ are always excluded for rsync
    assert ".git/" in args and "runs/" in args
