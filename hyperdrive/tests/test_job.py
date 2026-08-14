"""Tests for cluster job management."""

import re

import pytest
from datetime import datetime

from hyperdrive.job import ClusterJob
from hyperdrive.state import JobStatus, JobType


def test_create_job(test_config, state_manager):
    """Test creating a new cluster job."""
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
        config_path="training/dit_finetune",
        metadata={"batch_size": 8},
    )

    # ID format is <timestamp>_<slug>_<uuid8>; with no experiment_name the slug
    # is the job type ("training").
    assert re.match(r"^\d{8}_\d{6}_training_[0-9a-f]{8}$", job.job_id), job.job_id
    assert job.job_type == JobType.TRAINING
    assert job.config_path == "training/dit_finetune"
    assert job.metadata["batch_size"] == 8
    assert job.status == JobStatus.PENDING


def test_create_job_slugifies_experiment_name(test_config, state_manager):
    """Experiment name is slugified into the run id."""
    job = ClusterJob.create(
        job_type=JobType.EXPERIMENT,
        config=test_config,
        state_manager=state_manager,
        experiment_name="My Fancy Run!",
    )
    assert re.match(r"^\d{8}_\d{6}_my-fancy-run_[0-9a-f]{8}$", job.job_id), job.job_id


def test_save_and_load_job(test_config, state_manager):
    """Test saving and loading job from database."""
    # Create and save job
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    job.save_to_db()
    
    # Load job
    loaded_job = ClusterJob.from_db(job.job_id, test_config, state_manager)
    
    assert loaded_job is not None
    assert loaded_job.job_id == job.job_id
    assert loaded_job.slurm_job_id == "12345"
    assert loaded_job.job_type == JobType.TRAINING


def test_load_nonexistent_job(test_config, state_manager):
    """Test loading non-existent job."""
    job = ClusterJob.from_db("nonexistent_job_id", test_config, state_manager)
    assert job is None


def test_update_slurm_status(test_config, state_manager, mock_connection):
    """Test updating job status from SLURM."""
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    job.save_to_db()
    
    # Mock SLURM output
    mock_connection.execute_command.return_value = (
        0,
        "RUNNING|2026-01-20T10:00:00|Unknown",
        ""
    )
    
    status = job.update_slurm_status(mock_connection)
    
    assert status == JobStatus.RUNNING
    assert job.status == JobStatus.RUNNING


def test_get_logs(test_config, state_manager, mock_connection):
    """Test retrieving job logs."""
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    job.remote_workdir = "/home/test/jobs/job123"
    
    # Mock log file content
    mock_connection.execute_command.side_effect = [
        (0, "Training log output", ""),
        (0, "Error log output", ""),
    ]
    
    logs = job.get_logs(mock_connection)
    
    assert "stdout" in logs
    assert "stderr" in logs
    assert logs["stdout"] == "Training log output"
    assert logs["stderr"] == "Error log output"


def test_cancel_job(test_config, state_manager, mock_connection):
    """Test cancelling a job."""
    job = ClusterJob.create(
        job_type=JobType.TRAINING,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    job.save_to_db()
    
    # Mock successful cancellation
    mock_connection.execute_command.return_value = (0, "", "")
    
    success = job.cancel(mock_connection)
    
    assert success is True
    assert job.status == JobStatus.CANCELLED
    assert job.end_time is not None


def test_job_repr(test_config, state_manager):
    """Test job string representation."""
    job = ClusterJob.create(
        job_type=JobType.INFERENCE,
        config=test_config,
        state_manager=state_manager,
    )
    job.slurm_job_id = "12345"
    
    repr_str = repr(job)
    
    assert "ClusterJob" in repr_str
    assert "inference" in repr_str
    assert "12345" in repr_str
