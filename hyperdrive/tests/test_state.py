"""Tests for job state management."""

import sqlite3

import pytest
from datetime import datetime

from hyperdrive.state import JobStateManager, JobStatus, JobType


def test_init_database(state_manager):
    """Test database initialization."""
    assert state_manager.db_path.exists()


def test_save_job(state_manager):
    """Test saving job to database."""
    state_manager.save_job(
        job_id="test_job_001",
        job_type=JobType.TRAINING,
        status=JobStatus.PENDING,
        config_path="training/dit_finetune",
        slurm_job_id="12345",
        cluster_hostname="test.cluster.edu",
    )
    
    job = state_manager.get_job("test_job_001")
    
    assert job is not None
    assert job["job_id"] == "test_job_001"
    assert job["job_type"] == "training"
    assert job["status"] == "PENDING"
    assert job["slurm_job_id"] == "12345"


def test_get_nonexistent_job(state_manager):
    """Test getting non-existent job."""
    job = state_manager.get_job("nonexistent_job")
    assert job is None


def test_update_status(state_manager):
    """Test updating job status."""
    state_manager.save_job(
        job_id="test_job_002",
        job_type=JobType.TRAINING,
        status=JobStatus.PENDING,
    )
    
    state_manager.update_status(
        job_id="test_job_002",
        status=JobStatus.RUNNING,
        start_time=datetime.now().isoformat(),
    )
    
    job = state_manager.get_job("test_job_002")
    assert job["status"] == "RUNNING"
    assert job["start_time"] is not None


def test_mark_results_fetched(state_manager):
    """Test marking results as fetched."""
    state_manager.save_job(
        job_id="test_job_003",
        job_type=JobType.INFERENCE,
        status=JobStatus.COMPLETED,
    )
    
    state_manager.mark_results_fetched(
        job_id="test_job_003",
        local_results_dir="/path/to/results",
    )
    
    job = state_manager.get_job("test_job_003")
    assert job["results_fetched"] == 1
    assert job["local_results_dir"] == "/path/to/results"


def test_list_jobs(state_manager):
    """Test listing jobs."""
    # Create multiple jobs
    for i in range(5):
        state_manager.save_job(
            job_id=f"test_job_{i:03d}",
            job_type=JobType.TRAINING if i % 2 == 0 else JobType.INFERENCE,
            status=JobStatus.PENDING if i < 3 else JobStatus.COMPLETED,
        )
    
    # List all jobs
    all_jobs = state_manager.list_jobs()
    assert len(all_jobs) == 5
    
    # List pending jobs
    pending_jobs = state_manager.list_jobs(status=JobStatus.PENDING)
    assert len(pending_jobs) == 3
    
    # List training jobs
    training_jobs = state_manager.list_jobs(job_type=JobType.TRAINING)
    assert len(training_jobs) == 3


def test_list_jobs_with_limit(state_manager):
    """Test listing jobs with limit."""
    # Create many jobs
    for i in range(20):
        state_manager.save_job(
            job_id=f"test_job_{i:03d}",
            job_type=JobType.TRAINING,
            status=JobStatus.COMPLETED,
        )
    
    # List with limit
    jobs = state_manager.list_jobs(limit=10)
    assert len(jobs) == 10


def test_delete_job(state_manager):
    """Test deleting job."""
    state_manager.save_job(
        job_id="test_job_delete",
        job_type=JobType.TRAINING,
        status=JobStatus.COMPLETED,
    )
    
    # Verify job exists
    job = state_manager.get_job("test_job_delete")
    assert job is not None
    
    # Delete job
    state_manager.delete_job("test_job_delete")
    
    # Verify job is deleted
    job = state_manager.get_job("test_job_delete")
    assert job is None


def test_get_active_jobs(state_manager):
    """Test getting active jobs."""
    # Create jobs with different statuses
    state_manager.save_job(
        job_id="pending_job",
        job_type=JobType.TRAINING,
        status=JobStatus.PENDING,
    )
    
    state_manager.save_job(
        job_id="running_job",
        job_type=JobType.TRAINING,
        status=JobStatus.RUNNING,
    )
    
    state_manager.save_job(
        job_id="completed_job",
        job_type=JobType.TRAINING,
        status=JobStatus.COMPLETED,
    )
    
    # Get active jobs
    active_jobs = state_manager.get_active_jobs()
    
    assert len(active_jobs) == 2
    job_ids = [job["job_id"] for job in active_jobs]
    assert "pending_job" in job_ids
    assert "running_job" in job_ids
    assert "completed_job" not in job_ids


def test_job_metadata(state_manager):
    """Test saving and retrieving job metadata."""
    metadata = {
        "batch_size": 16,
        "learning_rate": 1e-4,
        "num_epochs": 100,
    }
    
    state_manager.save_job(
        job_id="test_job_metadata",
        job_type=JobType.TRAINING,
        status=JobStatus.PENDING,
        metadata=metadata,
    )
    
    job = state_manager.get_job("test_job_metadata")
    
    assert job["metadata"] is not None
    assert job["metadata"]["batch_size"] == 16
    assert job["metadata"]["learning_rate"] == 1e-4


def test_job_status_enum():
    """Test JobStatus enumeration."""
    assert JobStatus.PENDING.value == "PENDING"
    assert JobStatus.RUNNING.value == "RUNNING"
    assert JobStatus.COMPLETED.value == "COMPLETED"
    assert JobStatus.FAILED.value == "FAILED"
    assert JobStatus.CANCELLED.value == "CANCELLED"


def test_job_type_enum():
    """Test JobType enumeration."""
    assert JobType.TRAINING.value == "training"
    assert JobType.INFERENCE.value == "inference"
    assert JobType.EXPERIMENT.value == "experiment"


def test_cluster_config_roundtrip(state_manager):
    """cluster_config (the cluster YAML name) roundtrips through save/load."""
    state_manager.save_job(
        job_id="test_cluster_cfg_001",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
        cluster_hostname="node01.example",
        cluster_config="local_alpha",
    )

    job = state_manager.get_job("test_cluster_cfg_001")

    assert job is not None
    assert job["cluster_config"] == "local_alpha"
    assert job["cluster_hostname"] == "node01.example"


def test_cluster_config_defaults_to_null(state_manager):
    """Callers that omit cluster_config get a NULL column (legacy semantics)."""
    state_manager.save_job(
        job_id="test_cluster_cfg_002",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
    )

    job = state_manager.get_job("test_cluster_cfg_002")
    assert job is not None
    assert job["cluster_config"] is None


def test_cluster_config_migration_on_legacy_db(temp_dir):
    """JobStateManager should transparently ALTER legacy DBs missing cluster_config."""
    db_path = temp_dir / "legacy_jobs.db"

    # Construct a legacy schema that predates cluster_config (and experiment_*)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                slurm_job_id TEXT,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                config_path TEXT,
                submit_time TEXT NOT NULL,
                start_time TEXT,
                end_time TEXT,
                cluster_hostname TEXT,
                remote_workdir TEXT,
                local_results_dir TEXT,
                results_fetched INTEGER DEFAULT 0,
                commit_hash TEXT,
                branch TEXT,
                metadata TEXT,
                notes TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO jobs (job_id, job_type, status, submit_time) VALUES (?, ?, ?, ?)",
            ("legacy_row", "experiment", "PENDING", datetime.now().isoformat()),
        )
        conn.commit()

    # Instantiating the manager should migrate the schema in place
    manager = JobStateManager(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()]
    assert "cluster_config" in cols
    assert "experiment_name" in cols
    assert "experiment_config" in cols

    # Legacy row is still readable and reports NULL for cluster_config
    legacy = manager.get_job("legacy_row")
    assert legacy is not None
    assert legacy["cluster_config"] is None

    # And new inserts that set cluster_config work as expected
    manager.save_job(
        job_id="post_migration_row",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
        cluster_config="remote_beta",
    )
    assert manager.get_job("post_migration_row")["cluster_config"] == "remote_beta"
