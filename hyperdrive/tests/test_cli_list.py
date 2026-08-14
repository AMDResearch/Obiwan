"""CLI tests for ``hyperdrive list``, focused on multi-cluster grouping."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from click.testing import CliRunner

from hyperdrive.cli import cli
from hyperdrive.state import JobStateManager, JobStatus, JobType


@pytest.fixture
def seeded_db(tmp_path):
    """A state DB seeded with jobs across two clusters plus one legacy row."""
    db_path = tmp_path / "jobs.db"
    mgr = JobStateManager(db_path=db_path)

    mgr.save_job(
        job_id="alpha_job_1",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.RUNNING,
        cluster_config="local_alpha",
        slurm_job_id="100",
    )
    mgr.save_job(
        job_id="alpha_job_2",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.COMPLETED,
        cluster_config="local_alpha",
        slurm_job_id="101",
    )
    mgr.save_job(
        job_id="beta_job_1",
        job_type=JobType.TRAINING,
        status=JobStatus.PENDING,
        cluster_config="remote_beta",
        slurm_job_id="200",
    )
    mgr.save_job(
        job_id="legacy_job_1",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.COMPLETED,
        # no cluster_config -- legacy row
        slurm_job_id="7",
    )
    return db_path


def _invoke(runner: CliRunner, args, db_path):
    """Invoke the CLI with JobStateManager pinned to ``db_path``.

    The CLI constructs a default JobStateManager() in several places; patch
    it to always use our test DB, regardless of call site.
    """
    original = JobStateManager.__init__

    def _fixed_init(self, db_path_arg=None):
        original(self, db_path=db_path)

    with patch.object(JobStateManager, "__init__", _fixed_init):
        return runner.invoke(cli, args, catch_exceptions=False)


def test_list_all_clusters_groups_by_cluster(seeded_db):
    """`hyperdrive list --all-clusters` groups rows by cluster and shows the column."""
    runner = CliRunner()
    result = _invoke(runner, ["list", "--all-clusters"], seeded_db)

    assert result.exit_code == 0, result.output
    # Each cluster gets its own titled section
    assert "local_alpha" in result.output
    assert "remote_beta" in result.output
    # Legacy rows surface in an "unbound" bucket with guidance
    assert "unbound" in result.output
    assert "predate per-job cluster binding" in result.output
    # Job IDs are present
    assert "alpha_job_1" in result.output
    assert "alpha_job_2" in result.output
    assert "beta_job_1" in result.output
    assert "legacy_job_1" in result.output


def test_list_all_clusters_exclusive_with_cluster(seeded_db):
    """-c and -A cannot be combined; CLI rejects with exit code 2."""
    runner = CliRunner()
    result = _invoke(
        runner, ["list", "--all-clusters", "-c", "local_alpha"], seeded_db
    )
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_list_single_cluster_title_includes_cluster_name(seeded_db, monkeypatch):
    """Single-cluster listing titles the table with the resolved cluster name.

    ClusterManager constructs a GitSync rooted at Path.cwd(); run the CLI
    from the repo root so that succeeds in CI.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo_root)

    runner = CliRunner()
    # `local` is a shipped generic profile, so this resolves in any checkout.
    result = _invoke(runner, ["list", "-c", "local"], seeded_db)

    assert result.exit_code == 0, result.output
    assert "Cluster Jobs (local)" in result.output


def test_list_all_clusters_empty_db(tmp_path):
    """Empty state DB yields the standard 'No jobs found' message."""
    db_path = tmp_path / "empty.db"
    JobStateManager(db_path=db_path)

    runner = CliRunner()
    result = _invoke(runner, ["list", "--all-clusters"], db_path)

    assert result.exit_code == 0, result.output
    assert "No jobs found" in result.output
