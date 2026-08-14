"""Pytest configuration and fixtures for Hyperdrive tests."""

import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock
import tempfile
import shutil

from hyperdrive.config import ClusterConfig, ClusterConnectionConfig, SlurmConfig
from hyperdrive.state import JobStateManager


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def test_config():
    """Create test cluster configuration."""
    return ClusterConfig(
        cluster=ClusterConnectionConfig(
            hostname="test.cluster.edu",
            username="testuser",
            base_dir="/home/testuser/obiwan",
            remote_branch="dev",
        ),
        slurm=SlurmConfig(
            partition="gpu",
            default_nodes=1,
            default_gpus_per_node=1,
            default_time_limit="01:00:00",
        ),
    )


@pytest.fixture
def mock_connection():
    """Create mock SSH connection."""
    conn = Mock()
    conn.execute_command = Mock(return_value=(0, "output", ""))
    conn.file_exists = Mock(return_value=True)
    conn.upload_file = Mock()
    conn.download_file = Mock()
    conn.write_file = Mock()
    conn.read_file = Mock(return_value="file content")
    conn.create_directory = Mock()
    return conn


@pytest.fixture
def state_manager(temp_dir):
    """Create test state manager with temporary database."""
    db_path = temp_dir / "test_jobs.db"
    return JobStateManager(db_path=db_path)


@pytest.fixture
def mock_git_repo(temp_dir):
    """Create mock Git repository."""
    repo_path = temp_dir / "test_repo"
    repo_path.mkdir()
    
    # Initialize git repo
    import git
    repo = git.Repo.init(repo_path)
    
    # Create initial commit
    test_file = repo_path / "README.md"
    test_file.write_text("Test repository")
    repo.index.add(["README.md"])
    repo.index.commit("Initial commit")
    
    # Add remote
    repo.create_remote("origin", "git@github.com:test/test.git")
    
    return repo_path
