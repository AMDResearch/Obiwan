"""Tests for Git synchronization."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from hyperdrive.sync import GitSync
from hyperdrive.config import SyncConfig


def test_git_sync_init(mock_git_repo):
    """Test initializing Git sync."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    assert sync.repo_path == mock_git_repo
    assert sync.config == config
    assert sync.repo is not None


def test_get_current_branch(mock_git_repo):
    """Test getting current branch."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    branch = sync.get_current_branch()
    assert branch in ["main", "master"]  # Git default branch


def test_has_uncommitted_changes(mock_git_repo):
    """Test checking for uncommitted changes."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    # Initially no changes
    assert sync.has_uncommitted_changes() is False
    
    # Create uncommitted file
    test_file = mock_git_repo / "test.txt"
    test_file.write_text("test content")
    
    # Now should have changes
    assert sync.has_uncommitted_changes() is True


def test_get_uncommitted_files(mock_git_repo):
    """Test getting list of uncommitted files."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    # Create uncommitted files
    (mock_git_repo / "file1.txt").write_text("content1")
    (mock_git_repo / "file2.txt").write_text("content2")
    
    uncommitted = sync.get_uncommitted_files()
    
    assert len(uncommitted) == 2
    assert "file1.txt" in uncommitted or str(Path("file1.txt")) in uncommitted
    assert "file2.txt" in uncommitted or str(Path("file2.txt")) in uncommitted


def test_ensure_clean_state_with_auto_commit(mock_git_repo):
    """Test ensuring clean state with auto-commit enabled."""
    config = SyncConfig(auto_commit=True)
    sync = GitSync(mock_git_repo, config)
    
    # Create uncommitted file
    (mock_git_repo / "test.txt").write_text("test")
    
    # Should not raise with auto_commit=True
    sync.ensure_clean_state()


def test_ensure_clean_state_without_auto_commit(mock_git_repo):
    """Test ensuring clean state with auto-commit disabled."""
    config = SyncConfig(auto_commit=False)
    sync = GitSync(mock_git_repo, config)
    
    # Create uncommitted file
    (mock_git_repo / "test.txt").write_text("test")
    
    # Should raise with auto_commit=False
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        sync.ensure_clean_state()


@patch("hyperdrive.sync.Repo")
def test_commit_and_push(mock_repo_class, mock_git_repo):
    """Test committing and pushing changes."""
    # Patched Repo() return value must not be considered bare (GitSync checks .bare)
    mock_repo_class.return_value.bare = False
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    # Mock repo methods
    mock_repo = Mock()
    mock_repo.is_dirty.return_value = True
    mock_repo.untracked_files = ["test.txt"]
    mock_repo.active_branch.name = "main"
    mock_commit = Mock()
    mock_commit.hexsha = "abc123def456"
    mock_repo.index.commit.return_value = mock_commit
    mock_repo.remote.return_value.push = Mock()
    
    sync.repo = mock_repo
    
    # Commit and push
    commit_hash = sync.commit_and_push(message="Test commit")
    
    assert commit_hash == "abc123def456"
    mock_repo.git.add.assert_called_once()
    mock_repo.index.commit.assert_called_once()


def test_get_requirements_hash_uses_configured_files(mock_git_repo):
    """Hash should reflect only the configured requirements files."""
    (mock_git_repo / "requirements.txt").write_text("numpy==1.0\n")
    sub = mock_git_repo / "subpkg"
    sub.mkdir()
    (sub / "requirements.txt").write_text("torch==2.0\n")

    base = GitSync(mock_git_repo, SyncConfig(requirements_files=["requirements.txt"]))
    extended = GitSync(
        mock_git_repo,
        SyncConfig(requirements_files=["requirements.txt", "subpkg/requirements.txt"]),
    )

    base_hash = base.get_requirements_hash()
    extended_hash = extended.get_requirements_hash()

    # Stable for the same config, and sensitive to the configured file list.
    assert base_hash == base.get_requirements_hash()
    assert base_hash != extended_hash


def test_get_remote_url(mock_git_repo):
    """Test getting remote URL."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    url = sync.get_remote_url()
    assert "github.com" in url or "git@" in url


def test_get_commit_info(mock_git_repo):
    """Test getting commit information."""
    config = SyncConfig()
    sync = GitSync(mock_git_repo, config)
    
    commit_info = sync.get_commit_info()
    
    assert "hash" in commit_info
    assert "short_hash" in commit_info
    assert "author" in commit_info
    assert "date" in commit_info
    assert "message" in commit_info
    assert commit_info["message"] == "Initial commit"


def test_invalid_repo_path():
    """Test initializing with invalid repository path."""
    config = SyncConfig()
    
    with pytest.raises(ValueError, match="Not a valid Git repository"):
        GitSync(Path("/nonexistent/path"), config)
