"""Tests for Hyperdrive configuration management."""

import pytest
from pathlib import Path
import yaml

from hyperdrive.config import (
    ClusterConfig,
    ClusterConnectionConfig,
    SlurmConfig,
    SyncConfig,
    ResultsConfig,
    MonitorConfig,
)


def test_cluster_connection_config_creation():
    """Test creating cluster connection configuration."""
    config = ClusterConnectionConfig(
        hostname="test.cluster.edu",
        username="testuser",
    )
    
    assert config.hostname == "test.cluster.edu"
    assert config.username == "testuser"
    assert config.port == 22
    assert config.base_dir == "."


def test_cluster_connection_config_validation():
    """Test configuration validation."""
    # Missing hostname
    with pytest.raises(ValueError, match="hostname is required"):
        ClusterConnectionConfig(hostname="", username="testuser")
    
    # Missing username
    with pytest.raises(ValueError, match="username is required"):
        ClusterConnectionConfig(hostname="test.cluster.edu", username="")


def test_slurm_config_defaults():
    """Test SLURM configuration defaults."""
    config = SlurmConfig()
    
    assert config.partition == "gpu"
    assert config.default_nodes == 1
    assert config.default_gpus_per_node is None  # None = no GPU requirement by default
    assert config.default_time_limit == "24:00:00"


def test_sync_config_defaults():
    """Test sync configuration defaults."""
    config = SyncConfig()
    
    assert config.auto_commit is True
    assert config.commit_message_prefix == "[hyperdrive]"
    assert config.venv_setup_command == "make venv"
    assert config.requirements_files == ["requirements.txt"]
    assert "*.pyc" in config.exclude_patterns
    assert "__pycache__" in config.exclude_patterns


def test_sync_config_custom_fields():
    """Test overriding the venv/requirements knobs."""
    config = SyncConfig(
        venv_setup_command="bash setup.sh",
        requirements_files=["requirements.txt", "subpkg/requirements.txt"],
    )

    assert config.venv_setup_command == "bash setup.sh"
    assert config.requirements_files == ["requirements.txt", "subpkg/requirements.txt"]


def test_sync_config_strategy_default_and_validation():
    """strategy defaults to git and rejects unknown values."""
    assert SyncConfig().strategy == "git"
    assert SyncConfig(strategy="rsync").strategy == "rsync"
    with pytest.raises(ValueError, match="sync.strategy must be"):
        SyncConfig(strategy="bogus")


def test_cluster_connection_ssh_config_fields_default():
    """New ssh-resolution fields default sensibly."""
    cfg = ClusterConnectionConfig(hostname="alias", username="u")
    assert cfg.use_ssh_config is True
    assert cfg.proxy_jump is None


def test_cluster_config_ssh_and_strategy_roundtrip():
    """use_ssh_config / proxy_jump / sync.strategy parse and re-emit via to_dict."""
    data = {
        "cluster": {
            "mode": "ssh",
            "hostname": "myalias",
            "use_ssh_config": False,
            "proxy_jump": "bastion",
        },
        "sync": {"strategy": "rsync"},
    }
    config = ClusterConfig.from_dict(data)
    assert config.cluster.use_ssh_config is False
    assert config.cluster.proxy_jump == "bastion"
    assert config.sync.strategy == "rsync"

    emitted = config.to_dict()
    assert emitted["cluster"]["use_ssh_config"] is False
    assert emitted["cluster"]["proxy_jump"] == "bastion"
    assert emitted["sync"]["strategy"] == "rsync"


def test_cluster_config_sync_from_dict_roundtrip():
    """New sync fields should parse from dict and emit via to_dict."""
    data = {
        "cluster": {"hostname": "test.cluster.edu", "username": "testuser"},
        "sync": {
            "venv_setup_command": "uv sync",
            "requirements_files": ["requirements.txt", "extra/requirements.txt"],
        },
    }

    config = ClusterConfig.from_dict(data)
    assert config.sync.venv_setup_command == "uv sync"
    assert config.sync.requirements_files == ["requirements.txt", "extra/requirements.txt"]

    emitted = config.to_dict()["sync"]
    assert emitted["venv_setup_command"] == "uv sync"
    assert emitted["requirements_files"] == ["requirements.txt", "extra/requirements.txt"]


def test_results_config_defaults():
    """Test results configuration defaults."""
    config = ResultsConfig()
    
    assert config.auto_fetch is True
    assert "checkpoints/" in config.fetch_patterns
    assert "logs/" in config.fetch_patterns
    assert config.local_results_dir == "cluster_results"


def test_monitor_config_defaults():
    """Test monitor configuration defaults."""
    config = MonitorConfig()
    
    assert config.poll_interval == 30
    assert config.log_tail_lines == 50
    assert config.enable_notifications is False


def test_cluster_config_creation(test_config):
    """Test creating complete cluster configuration."""
    assert test_config.cluster.hostname == "test.cluster.edu"
    assert test_config.slurm.partition == "gpu"
    assert test_config.sync.auto_commit is True


def test_cluster_config_to_dict(test_config):
    """Test converting configuration to dictionary."""
    config_dict = test_config.to_dict()
    
    assert "cluster" in config_dict
    assert "slurm" in config_dict
    assert "sync" in config_dict
    assert "results" in config_dict
    assert "monitor" in config_dict
    
    assert config_dict["cluster"]["hostname"] == "test.cluster.edu"
    assert config_dict["slurm"]["partition"] == "gpu"


def test_cluster_config_from_dict():
    """Test creating configuration from dictionary."""
    data = {
        "cluster": {
            "hostname": "test.cluster.edu",
            "username": "testuser",
        },
        "slurm": {
            "partition": "gpu",
            "default_nodes": 2,
        },
    }
    
    config = ClusterConfig.from_dict(data)
    
    assert config.cluster.hostname == "test.cluster.edu"
    assert config.cluster.username == "testuser"
    assert config.slurm.partition == "gpu"
    assert config.slurm.default_nodes == 2


def test_cluster_config_from_yaml(temp_dir):
    """Test loading configuration from YAML file."""
    config_path = temp_dir / "test_config.yaml"
    
    config_data = {
        "cluster": {
            "hostname": "test.cluster.edu",
            "username": "testuser",
            "base_dir": "~/obiwan",
        },
        "slurm": {
            "partition": "gpu",
            "default_nodes": 1,
            "default_gpus_per_node": 4,
        },
    }
    
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)
    
    config = ClusterConfig.from_yaml(config_path)
    
    assert config.cluster.hostname == "test.cluster.edu"
    assert config.slurm.default_gpus_per_node == 4


def test_cluster_config_save(temp_dir, test_config):
    """Test saving configuration to YAML file."""
    config_path = temp_dir / "saved_config.yaml"
    
    test_config.save(config_path)
    
    assert config_path.exists()
    
    # Load and verify
    loaded_config = ClusterConfig.from_yaml(config_path)
    assert loaded_config.cluster.hostname == test_config.cluster.hostname
    assert loaded_config.slurm.partition == test_config.slurm.partition


def test_cluster_config_missing_file():
    """Test loading non-existent configuration file."""
    with pytest.raises(FileNotFoundError):
        ClusterConfig.from_yaml(Path("/nonexistent/config.yaml"))
