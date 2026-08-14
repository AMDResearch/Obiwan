"""Tests for the cluster resolver (see hyperdrive/cluster_resolver.py)."""

from pathlib import Path

import pytest

from hyperdrive.cluster_resolver import (
    ClusterResolutionError,
    list_available_clusters,
    resolve_cluster_for_job,
)
from hyperdrive.state import JobStateManager, JobStatus, JobType


@pytest.fixture
def shipped_configs_dir(tmp_path: Path) -> Path:
    """A stand-in for hyperdrive/configs/ populated with a few fake YAMLs."""
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("local_alpha", "local_beta", "remote_beta"):
        (configs / f"{name}.yaml").write_text("cluster: {}\n")
    return configs


def test_explicit_flag_wins(state_manager, shipped_configs_dir):
    """The --cluster/-c flag short-circuits all other sources."""
    state_manager.save_job(
        job_id="job_a",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
        cluster_config="local_alpha",
    )
    resolved = resolve_cluster_for_job(
        job_id="job_a",
        explicit="remote_beta",
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=Path("/nonexistent"),
        env={},
    )
    assert resolved == "remote_beta"


def test_db_binding_wins_when_no_flag(state_manager, shipped_configs_dir):
    """With no flag, the DB binding for this job is used."""
    state_manager.save_job(
        job_id="job_b",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
        cluster_config="local_alpha",
    )
    resolved = resolve_cluster_for_job(
        job_id="job_b",
        explicit=None,
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=Path("/nonexistent"),
        env={"HYPERDRIVE_DEFAULT_CLUSTER": "should_not_be_used"},
    )
    assert resolved == "local_alpha"


def test_env_var_used_when_db_binding_missing(state_manager, shipped_configs_dir):
    """If the job row has NULL cluster_config, fall through to the env var."""
    state_manager.save_job(
        job_id="legacy_job",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
        # no cluster_config -> NULL
    )
    resolved = resolve_cluster_for_job(
        job_id="legacy_job",
        explicit=None,
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=Path("/nonexistent"),
        env={"HYPERDRIVE_DEFAULT_CLUSTER": "local_beta"},
    )
    assert resolved == "local_beta"


def test_user_config_default_used_when_env_missing(
    state_manager, shipped_configs_dir, tmp_path
):
    """Fall through env to `default_cluster:` in ~/.hyperdrive/config.yaml."""
    user_cfg = tmp_path / "hyperdrive_user.yaml"
    user_cfg.write_text("default_cluster: local_alpha\n")

    resolved = resolve_cluster_for_job(
        job_id=None,
        explicit=None,
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=user_cfg,
        env={},
    )
    assert resolved == "local_alpha"


def test_error_when_nothing_resolves(state_manager, shipped_configs_dir):
    """No flag, no DB binding, no env, no user cfg -> ClusterResolutionError."""
    with pytest.raises(ClusterResolutionError) as excinfo:
        resolve_cluster_for_job(
            job_id="never_seen",
            explicit=None,
            state_manager=state_manager,
            config_dir=shipped_configs_dir,
            user_config_path=Path("/nonexistent"),
            env={},
        )
    msg = str(excinfo.value)
    # Helpful hints the user expects
    assert "--cluster" in msg
    assert "HYPERDRIVE_DEFAULT_CLUSTER" in msg
    # Must list the shipped cluster names so the user can pick one
    assert "local_alpha" in msg
    assert "local_beta" in msg


def test_error_mentions_missing_job_binding(state_manager, shipped_configs_dir):
    """When a legacy job triggers the error, the message should call that out."""
    state_manager.save_job(
        job_id="legacy_job",
        job_type=JobType.EXPERIMENT,
        status=JobStatus.PENDING,
    )
    with pytest.raises(ClusterResolutionError) as excinfo:
        resolve_cluster_for_job(
            job_id="legacy_job",
            explicit=None,
            state_manager=state_manager,
            config_dir=shipped_configs_dir,
            user_config_path=Path("/nonexistent"),
            env={},
        )
    assert "legacy_job" in str(excinfo.value)


def test_list_available_clusters(shipped_configs_dir):
    assert list_available_clusters(shipped_configs_dir) == [
        "local_alpha",
        "local_beta",
        "remote_beta",
    ]


def test_env_var_takes_precedence_over_user_config(
    state_manager, shipped_configs_dir, tmp_path
):
    user_cfg = tmp_path / "user.yaml"
    user_cfg.write_text("default_cluster: local_alpha\n")

    resolved = resolve_cluster_for_job(
        job_id=None,
        explicit=None,
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=user_cfg,
        env={"HYPERDRIVE_DEFAULT_CLUSTER": "remote_beta"},
    )
    assert resolved == "remote_beta"


def test_malformed_user_config_falls_through_to_error(
    state_manager, shipped_configs_dir, tmp_path
):
    """Malformed user config should not crash; it just fails to contribute."""
    user_cfg = tmp_path / "user.yaml"
    user_cfg.write_text("this: is: not: yaml\n")

    with pytest.raises(ClusterResolutionError):
        resolve_cluster_for_job(
            job_id=None,
            explicit=None,
            state_manager=state_manager,
            config_dir=shipped_configs_dir,
            user_config_path=user_cfg,
            env={},
        )


def test_empty_env_value_treated_as_unset(
    state_manager, shipped_configs_dir, tmp_path
):
    """Whitespace-only env var should not be selected."""
    user_cfg = tmp_path / "user.yaml"
    user_cfg.write_text("default_cluster: local_alpha\n")

    resolved = resolve_cluster_for_job(
        job_id=None,
        explicit=None,
        state_manager=state_manager,
        config_dir=shipped_configs_dir,
        user_config_path=user_cfg,
        env={"HYPERDRIVE_DEFAULT_CLUSTER": "   "},
    )
    assert resolved == "local_alpha"
