"""Tests for repo-local cluster-config discovery.

Covers the search-path resolution added to ``ClusterConfig.from_name`` /
``config_search_dirs`` (see docs/plans/repo_local_cluster_configs.md).
"""

import os
from pathlib import Path

import pytest

from hyperdrive.config import (
    CONFIG_DIR_ENV_VAR,
    ClusterConfig,
    config_search_dirs,
    package_config_dir,
)
from hyperdrive.cluster_resolver import list_available_clusters


_MINIMAL_CFG = """\
cluster:
  mode: "subprocess"
  base_dir: "."
"""


def _write_cfg(directory: Path, name: str, base_dir: str = ".") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(f'cluster:\n  mode: "subprocess"\n  base_dir: "{base_dir}"\n')
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(CONFIG_DIR_ENV_VAR, raising=False)
    yield


def test_search_order_env_then_repo_then_package(tmp_path, monkeypatch):
    env_dir = tmp_path / "env_cfgs"
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    env_dir.mkdir()

    monkeypatch.chdir(repo)
    monkeypatch.setenv(CONFIG_DIR_ENV_VAR, str(env_dir))

    dirs = config_search_dirs()
    # env dir first, then ./config, ./configs, then the shipped package dir last.
    assert dirs[0] == env_dir
    assert (repo / "config") in dirs
    assert (repo / "configs") in dirs
    assert dirs[-1] == package_config_dir()


def test_repo_local_config_resolves_by_bare_name(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _write_cfg(repo / "config", "proj_gamma", base_dir=str(repo))
    monkeypatch.chdir(repo)

    cfg = ClusterConfig.from_name("proj_gamma")
    assert cfg.cluster.mode == "subprocess"
    assert Path(cfg.cluster.base_dir) == repo


def test_env_dir_shadows_repo_and_package(tmp_path, monkeypatch):
    env_dir = tmp_path / "env_cfgs"
    repo = tmp_path / "repo"
    _write_cfg(env_dir, "dupe", base_dir="/from/env")
    _write_cfg(repo / "config", "dupe", base_dir="/from/repo")

    monkeypatch.chdir(repo)
    monkeypatch.setenv(CONFIG_DIR_ENV_VAR, str(env_dir))

    cfg = ClusterConfig.from_name("dupe")
    assert cfg.cluster.base_dir == "/from/env"


def test_absolute_path_loads_directly(tmp_path):
    path = _write_cfg(tmp_path / "anywhere", "cluster_x", base_dir="/abs/repo")
    # Without the extension (the documented form for -c).
    cfg = ClusterConfig.from_name(str(path.with_suffix("")))
    assert cfg.cluster.base_dir == "/abs/repo"
    # And with the extension.
    cfg2 = ClusterConfig.from_name(str(path))
    assert cfg2.cluster.base_dir == "/abs/repo"


def test_missing_name_raises_with_searched_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        ClusterConfig.from_name("does_not_exist")
    msg = str(excinfo.value)
    assert "does_not_exist" in msg
    assert "Searched:" in msg


def test_explicit_config_dir_is_strict_single_dir(tmp_path):
    _write_cfg(tmp_path / "d", "only_here", base_dir="/explicit")
    cfg = ClusterConfig.from_name("only_here", config_dir=tmp_path / "d")
    assert cfg.cluster.base_dir == "/explicit"
    # A name absent from the explicit dir must NOT fall through to other dirs.
    with pytest.raises(FileNotFoundError):
        ClusterConfig.from_name("missing", config_dir=tmp_path / "d")


def test_list_available_includes_repo_local(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _write_cfg(repo / "config", "repo_cluster")
    monkeypatch.chdir(repo)
    names = list_available_clusters()
    assert "repo_cluster" in names
