"""Tests for the bespoke `extends:` config composition (see config.py).

This is a plain per-key deep-merge (NOT Hydra): bases merge in listed order
(later wins), then the child's own keys win over all bases.
"""

from pathlib import Path

import pytest

from hyperdrive.config import ClusterConfig, _deep_merge


def _w(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_deep_merge_nested_and_replace():
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2], "s": "b"}
    over = {"a": {"y": 3, "z": 4}, "l": [9], "s": "o"}
    out = _deep_merge(base, over)
    assert out == {"a": {"x": 1, "y": 3, "z": 4}, "l": [9], "s": "o"}
    # inputs are not mutated
    assert base["a"] == {"x": 1, "y": 2}


def test_single_extends_child_wins(tmp_path):
    _w(tmp_path, "base.yaml", 'cluster:\n  mode: "ssh"\n  hostname: "h"\nslurm:\n  partition: "P"\n')
    _w(tmp_path, "child.yaml", 'extends: base\nslurm:\n  partition: "Q"\n')
    c = ClusterConfig.from_name("child", config_dir=tmp_path)
    assert c.cluster.hostname == "h"     # inherited from base
    assert c.slurm.partition == "Q"      # child wins


def test_list_extends_order_and_deep_merge(tmp_path):
    _w(tmp_path, "clusters/m.yaml",
       'cluster:\n  hostname: "m"\nslurm:\n  partition: "mi210"\nmodel_stage:\n  scratch_base: "/scratch/x"\n')
    _w(tmp_path, "projects/p.yaml",
       'cluster:\n  base_dir: "/repo"\nmodel_stage:\n  paths: ["a", "b"]\n')
    _w(tmp_path, "combo.yaml", 'extends: [clusters/m, projects/p]\ncluster:\n  mode: "ssh"\n')
    c = ClusterConfig.from_name("combo", config_dir=tmp_path)
    assert c.cluster.mode == "ssh"                    # combo
    assert c.cluster.hostname == "m"                  # machine profile
    assert c.cluster.base_dir == "/repo"              # project overlay
    assert c.slurm.partition == "mi210"               # machine profile
    # per-key deep merge inside model_stage: machine scratch_base + project paths
    assert c.model_stage.scratch_base == "/scratch/x"
    assert c.model_stage.paths == ["a", "b"]


def test_later_base_wins(tmp_path):
    _w(tmp_path, "a.yaml", 'cluster:\n  hostname: "A"\n')
    _w(tmp_path, "b.yaml", 'cluster:\n  hostname: "B"\n')
    _w(tmp_path, "c.yaml", "extends: [a, b]\n")
    c = ClusterConfig.from_name("c", config_dir=tmp_path)
    assert c.cluster.hostname == "B"     # later base wins over earlier


def test_diamond_allowed(tmp_path):
    _w(tmp_path, "base.yaml", 'slurm:\n  partition: "P"\n')
    _w(tmp_path, "left.yaml", 'extends: base\ncluster:\n  hostname: "L"\n')
    _w(tmp_path, "right.yaml", 'extends: base\ncluster:\n  hostname: "R"\n')
    _w(tmp_path, "d.yaml", "extends: [left, right]\n")
    c = ClusterConfig.from_name("d", config_dir=tmp_path)
    assert c.slurm.partition == "P"      # common base reached via two branches
    assert c.cluster.hostname == "R"


def test_cycle_detected(tmp_path):
    _w(tmp_path, "a.yaml", "extends: b\n")
    _w(tmp_path, "b.yaml", "extends: a\n")
    with pytest.raises(ValueError, match="Cyclic"):
        ClusterConfig.from_name("a", config_dir=tmp_path)


def test_missing_base_raises(tmp_path):
    _w(tmp_path, "child.yaml", "extends: nope\n")
    with pytest.raises(FileNotFoundError):
        ClusterConfig.from_name("child", config_dir=tmp_path)


def test_no_extends_is_unchanged(tmp_path):
    _w(tmp_path, "plain.yaml", 'cluster:\n  mode: "subprocess"\n  base_dir: "/x"\n')
    c = ClusterConfig.from_name("plain", config_dir=tmp_path)
    assert c.cluster.mode == "subprocess"
    assert c.cluster.base_dir == "/x"


def test_extends_via_from_yaml_absolute(tmp_path):
    """A file loaded by absolute path also composes its extends bases."""
    _w(tmp_path, "base.yaml", 'slurm:\n  partition: "Z"\n')
    child = _w(tmp_path, "child.yaml", 'extends: base\ncluster:\n  mode: "local"\n')
    c = ClusterConfig.from_yaml(child)
    assert c.slurm.partition == "Z"
    assert c.cluster.mode == "local"


def test_shipped_example_combo_composes():
    """The shipped remote_example composes machine + project + combo layers.

    Uses the example templates rather than a site-specific profile, so the
    assertion holds in any checkout.
    """
    c = ClusterConfig.from_name("remote_example")
    assert c.cluster.mode == "ssh"                                   # combo
    assert c.cluster.hostname == "example"                           # clusters/example_slurm_gpu
    assert c.slurm.partition == "gpu"                                # clusters/example_slurm_gpu
    assert c.cluster.base_dir == "/absolute/path/to/your/checkout"   # projects/example_project
    assert c.sync.strategy == "git"                                  # projects/example_project


def test_combo_inherits_machine_quirks():
    """A combo inherits model_stage + python_init from its machine profile.

    These two blocks live on the machine because they describe how that
    machine behaves, not what the project wants.
    """
    c = ClusterConfig.from_name("remote_example")
    assert c.model_stage.enabled is True
    assert "wan21/Wan2.1-T2V-1.3B" in c.model_stage.paths
    assert c.python_init.pythonpath_prepend == ["hyperdrive/site/example"]
