"""Tests for ``ExperimentConfig.build_command`` override de-duplication.

Verifies the precedence chain documented in :meth:`ExperimentConfig.build_command`:

    YAML ``task.overrides``  <  Hyperdrive auto ``output_dir=...``  <  CLI ``-o``

with bare ``key=value`` duplicates collapsed last-wins, and Hydra's
``+``, ``++``, ``~`` operator overrides passed through verbatim.
"""

from __future__ import annotations

from typing import List

import pytest

from hyperdrive.experiment import (
    ExperimentConfig,
    ExperimentMetadata,
    TaskConfig,
    _bare_set_key,
    _dedup_overrides,
)


def _make_experiment(overrides: List[str], config_name: str = "config_t2v_1.3b") -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="unit-test"),
        task=TaskConfig(script="main.py", config_name=config_name, overrides=list(overrides)),
        cluster="local_test",
    )


# ---------------------------------------------------------------------------
# _bare_set_key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override,expected",
    [
        ("prompt=A", "prompt"),
        ("model.dit.attention_type=flash", "model.dit.attention_type"),
        ('prompt="A red fox"', "prompt"),
        ("output_dir=/x", "output_dir"),
        # operator-prefixed overrides do not participate in dedup
        ("+prompt=A", None),
        ("++prompt=A", None),
        ("~prompt", None),
        ("~prompt=A", None),
        # malformed / non key=value -> no dedup
        ("prompt", None),
        ("=value", None),
        ("", None),
    ],
)
def test_bare_set_key(override: str, expected):
    assert _bare_set_key(override) == expected


# ---------------------------------------------------------------------------
# _dedup_overrides
# ---------------------------------------------------------------------------


def test_dedup_simple_last_wins():
    out = _dedup_overrides(["prompt=A", "prompt=B"])
    assert out == ["prompt=B"]


def test_dedup_dotted_key():
    out = _dedup_overrides([
        "model.dit.attention_type=vanilla",
        "model.dit.attention_type=flash",
    ])
    assert out == ["model.dit.attention_type=flash"]


def test_dedup_keeps_last_position():
    """Survivor preserves the *last* occurrence's index in the input list."""
    out = _dedup_overrides([
        "prompt=A",            # dropped
        "seed=42",             # kept (no dup)
        "image_path=foo.png",  # kept (no dup)
        "prompt=B",            # kept (last)
    ])
    assert out == ["seed=42", "image_path=foo.png", "prompt=B"]


def test_dedup_unrelated_keys_preserved():
    args = ["a=1", "b=2", "c=3"]
    assert _dedup_overrides(args) == args


def test_dedup_passthrough_for_operators():
    """+, ++, ~ overrides do NOT merge with bare assignments."""
    out = _dedup_overrides(["prompt=A", "+prompt=B"])
    assert out == ["prompt=A", "+prompt=B"]

    out = _dedup_overrides(["prompt=A", "++prompt=B"])
    assert out == ["prompt=A", "++prompt=B"]

    out = _dedup_overrides(["prompt=A", "~prompt"])
    assert out == ["prompt=A", "~prompt"]


def test_dedup_only_collapses_consecutive_bare_sets_for_same_key():
    """Three bare-set occurrences collapse to the last one only."""
    out = _dedup_overrides(["prompt=A", "prompt=B", "prompt=C"])
    assert out == ["prompt=C"]


def test_dedup_independent_subtrees():
    """Different dotted keys are independent even if they share a prefix."""
    args = [
        "model.dit.attention_type=flash",
        "model.dit.dim=1536",
        "model.vae.tile=true",
    ]
    assert _dedup_overrides(args) == args


# ---------------------------------------------------------------------------
# build_command
# ---------------------------------------------------------------------------


def test_build_command_emits_config_name_first():
    exp = _make_experiment([])
    cmd = exp.build_command(output_dir="/run/out")
    parts = cmd.split()
    assert parts[0] == "python"
    assert parts[1] == "main.py"
    assert parts[2] == "--config-name=config_t2v_1.3b"


def test_build_command_no_config_name():
    exp = ExperimentConfig(
        experiment=ExperimentMetadata(name="unit-test"),
        task=TaskConfig(script="main.py", overrides=["seed=42"]),
        cluster="local_test",
    )
    cmd = exp.build_command(output_dir="/run/out")
    parts = cmd.split()
    assert parts[:2] == ["python", "main.py"]
    assert all(not p.startswith("--config-name=") for p in parts)


def test_build_command_dedups_yaml_vs_cli_prompt():
    """The original I2V regression: YAML prompt vs CLI prompt should collapse."""
    exp = _make_experiment(['prompt="A cat surfing on a wave"'])
    cmd = exp.build_command(
        output_dir="/runs/abc/output",
        extra_overrides=['prompt="A red fox darting"', "seed=-1"],
    )
    # only the CLI prompt survives, exactly once
    assert cmd.count("prompt=") == 1
    assert "A red fox darting" in cmd
    assert "A cat surfing on a wave" not in cmd
    assert "seed=-1" in cmd
    assert "output_dir=/runs/abc/output" in cmd


def test_build_command_output_dir_precedence_cli_wins():
    """CLI -o output_dir=... overrides Hyperdrive's auto output_dir."""
    exp = _make_experiment([])
    cmd = exp.build_command(
        output_dir="/auto/dir",
        extra_overrides=["output_dir=/cli/dir"],
    )
    assert cmd.count("output_dir=") == 1
    assert "output_dir=/cli/dir" in cmd
    assert "output_dir=/auto/dir" not in cmd


def test_build_command_output_dir_precedence_yaml_loses_to_auto():
    """YAML output_dir is overridden by Hyperdrive's auto output_dir.

    This is a behaviour change vs. the prior special-case logic. The auto
    output_dir is what makes ``runs/<id>/`` correct on every submission;
    pinning it from the YAML would silently break the run-directory
    contract. Users who really want a fixed output_dir should pass it
    via CLI ``-o`` (which still wins).
    """
    exp = _make_experiment(["output_dir=/yaml/dir"])
    cmd = exp.build_command(output_dir="/auto/dir")
    assert "output_dir=/yaml/dir" not in cmd
    assert "output_dir=/auto/dir" in cmd


def test_build_command_preserves_operator_overrides():
    exp = _make_experiment([])
    cmd = exp.build_command(
        output_dir="/runs/x",
        extra_overrides=["+model.dit.dim=1536", "~prompt", "++seed=7"],
    )
    assert "+model.dit.dim=1536" in cmd
    assert "~prompt" in cmd
    assert "++seed=7" in cmd


def test_build_command_shell_quotes_values_with_spaces():
    exp = _make_experiment([])
    cmd = exp.build_command(
        output_dir="/runs/x",
        extra_overrides=['prompt="hello world"'],
    )
    # the override should be wrapped in single quotes by _shell_safe_override
    assert "'prompt=\"hello world\"'" in cmd


def test_build_command_extra_overrides_appended_after_yaml():
    """Order check: YAML overrides come before CLI extras (modulo dedup)."""
    exp = _make_experiment(["seed=42", "guide_scale=5.0"])
    cmd = exp.build_command(
        output_dir="/runs/x",
        extra_overrides=["sampling_steps=10"],
    )
    seed_idx = cmd.index("seed=42")
    guide_idx = cmd.index("guide_scale=5.0")
    out_idx = cmd.index("output_dir=/runs/x")
    sampling_idx = cmd.index("sampling_steps=10")
    assert seed_idx < guide_idx < out_idx < sampling_idx


def test_build_command_idempotent_when_no_dups():
    """Without duplicates, every input override appears verbatim in order."""
    exp = _make_experiment(["a=1", "b=2"])
    cmd = exp.build_command(
        output_dir="/runs/x",
        extra_overrides=["c=3", "d=4"],
    )
    parts = cmd.split()
    # python main.py --config-name=... a=1 b=2 output_dir=/runs/x c=3 d=4
    assert parts[3:] == ["a=1", "b=2", "output_dir=/runs/x", "c=3", "d=4"]
