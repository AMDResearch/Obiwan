"""Experiment configuration for Hyperdrive.

An experiment YAML composes four concerns:
  - experiment metadata (name, description, tags)
  - task definition (script, Hydra config_name, overrides)
  - cluster reference (name of a hyperdrive/configs/*.yaml file)
  - resource overrides (optional SLURM parameter overrides)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class TaskConfig:
    """What to run: a Python script with optional Hydra configuration."""

    script: str
    config_name: Optional[str] = None
    overrides: List[str] = field(default_factory=list)


@dataclass
class ResourceOverrides:
    """Optional SLURM resource overrides applied on top of cluster defaults."""

    nodes: Optional[int] = None
    gpus_per_node: Optional[int] = None
    time_limit: Optional[str] = None
    cpus_per_task: Optional[int] = None
    ntasks: Optional[int] = None
    partition: Optional[str] = None
    mem_per_node: Optional[str] = None


@dataclass
class ExperimentMetadata:
    """Human-readable metadata about the experiment."""

    name: str
    description: str = ""
    tags: List[str] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    """Complete experiment definition loaded from a YAML file.

    ``cluster`` is optional: when omitted, the submit-time cluster is resolved
    from ``--cluster/-c``, then ``HYPERDRIVE_DEFAULT_CLUSTER``, then
    ``~/.hyperdrive/config.yaml`` (see :func:`hyperdrive.cluster_resolver.resolve_cluster_for_job`).
    """

    experiment: ExperimentMetadata
    task: TaskConfig
    cluster: Optional[str] = None
    resources: ResourceOverrides = field(default_factory=ResourceOverrides)
    source_path: Optional[Path] = field(default=None, repr=False)

    # ------------------------------------------------------------------ #
    # Loaders
    # ------------------------------------------------------------------ #

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        """Load and validate an experiment config from *path*."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Experiment config not found: {path}")

        with open(path, "r") as fh:
            data = yaml.safe_load(fh)

        if not isinstance(data, dict):
            raise ValueError(f"Experiment config must be a YAML mapping: {path}")

        return cls._from_dict(data, source_path=path)

    @classmethod
    def _from_dict(
        cls, data: Dict[str, Any], source_path: Optional[Path] = None
    ) -> "ExperimentConfig":
        exp_data = data.get("experiment")
        if not exp_data or "name" not in exp_data:
            raise ValueError("experiment.name is required")

        task_data = data.get("task")
        if not task_data or "script" not in task_data:
            raise ValueError("task.script is required")

        # ``cluster`` is optional; when omitted it is resolved at submit time
        # from the --cluster flag / env / user default (see cli.run).
        cluster = data.get("cluster")

        metadata = ExperimentMetadata(
            name=exp_data["name"],
            description=exp_data.get("description", ""),
            tags=exp_data.get("tags", []),
        )

        task = TaskConfig(
            script=task_data["script"],
            config_name=task_data.get("config_name"),
            overrides=task_data.get("overrides", []),
        )

        res_data = data.get("resources", {})
        resources = ResourceOverrides(
            nodes=res_data.get("nodes"),
            gpus_per_node=res_data.get("gpus_per_node"),
            time_limit=res_data.get("time_limit"),
            cpus_per_task=res_data.get("cpus_per_task"),
            ntasks=res_data.get("ntasks"),
            partition=res_data.get("partition"),
            mem_per_node=res_data.get("mem_per_node"),
        )

        return cls(
            experiment=metadata,
            task=task,
            cluster=cluster,
            resources=resources,
            source_path=source_path,
        )

    # ------------------------------------------------------------------ #
    # Command builder
    # ------------------------------------------------------------------ #

    def build_command(
        self,
        output_dir: str,
        extra_overrides: Optional[List[str]] = None,
    ) -> str:
        """Build the full ``python <script> ...`` command string.

        Override precedence is:

            1. ``task.overrides`` from the experiment YAML (lowest)
            2. Hyperdrive's auto-injected ``output_dir=<run_dir>`` (middle)
            3. ``extra_overrides`` from CLI ``-o`` flags (highest)

        Duplicate **bare** Hydra assignments (``key=value`` without ``+``,
        ``++``, or ``~``) are de-duplicated last-wins so the rendered
        command stays unambiguous when read by humans inspecting the
        SLURM script. ``+key=...``, ``++key=...``, and ``~key`` overrides
        are passed through unchanged because they have distinct Hydra
        semantics (add / force-set / delete) and must not be silently
        merged with bare assignments.
        """
        parts: List[str] = ["python", self.task.script]

        if self.task.config_name:
            parts.append(f"--config-name={self.task.config_name}")

        all_overrides: List[str] = list(self.task.overrides)
        all_overrides.append(f"output_dir={output_dir}")
        if extra_overrides:
            all_overrides.extend(extra_overrides)

        for ov in _dedup_overrides(all_overrides):
            parts.append(_shell_safe_override(ov))

        return " ".join(parts)

    # ------------------------------------------------------------------ #
    # Serialisation (for snapshot in run directory)
    # ------------------------------------------------------------------ #

    def to_yaml(self) -> str:
        """Serialise back to YAML (used to freeze a snapshot in the run dir)."""
        data: Dict[str, Any] = {
            "experiment": {
                "name": self.experiment.name,
                "description": self.experiment.description,
                "tags": self.experiment.tags,
            },
            "task": {
                "script": self.task.script,
            },
        }
        if self.cluster:
            data["cluster"] = self.cluster
        if self.task.config_name:
            data["task"]["config_name"] = self.task.config_name
        if self.task.overrides:
            data["task"]["overrides"] = self.task.overrides

        res: Dict[str, Any] = {}
        for fld in (
            "nodes",
            "gpus_per_node",
            "time_limit",
            "cpus_per_task",
            "ntasks",
            "partition",
            "mem_per_node",
        ):
            val = getattr(self.resources, fld)
            if val is not None:
                res[fld] = val
        if res:
            data["resources"] = res

        return yaml.dump(data, default_flow_style=False, sort_keys=False)


def _shell_safe_override(override: str) -> str:
    """Wrap a Hydra override in single quotes if it contains shell-sensitive chars."""
    needs_quoting = any(ch in override for ch in ('"', "'", " ", "(", ")", "$", ";"))
    if needs_quoting:
        escaped = override.replace("'", "'\\''")
        return f"'{escaped}'"
    return override


def _bare_set_key(override: str) -> Optional[str]:
    """Return the dotted key for a bare ``key=value`` Hydra override.

    Returns ``None`` for anything that should not participate in
    de-duplication: overrides that use Hydra's add (``+``), force
    (``++``), or delete (``~``) operators, and strings that don't
    look like ``key=value`` at all.
    """
    if not override or override[0] in ("+", "~"):
        return None
    eq = override.find("=")
    if eq <= 0:
        return None
    return override[:eq]


def _dedup_overrides(overrides: List[str]) -> List[str]:
    """De-duplicate bare ``key=value`` Hydra overrides, last write wins.

    The relative order of the surviving overrides matches the input order
    of their *last* occurrence. Overrides for which :func:`_bare_set_key`
    returns ``None`` (operator-prefixed, or non-key=value strings) are
    always retained at their original position.
    """
    last_idx_for_key: Dict[str, int] = {}
    for i, ov in enumerate(overrides):
        key = _bare_set_key(ov)
        if key is not None:
            last_idx_for_key[key] = i

    out: List[str] = []
    for i, ov in enumerate(overrides):
        key = _bare_set_key(ov)
        if key is None or last_idx_for_key.get(key) == i:
            out.append(ov)
    return out
