"""Configuration management for Hyperdrive cluster operations."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Any
import yaml


# --------------------------------------------------------------------------- #
# Cluster-config discovery
# --------------------------------------------------------------------------- #

# Projects can point Hyperdrive at repo-local cluster-config directories via
# this env var (``os.pathsep``-separated), so ``-c <name>`` resolves a bare name
# without symlinking configs into the installed package tree.
CONFIG_DIR_ENV_VAR = "HYPERDRIVE_CONFIG_DIR"

# Conventional repo-local config directories, searched relative to the current
# working directory (normally the project root when invoking ``hyperdrive``).
REPO_LOCAL_CONFIG_DIRNAMES = ("config", "configs")


def package_config_dir() -> Path:
    """Cluster configs that ship inside the installed hyperdrive package."""
    return Path(__file__).parent.parent / "configs"


def config_search_dirs() -> List[Path]:
    """Ordered directories searched for a bare ``<name>.yaml`` cluster config.

    Order (first existing match wins in :meth:`ClusterConfig.from_name`):
      1. Each directory in ``$HYPERDRIVE_CONFIG_DIR`` (``os.pathsep``-separated).
      2. Repo-local ``./config`` and ``./configs`` (relative to the cwd).
      3. The package ``configs/`` dir shipped with hyperdrive (always included
         last, so existing setups keep resolving exactly as before).

    Duplicates are removed while preserving order.
    """
    dirs: List[Path] = []
    for part in os.environ.get(CONFIG_DIR_ENV_VAR, "").split(os.pathsep):
        part = part.strip()
        if part:
            dirs.append(Path(part).expanduser())
    cwd = Path.cwd()
    dirs.extend(cwd / name for name in REPO_LOCAL_CONFIG_DIRNAMES)
    dirs.append(package_config_dir())

    seen: set = set()
    unique: List[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


# --------------------------------------------------------------------------- #
# Config composition (`extends:` deep-merge)
# --------------------------------------------------------------------------- #
#
# Hyperdrive's own cluster configs support a lightweight, bespoke inheritance
# via a top-level ``extends:`` key (a base name or ordered list of base names).
# This is NOT Hydra composition (no OmegaConf, no ``defaults:`` grammar, no
# ``${...}`` interpolation) -- it is a plain per-key deep-merge of raw YAML
# dicts, matching docs/roadmap.md section 3. Keeping it dependency-free lets the
# package stay project-agnostic, and leaves ``~``/``${VAR}`` in values (e.g.
# base_dir) to be expanded on the *remote* target rather than at load time.
#
# Layering used by this repo:
#   clusters/<machine>.yaml  (machine facts)   <- base
#   projects/<project>.yaml  (project facts)   <- base (wins over machine)
#   <combo>.yaml             (mode + overrides) <- child (wins over both)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` onto ``base`` (override wins).

    Nested dict values merge per-key; lists and scalars are replaced wholesale.
    Returns a new dict; the inputs are not mutated.
    """
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _locate_config_file(
    config_name: str,
    config_dir: Optional[Path] = None,
    extra_dirs: Optional[List[Path]] = None,
) -> Path:
    """Resolve a cluster-config *name* (or path) to a file on disk.

    - Absolute path (with or without ``.yaml``) -> that file.
    - ``config_dir`` given -> ``<config_dir>/<name>.yaml`` (strict single dir).
    - Otherwise search ``extra_dirs`` (if any) then :func:`config_search_dirs`;
      first existing match wins. ``name`` may include a subdir, e.g.
      ``"clusters/example_slurm_gpu"`` or ``"projects/example_project"``.

    Raises:
        FileNotFoundError: if no matching file exists.
    """
    name_path = Path(config_name)
    if name_path.is_absolute():
        candidate = name_path if name_path.suffix == ".yaml" else name_path.with_suffix(".yaml")
        if not candidate.is_file():
            raise FileNotFoundError(f"Config file not found: {candidate}")
        return candidate

    if config_dir is not None:
        candidate = Path(config_dir) / f"{config_name}.yaml"
        if not candidate.is_file():
            raise FileNotFoundError(f"Config file not found: {candidate}")
        return candidate

    searched: List[Path] = []
    for directory in list(extra_dirs or []) + config_search_dirs():
        candidate = Path(directory) / f"{config_name}.yaml"
        searched.append(candidate)
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Cluster config '{config_name}' not found. Searched:\n"
        + "\n".join(f"  - {p}" for p in searched)
        + f"\n(set ${CONFIG_DIR_ENV_VAR} or add ./config/{config_name}.yaml, "
        "or pass an absolute path to -c)."
    )


def _load_yaml_mapping(path: Path) -> Dict[str, Any]:
    """Load a YAML file, returning a dict ({} for empty files)."""
    with open(path, "r") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def _compose_file(
    path: Path,
    config_dir: Optional[Path],
    stack: frozenset,
) -> Dict[str, Any]:
    """Load ``path`` and recursively apply its ``extends:`` bases (deep-merge).

    Merge order: bases in listed order (later base wins), then this file's own
    keys on top. ``stack`` is the current lineage of resolved paths for cycle
    detection; diamond inheritance (two files extending a common base) is
    allowed because each branch gets its own lineage.
    """
    key = str(path.resolve())
    if key in stack:
        raise ValueError(
            f"Cyclic 'extends' detected while loading {path} "
            f"(lineage: {sorted(stack)})"
        )

    raw = _load_yaml_mapping(path)
    extends = raw.pop("extends", None)
    if not extends:
        return raw

    bases = [extends] if isinstance(extends, str) else list(extends)
    child_stack = stack | {key}
    merged: Dict[str, Any] = {}
    for base_name in bases:
        base_path = _locate_config_file(base_name, config_dir, extra_dirs=[path.parent])
        merged = _deep_merge(merged, _compose_file(base_path, config_dir, child_stack))
    return _deep_merge(merged, raw)


@dataclass
class SubprocessConfig:
    """Settings for ``cluster.mode: subprocess`` (local workstation, no SLURM)."""

    venv_relative_path: str = "venv"
    inherit_env: bool = True
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class ClusterConnectionConfig:
    """Configuration for cluster connection (SSH, local SLURM, or subprocess)."""

    mode: Literal["ssh", "local", "subprocess"] = "ssh"
    hostname: Optional[str] = None
    username: str = field(default_factory=lambda: os.environ.get("USER", ""))
    port: int = 22
    key_file: Optional[str] = None
    password: Optional[str] = None
    base_dir: str = "."
    remote_branch: str = "dev"
    # When True (ssh mode only), resolve ``hostname`` through ``~/.ssh/config``
    # so host aliases, per-host User/Port/IdentityFile, and ProxyJump/
    # ProxyCommand work without duplicating them in the cluster YAML. Explicit
    # YAML fields still win over ssh-config-derived values. Inert in local/
    # subprocess mode.
    use_ssh_config: bool = True
    # Optional explicit jump host used as a paramiko ``sock`` (e.g. ``"bastion"``
    # or ``"user@host:22"``). Overrides any ProxyJump found in ``~/.ssh/config``.
    # Only consulted in ssh mode.
    proxy_jump: Optional[str] = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.mode == "ssh":
            if not self.hostname:
                raise ValueError("hostname is required when mode is 'ssh'")
        if self.mode == "subprocess":
            if not (self.base_dir and str(self.base_dir).strip() not in ("", "~")):
                raise ValueError(
                    "cluster.base_dir must be set to your project repo root when mode is 'subprocess'"
                )
        if not self.username:
            raise ValueError("username is required or USER env var must be set")


@dataclass
class SlurmConfig:
    """Configuration for SLURM job submission."""
    
    partition: str = "gpu"
    default_nodes: int = 1
    default_ntasks: int = 1
    default_ntasks_per_node: int = 1
    default_cpus_per_task: int = 1
    default_gpus_per_node: Optional[int] = None  # GPUs per node (None = no GPU requirement)
    default_time_limit: str = "24:00:00"
    default_mem_per_node: Optional[str] = None  # e.g., "64GB"
    account: Optional[str] = None  # For accounting
    qos: Optional[str] = None  # Quality of service
    constraint: Optional[str] = None  # Node constraints


@dataclass
class SyncConfig:
    """Configuration for code synchronization."""

    # How ssh-mode submits get code onto the cluster:
    #   "git"   - commit + push to origin, then fetch/checkout/pull on the
    #             cluster (default; requires the cluster to reach the git remote).
    #   "rsync" - push the local working tree straight to base_dir over ssh
    #             (no git remote needed on the cluster; can launch uncommitted
    #             code). Honors exclude_patterns; always skips .git/ and runs/.
    strategy: str = "git"
    auto_commit: bool = True
    auto_update_venv: bool = True
    commit_message_prefix: str = "[hyperdrive]"
    venv_setup_command: str = "make venv"
    requirements_files: List[str] = field(default_factory=lambda: ["requirements.txt"])
    exclude_patterns: List[str] = field(default_factory=lambda: [
        "*.pyc",
        "__pycache__",
        "venv/",
        "output/",
        "logs/",
        "*.log",
        ".git/",
        "models/",
        "checkpoints/",
        "cluster_results/",
    ])

    def __post_init__(self):
        if self.strategy not in ("git", "rsync"):
            raise ValueError(
                f"sync.strategy must be 'git' or 'rsync', got {self.strategy!r}"
            )


@dataclass
class ResultsConfig:
    """Configuration for results fetching."""
    
    auto_fetch: bool = True
    fetch_patterns: List[str] = field(default_factory=lambda: [
        "checkpoints/",
        "logs/",
        "output/",
        "*.log",
    ])
    local_results_dir: str = "cluster_results"
    compress_before_transfer: bool = True


@dataclass
class MonitorConfig:
    """Configuration for job monitoring."""
    
    poll_interval: int = 30  # seconds
    log_tail_lines: int = 50
    enable_notifications: bool = False
    max_poll_duration: int = 86400  # 24 hours in seconds


@dataclass
class PythonInitConfig:
    """Optional per-cluster Python startup customization.

    Each path in ``pythonpath_prepend`` is resolved as
    ``${base_dir}/<rel>`` and prepended to ``PYTHONPATH`` before the task's
    Python interpreter starts. Any ``sitecustomize.py`` (or ``usercustomize.py``)
    inside that directory is then auto-imported by the standard ``site`` module
    at interpreter startup.

    This is the supported hook for cluster-specific PyTorch/runtime knobs
    that must be applied before user code runs (e.g., a lockfile workaround
    for a backend cache on a shared filesystem; see
    ``hyperdrive/site/example/sitecustomize.py``). Inert
    when the list is empty; the SLURM template's conditional block renders
    nothing in that case.
    """

    pythonpath_prepend: List[str] = field(default_factory=list)


@dataclass
class ModelStageConfig:
    """Optional per-cluster model staging to node-local scratch.

    When ``enabled`` is True, the SLURM job script rsyncs the listed snapshot
    paths from ``${base_dir}/${source}`` (shared FS) to
    ``${scratch_base}/models/<path>`` (node-local) before running the task,
    then runs the task from a per-job ephemeral workdir on scratch whose
    ``models/`` is a symlink to the staged copy. This avoids many-node
    parallel reads against a shared NFS mount.

    All other fields are inert when ``enabled`` is False; the SLURM template
    short-circuits the staging block and behaves bit-for-bit as before.
    """

    enabled: bool = False
    source: str = "models"  # relative to base_dir on shared FS
    scratch_base: str = "/scratch/${USER}/hyperdrive"  # node-local root
    paths: List[str] = field(default_factory=list)  # subdirs under source/ to stage
    rsync_args: str = "-a --info=stats1 --exclude .cache/"


@dataclass
class ClusterConfig:
    """Main configuration for Hyperdrive cluster management."""
    
    cluster: ClusterConnectionConfig
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    subprocess: SubprocessConfig = field(default_factory=SubprocessConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    results: ResultsConfig = field(default_factory=ResultsConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    model_stage: ModelStageConfig = field(default_factory=ModelStageConfig)
    python_init: PythonInitConfig = field(default_factory=PythonInitConfig)
    
    @classmethod
    def from_yaml(cls, config_path: Path) -> "ClusterConfig":
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            ClusterConfig instance
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        # Compose any ``extends:`` bases (no-op when the file has none), then
        # build the dataclasses from the merged mapping.
        raw = _compose_file(config_path, config_dir=None, stack=frozenset())
        return cls.from_dict(raw)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClusterConfig":
        """Create configuration from dictionary.
        
        Args:
            data: Configuration dictionary
            
        Returns:
            ClusterConfig instance
        """
        # Parse cluster connection config
        cluster_data = data.get("cluster", {})
        cluster_config = ClusterConnectionConfig(**cluster_data)

        sp_data = data.get("subprocess") or {}
        sp_allowed = ("venv_relative_path", "inherit_env", "env")
        sp_kwargs = {k: v for k, v in sp_data.items() if k in sp_allowed}
        subprocess_config = SubprocessConfig(**sp_kwargs)
        
        # Parse SLURM config
        slurm_data = data.get("slurm", {})
        slurm_config = SlurmConfig(**slurm_data)
        
        # Parse sync config
        sync_data = data.get("sync", {})
        sync_config = SyncConfig(**sync_data)
        
        # Parse results config
        results_data = data.get("results", {})
        results_config = ResultsConfig(**results_data)
        
        # Parse monitor config
        monitor_data = data.get("monitor", {})
        monitor_config = MonitorConfig(**monitor_data)

        # Parse model_stage config (optional, default-disabled)
        ms_data = data.get("model_stage") or {}
        model_stage_config = ModelStageConfig(**ms_data)

        # Parse python_init config (optional, default-empty list)
        pi_data = data.get("python_init") or {}
        python_init_config = PythonInitConfig(**pi_data)

        return cls(
            cluster=cluster_config,
            slurm=slurm_config,
            subprocess=subprocess_config,
            sync=sync_config,
            results=results_config,
            monitor=monitor_config,
            model_stage=model_stage_config,
            python_init=python_init_config,
        )
    
    @classmethod
    def from_name(cls, config_name: str, config_dir: Optional[Path] = None) -> "ClusterConfig":
        """Load configuration by name.

        ``config_name`` may be either:
          * a **bare name** (e.g. ``"remote_example"``), resolved as
            ``<dir>/<name>.yaml`` against the config search dirs (see
            :func:`config_search_dirs`) — first existing match wins; or
          * an **absolute path** (with or without the ``.yaml`` suffix) to a
            config file anywhere on disk.

        Args:
            config_name: Bare config name or absolute path.
            config_dir: If given, search ONLY this directory (preserves the
                strict single-dir behavior used by callers/tests).

        Returns:
            ClusterConfig instance

        Raises:
            FileNotFoundError: If no matching config file exists.

        ``extends:`` bases are resolved with the same ``config_dir`` (when
        given) so strict single-directory loading stays self-contained.
        """
        path = _locate_config_file(config_name, config_dir)
        raw = _compose_file(path, config_dir=config_dir, stack=frozenset())
        return cls.from_dict(raw)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.
        
        Returns:
            Configuration as dictionary
        """
        return {
            "cluster": {
                "mode": self.cluster.mode,
                "hostname": self.cluster.hostname,
                "username": self.cluster.username,
                "port": self.cluster.port,
                "key_file": self.cluster.key_file,
                "base_dir": self.cluster.base_dir,
                "remote_branch": self.cluster.remote_branch,
                "use_ssh_config": self.cluster.use_ssh_config,
                "proxy_jump": self.cluster.proxy_jump,
            },
            "subprocess": {
                "venv_relative_path": self.subprocess.venv_relative_path,
                "inherit_env": self.subprocess.inherit_env,
                "env": self.subprocess.env,
            },
            "slurm": {
                "partition": self.slurm.partition,
                "default_nodes": self.slurm.default_nodes,
                "default_ntasks": self.slurm.default_ntasks,
                "default_ntasks_per_node": self.slurm.default_ntasks_per_node,
                "default_cpus_per_task": self.slurm.default_cpus_per_task,
                "default_gpus_per_node": self.slurm.default_gpus_per_node,
                "default_time_limit": self.slurm.default_time_limit,
                "default_mem_per_node": self.slurm.default_mem_per_node,
                "account": self.slurm.account,
                "qos": self.slurm.qos,
                "constraint": self.slurm.constraint,
            },
            "sync": {
                "strategy": self.sync.strategy,
                "auto_commit": self.sync.auto_commit,
                "auto_update_venv": self.sync.auto_update_venv,
                "commit_message_prefix": self.sync.commit_message_prefix,
                "venv_setup_command": self.sync.venv_setup_command,
                "requirements_files": list(self.sync.requirements_files),
                "exclude_patterns": self.sync.exclude_patterns,
            },
            "results": {
                "auto_fetch": self.results.auto_fetch,
                "fetch_patterns": self.results.fetch_patterns,
                "local_results_dir": self.results.local_results_dir,
                "compress_before_transfer": self.results.compress_before_transfer,
            },
            "monitor": {
                "poll_interval": self.monitor.poll_interval,
                "log_tail_lines": self.monitor.log_tail_lines,
                "enable_notifications": self.monitor.enable_notifications,
                "max_poll_duration": self.monitor.max_poll_duration,
            },
            "model_stage": {
                "enabled": self.model_stage.enabled,
                "source": self.model_stage.source,
                "scratch_base": self.model_stage.scratch_base,
                "paths": list(self.model_stage.paths),
                "rsync_args": self.model_stage.rsync_args,
            },
            "python_init": {
                "pythonpath_prepend": list(self.python_init.pythonpath_prepend),
            },
        }
    
    def save(self, config_path: Path) -> None:
        """Save configuration to YAML file.
        
        Args:
            config_path: Path to save configuration
        """
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
