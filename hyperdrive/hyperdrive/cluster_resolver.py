"""Resolve which cluster config a CLI subcommand should use.

The resolver is the single source of truth for "which cluster is this
command targeting?" across ``hyperdrive monitor / status / logs / fetch /
cancel / list / config``. It exists because a single hardcoded CLI default
produced silent mismatches when the user was on a different cluster than
the one the job was submitted from.

Resolution order (first match wins):

1. ``explicit`` -- value of the CLI ``--cluster/-c`` flag.
2. DB binding -- ``jobs.cluster_config`` column for ``job_id`` (see
   :mod:`hyperdrive.state`). Only consulted when ``job_id`` is given.
3. ``HYPERDRIVE_DEFAULT_CLUSTER`` environment variable.
4. ``default_cluster:`` key in ``~/.hyperdrive/config.yaml``.
5. Raise :class:`ClusterResolutionError` listing the available cluster
   configs and instructing the user to pass ``-c``. No silent fallback.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

import yaml

from hyperdrive.config import config_search_dirs
from hyperdrive.state import JobStateManager

logger = logging.getLogger(__name__)


_ENV_VAR = "HYPERDRIVE_DEFAULT_CLUSTER"
_USER_CONFIG_PATH = Path.home() / ".hyperdrive" / "config.yaml"


class ClusterResolutionError(RuntimeError):
    """Raised when no cluster config can be resolved for a command."""


def _default_config_dir() -> Path:
    """Directory that ships with the package, e.g. ``hyperdrive/configs``."""
    return Path(__file__).parent.parent / "configs"


def list_available_clusters(config_dir: Optional[Path] = None) -> List[str]:
    """Return sorted, de-duplicated cluster-config names (``*.yaml`` basenames).

    With no explicit ``config_dir`` this aggregates across every directory in
    :func:`~hyperdrive.config.config_search_dirs` (``$HYPERDRIVE_CONFIG_DIR``,
    repo-local ``./config`` and ``./configs``, and the shipped package dir), so
    the "available clusters" hint reflects repo-local configs too.
    """
    directories = [config_dir] if config_dir is not None else config_search_dirs()
    names: set = set()
    for directory in directories:
        if directory and Path(directory).is_dir():
            names.update(p.stem for p in Path(directory).glob("*.yaml"))
    return sorted(names)


def _read_user_default(path: Path = _USER_CONFIG_PATH) -> Optional[str]:
    """Read ``default_cluster`` from the user's hyperdrive config, if any."""
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        logger.warning("Could not read %s: %s", path, e)
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("default_cluster")
    if value is None:
        return None
    if not isinstance(value, str):
        logger.warning(
            "Ignoring non-string default_cluster in %s (got %r)", path, type(value).__name__
        )
        return None
    return value.strip() or None


def resolve_cluster_for_job(
    job_id: Optional[str],
    explicit: Optional[str],
    state_manager: Optional[JobStateManager] = None,
    config_dir: Optional[Path] = None,
    user_config_path: Optional[Path] = None,
    env: Optional[dict] = None,
) -> str:
    """Resolve the cluster config name for a CLI command.

    Args:
        job_id: Optional job ID; when provided, the DB binding for this
            job is consulted after ``explicit``.
        explicit: Value of the CLI ``--cluster/-c`` flag (``None`` when not set).
        state_manager: Optional :class:`JobStateManager`. If ``None`` and
            ``job_id`` is given, a default manager is constructed (uses
            ``~/.hyperdrive/jobs.db``).
        config_dir: Directory of shipped cluster configs (used only when
            building the helpful error message).
        user_config_path: Override for the user config YAML (mainly for tests).
        env: Override for the environment mapping (mainly for tests).

    Returns:
        The resolved cluster config name, e.g. ``"local_mycluster"``.

    Raises:
        ClusterResolutionError: If no source could resolve a name.
    """
    # 1. Explicit flag wins.
    if explicit:
        return explicit

    # 2. Per-job DB binding.
    if job_id:
        mgr = state_manager if state_manager is not None else JobStateManager()
        job = mgr.get_job(job_id)
        if job is not None:
            bound = job.get("cluster_config")
            if bound:
                logger.debug("Resolved cluster %s for job %s from DB binding", bound, job_id)
                return bound

    # 3. Environment variable.
    environ = env if env is not None else os.environ
    env_value = environ.get(_ENV_VAR)
    if env_value and env_value.strip():
        return env_value.strip()

    # 4. User default.
    user_default = _read_user_default(user_config_path or _USER_CONFIG_PATH)
    if user_default:
        return user_default

    # 5. Give up with a helpful message.
    known = list_available_clusters(config_dir)
    hint_lines = [
        "Could not determine which cluster to use.",
    ]
    if job_id:
        hint_lines.append(
            f"Job '{job_id}' has no cluster binding in the DB "
            "(job predates multi-cluster support, or was not saved via hyperdrive run)."
        )
    hint_lines.extend(
        [
            "Resolve one of the following:",
            "  - pass --cluster/-c <name>",
            f"  - set {_ENV_VAR}=<name>",
            f"  - write `default_cluster: <name>` to {_USER_CONFIG_PATH}",
        ]
    )
    if known:
        hint_lines.append("Available clusters: " + ", ".join(known))
    raise ClusterResolutionError("\n".join(hint_lines))
