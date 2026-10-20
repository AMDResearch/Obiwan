"""High-level cluster management orchestrator."""

import logging
import os
import re
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from jinja2 import Environment, FileSystemLoader, select_autoescape

from hyperdrive.config import ClusterConfig
from hyperdrive.connection import (
    ClusterConnection,
    ClusterConnectionProtocol,
    LocalConnection,
    expand_remote_home,
    is_home_relative,
    quote_remote_path,
)
from hyperdrive.experiment import ExperimentConfig, ResourceOverrides
from hyperdrive.job import ClusterJob
from hyperdrive.sync import GitSync
from hyperdrive.monitor import JobMonitor
from hyperdrive.state import JobStateManager, JobType, JobStatus

logger = logging.getLogger(__name__)


class ClusterManager:
    """High-level orchestrator for cluster operations.

    Provides methods for submitting experiments, monitoring progress,
    and fetching results.
    """

    def __init__(
        self,
        config: ClusterConfig,
        repo_path: Optional[Path] = None,
        state_manager: Optional[JobStateManager] = None,
        config_name: Optional[str] = None,
    ):
        self.config = config
        self.repo_path = repo_path or Path.cwd()
        self.state_manager = state_manager or JobStateManager()
        # Name of the cluster config YAML this manager was built from
        # (e.g. "local_mycluster"). Persisted per-job so monitor/status/logs/fetch/
        # cancel can resolve the correct cluster without an explicit -c flag.
        self.config_name = config_name

        self.git_sync = GitSync(self.repo_path, self.config.sync)
        self.monitor = JobMonitor(self.config.monitor)
        self._remote_home: Optional[str] = None

        template_dir = Path(__file__).parent.parent / "templates"
        # HTML escaping would corrupt the shell scripts these templates render,
        # so only HTML/XML templates get it.
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=select_autoescape(("html", "xml"), default_for_string=False),
        )
        self.jinja_env.filters["shquote"] = shlex.quote

    # ------------------------------------------------------------------ #
    # Connection helpers
    # ------------------------------------------------------------------ #

    def _get_base_dir(self, resolve_remote: bool = True) -> str:
        """Repo root on the target.

        In ssh mode a leading ``~`` is resolved against the remote home
        directory (one round trip, cached), because SLURM's ``--output`` and
        any quoted path would otherwise take it literally. ``resolve_remote=False``
        returns the configured value without connecting.
        """
        if self.config.cluster.mode in ("local", "subprocess"):
            b = self.config.cluster.base_dir or "."
            return str(Path(b).expanduser().resolve())
        base_dir = self.config.cluster.base_dir
        if resolve_remote and is_home_relative(base_dir):
            if self._remote_home is None:
                with self._get_connection() as connection:
                    self._remote_home = connection.home_directory()
            base_dir = expand_remote_home(base_dir, self._remote_home)
        return base_dir

    def _get_connection(self) -> ClusterConnectionProtocol:
        if self.config.cluster.mode in ("local", "subprocess"):
            return LocalConnection(self._get_base_dir())
        return ClusterConnection(self.config.cluster)

    def _rsync_to_cluster(
        self, connection: ClusterConnectionProtocol, base_dir: str
    ) -> None:
        """Push the local working tree to ``base_dir`` via ``rsync`` over ssh.

        Used by ``sync.strategy: rsync`` — no git remote is required on the
        cluster and uncommitted code can be launched. Honors
        ``sync.exclude_patterns`` and always skips ``.git/`` and ``runs/`` (so a
        laptop-side runs/ never clobbers cluster run outputs). Relies on the
        ``rsync``/``ssh`` binaries; ssh alias/ProxyJump resolution is handled by
        the OpenSSH client (``~/.ssh/config``), matching paramiko's behavior.
        """
        cl = self.config.cluster
        if not cl.hostname:
            raise RuntimeError("rsync sync requires cluster.hostname")

        # Ensure the remote repo root exists before pushing into it.
        connection.create_directory(base_dir)

        ssh_parts: List[str] = ["ssh", "-o", "BatchMode=yes"]
        if cl.port and cl.port != 22:
            ssh_parts += ["-p", str(cl.port)]
        if cl.key_file:
            ssh_parts += ["-i", str(Path(cl.key_file).expanduser())]
        if cl.proxy_jump:
            ssh_parts += ["-J", cl.proxy_jump]
        ssh_cmd = " ".join(shlex.quote(p) for p in ssh_parts)

        excludes = list(self.config.sync.exclude_patterns) + [".git/", "runs/"]
        rsync_cmd: List[str] = ["rsync", "-az", "-e", ssh_cmd]
        for pat in excludes:
            rsync_cmd += ["--exclude", pat]
        src = str(Path(self.repo_path).resolve()).rstrip("/") + "/"
        dest = f"{cl.hostname}:{base_dir.rstrip('/')}/"
        rsync_cmd += [src, dest]

        logger.info("rsync %s -> %s", src, dest)
        result = subprocess.run(rsync_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"rsync to cluster failed (exit {result.returncode}): "
                f"{(result.stderr or '').strip()[:800]}"
            )

    # ------------------------------------------------------------------ #
    # Factory
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(
        cls,
        config_name: str = "default",
        config_dir: Optional[Path] = None,
        repo_path: Optional[Path] = None,
    ) -> "ClusterManager":
        config = ClusterConfig.from_name(config_name, config_dir)
        return cls(config, repo_path, config_name=config_name)

    # ------------------------------------------------------------------ #
    # Experiment submission (replaces submit_training / submit_inference)
    # ------------------------------------------------------------------ #

    def submit_experiment(
        self,
        experiment: ExperimentConfig,
        extra_overrides: Optional[List[str]] = None,
        resource_overrides: Optional[ResourceOverrides] = None,
        job_name: Optional[str] = None,
        dry_run: bool = False,
    ) -> ClusterJob:
        """Submit an experiment to the cluster.

        Args:
            experiment: Loaded experiment configuration.
            extra_overrides: Additional Hydra overrides from CLI ``-o`` flags.
            resource_overrides: CLI-level resource overrides (--gpus, --time, etc.)
                that take priority over the experiment YAML values.
            job_name: Custom SLURM job name (defaults to experiment name).
            dry_run: If *True*, render and print the SLURM script but do
                not actually submit.

        Returns:
            The submitted :class:`ClusterJob`.
        """
        exp_name = experiment.experiment.name
        logger.info("Submitting experiment: %s", exp_name)

        job = ClusterJob.create(
            job_type=JobType.EXPERIMENT,
            config=self.config,
            state_manager=self.state_manager,
            config_path=str(experiment.source_path) if experiment.source_path else None,
            experiment_name=exp_name,
            experiment_config_yaml=experiment.to_yaml(),
            cluster_config=self.config_name,
            metadata={
                "tags": experiment.experiment.tags,
                "description": experiment.experiment.description,
                "script": experiment.task.script,
            },
        )

        merged_res = _merge_resources(experiment.resources, resource_overrides)

        base_dir = self._get_base_dir(resolve_remote=not dry_run)
        remote_workdir = f"{base_dir}/runs/{job.job_id}"
        remote_output_dir = f"{remote_workdir}/output"

        script_command = experiment.build_command(
            output_dir=remote_output_dir,
            extra_overrides=extra_overrides,
        )

        if self.config.cluster.mode == "subprocess":
            self._preflight_subprocess(Path(base_dir), experiment, merged_res)
            if dry_run:
                return self._dry_run_subprocess(
                    job, base_dir, remote_workdir, script_command, experiment, merged_res
                )
            return self._submit_subprocess(
                job, experiment, base_dir, remote_workdir, script_command, merged_res
            )

        slurm_params = self._prepare_slurm_params(
            job=job,
            job_name=job_name or exp_name,
            resources=merged_res,
        )

        slurm_params["experiment_name"] = exp_name

        template = self.jinja_env.get_template("experiment.slurm.j2")
        slurm_script = template.render(
            **slurm_params,
            base_dir=base_dir,
            log_dir=remote_workdir,
            script_command=script_command,
        )

        if dry_run:
            return self._dry_run(job, slurm_script)

        return self._submit(job, slurm_script, remote_workdir, base_dir, experiment)

    # ------------------------------------------------------------------ #
    # Internal submission helpers
    # ------------------------------------------------------------------ #

    def _write_local_run_dir(
        self,
        job: ClusterJob,
        experiment: ExperimentConfig,
        submission_log: str,
        extra_files: Dict[str, str],
    ) -> Path:
        """Write the laptop-side ``runs/<job_id>/`` snapshot shared by all modes.

        ``extra_files`` maps a filename (e.g. ``job.slurm`` or
        ``run_launcher.sh``) to its content; ``experiment.yaml`` and
        ``submission.log`` are always written.
        """
        local_run_dir = Path("runs") / job.job_id
        local_run_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in extra_files.items():
            (local_run_dir / fname).write_text(content)
        (local_run_dir / "experiment.yaml").write_text(experiment.to_yaml())
        (local_run_dir / "submission.log").write_text(submission_log)
        return local_run_dir

    def _dry_run(self, job: ClusterJob, slurm_script: str) -> ClusterJob:
        from rich.console import Console
        from rich.syntax import Syntax
        from rich.panel import Panel

        console = Console()
        syntax = Syntax(slurm_script, "bash", theme="monokai", line_numbers=True)
        console.print()
        console.print(Panel(syntax, title="[bold cyan]Generated SLURM Script (dry run)[/bold cyan]", border_style="cyan"))
        if self.config.cluster.mode == "ssh" and is_home_relative(self.config.cluster.base_dir):
            console.print(
                "[dim]base_dir is shown as configured; a real submission resolves ~ "
                "to the remote home directory.[/dim]"
            )
        console.print()
        return job

    def _preflight_subprocess(
        self,
        base_path: Path,
        experiment: ExperimentConfig,
        merged_res: ResourceOverrides,
    ) -> None:
        """Validate repo layout before spawning a local subprocess."""
        if not base_path.exists():
            raise RuntimeError(
                f"cluster.base_dir does not exist: {base_path}\n"
                f"Fix: set cluster.base_dir in your Hyperdrive config to your project repo root."
            )
        if not base_path.is_dir():
            raise RuntimeError(f"cluster.base_dir is not a directory: {base_path}")

        venv_activate = (
            base_path / self.config.subprocess.venv_relative_path / "bin" / "activate"
        )
        if not venv_activate.is_file():
            raise RuntimeError(
                f"Virtual environment not found at {venv_activate}\n"
                f"Fix: run '{self.config.sync.venv_setup_command}' from the repo root "
                f"({base_path}), or set subprocess.venv_relative_path in the cluster config."
            )

        script_fp = base_path / experiment.task.script
        if not script_fp.is_file():
            raise RuntimeError(
                f"Task script not found: {script_fp}\n"
                f"Fix: check task.script in your experiment YAML (relative to repo root)."
            )

        # Optional: partition/time are ignored for subprocess (no warning spam in v1)

    def _build_launcher_script(
        self,
        base_dir: str,
        run_dir: str,
        script_command: str,
        merged_res: ResourceOverrides,
    ) -> str:
        """Shell script: venv, optional CUDA_VISIBLE_DEVICES, eval task, write exit_code.txt."""
        venv_rel = self.config.subprocess.venv_relative_path.strip("/")
        venv_activate = f"{base_dir.rstrip('/')}/{venv_rel}/bin/activate"
        eval_line = f"eval {_bash_single_quote(script_command)}"

        gpu = merged_res.gpus_per_node or self.config.slurm.default_gpus_per_node
        cuda_block = ""
        if gpu is not None and gpu > 0:
            n = int(gpu)
            devs = ",".join(str(i) for i in range(n))
            cuda_block = f'export CUDA_VISIBLE_DEVICES="{devs}"\n'

        extra_exports = ""
        for key, val in self.config.subprocess.env.items():
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
                logger.warning("Skipping invalid subprocess.env key: %s", key)
                continue
            extra_exports += f"export {key}={shlex.quote(val)}\n"

        return f"""#!/usr/bin/env bash
set -u
RUN_DIR={shlex.quote(run_dir)}
BASE_DIR={shlex.quote(base_dir)}
VENV_ACTIVATE={shlex.quote(venv_activate)}
cd "$BASE_DIR"
exec >"$RUN_DIR/run.stdout.log" 2>"$RUN_DIR/run.stderr.log"
echo "================================================================"
echo "Hyperdrive subprocess runner"
echo "Run directory: $RUN_DIR"
echo "Start: $(date -Iseconds)"
echo "================================================================"
if [ ! -f "$VENV_ACTIVATE" ]; then
  echo "ERROR: Virtual environment not found at $VENV_ACTIVATE" >&2
  exit 1
fi
echo "Activating: $VENV_ACTIVATE"
source "$VENV_ACTIVATE"
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
{cuda_block}{extra_exports}set +e
{eval_line}
exit_code=$?
set -e
printf '%s\\n' "$exit_code" > "$RUN_DIR/exit_code.txt"
echo "Exit code: $exit_code"
echo "End: $(date -Iseconds)"
exit "$exit_code"
"""

    def _dry_run_subprocess(
        self,
        job: ClusterJob,
        base_dir: str,
        remote_workdir: str,
        script_command: str,
        experiment: ExperimentConfig,
        merged_res: ResourceOverrides,
    ) -> ClusterJob:
        from rich.console import Console
        from rich.panel import Panel

        launcher = self._build_launcher_script(
            base_dir, remote_workdir, script_command, merged_res
        )
        gpu = merged_res.gpus_per_node or self.config.slurm.default_gpus_per_node
        cuda_note = ""
        if gpu is not None and gpu > 0:
            cuda_note = f"CUDA_VISIBLE_DEVICES would be set to: {','.join(str(i) for i in range(int(gpu)))}\n"

        console = Console()
        console.print()
        console.print(
            Panel(
                f"[bold]Would run locally[/bold] (no SLURM, no job submitted)\n\n"
                f"[dim]base_dir[/dim]: {base_dir}\n"
                f"[dim]run_dir[/dim]: {remote_workdir}\n"
                f"{cuda_note}"
                f"[dim]script_command[/dim]:\n  {script_command}\n",
                title="[bold cyan]Subprocess dry run[/bold cyan]",
                border_style="cyan",
            )
        )
        console.print(Panel(launcher, title="[bold]run_launcher.sh[/bold]", border_style="dim"))
        console.print()
        return job

    def _submit_subprocess(
        self,
        job: ClusterJob,
        experiment: ExperimentConfig,
        base_dir: str,
        remote_workdir: str,
        script_command: str,
        merged_res: ResourceOverrides,
    ) -> ClusterJob:
        """Spawn detached bash launcher; same run directory layout as SLURM runs."""
        launcher_body = self._build_launcher_script(
            base_dir, remote_workdir, script_command, merged_res
        )
        launcher_path = f"{remote_workdir}/run_launcher.sh"

        with self._get_connection() as connection:
            job.commit_hash = self.git_sync.get_commit_hash()
            job.branch = self.git_sync.get_current_branch()

            job.remote_workdir = remote_workdir
            connection.create_directory(remote_workdir)

            connection.write_file(launcher_path, launcher_body)
            chmod_ec, _, chmod_err = connection.execute_command(
                f"chmod +x {quote_remote_path(launcher_path)}", workdir=base_dir
            )
            if chmod_ec != 0:
                raise RuntimeError(
                    f"Could not chmod +x launcher script: {launcher_path}\n{chmod_err}"
                )

            snapshot_path = f"{remote_workdir}/experiment.yaml"
            connection.write_file(snapshot_path, experiment.to_yaml())

            cluster_label = "(subprocess local)"
            submission_log = (
                f"Job ID: {job.job_id}\n"
                f"Experiment: {experiment.experiment.name}\n"
                f"Timestamp: {datetime.now().isoformat()}\n"
                f"Cluster: {cluster_label}\n"
                f"Mode: subprocess (no SLURM)\n"
                f"Script: {experiment.task.script}\n"
                f"Launcher: {launcher_path}\n"
                f"Working Directory: {base_dir}\n"
                f"Commit Hash: {job.commit_hash[:8] if job.commit_hash else 'N/A'}\n"
                f"Branch: {job.branch}\n"
            )
            self._write_local_run_dir(
                job, experiment, submission_log, {"run_launcher.sh": launcher_body}
            )

        if self.config.subprocess.inherit_env:
            env = os.environ.copy()
        else:
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": os.environ.get("HOME", ""),
                "USER": os.environ.get("USER", ""),
            }
        env.update(self.config.subprocess.env)

        run_launcher_fp = Path(remote_workdir) / "run_launcher.sh"
        try:
            proc = subprocess.Popen(
                ["/bin/bash", str(run_launcher_fp)],
                cwd=base_dir,
                env=env,
                start_new_session=True,
            )
        except OSError as e:
            raise RuntimeError(
                f"Failed to start subprocess (Popen): {e}\n"
                f"Launcher: {run_launcher_fp}\n"
                f"cwd: {base_dir}"
            ) from e

        job.metadata["execution"] = "subprocess"
        job.metadata["launcher_pid"] = proc.pid
        now = datetime.now()
        job.status = JobStatus.RUNNING
        job.submit_time = now
        job.start_time = now
        job.save_to_db()
        logger.info(
            "Subprocess experiment started job_id=%s pid=%s", job.job_id, proc.pid
        )
        return job

    def _submit(
        self,
        job: ClusterJob,
        slurm_script: str,
        remote_workdir: str,
        base_dir: str,
        experiment: ExperimentConfig,
    ) -> ClusterJob:
        with self._get_connection() as connection:
            if self.config.cluster.mode == "ssh":
                if self.config.sync.strategy == "rsync":
                    logger.info("Syncing code to cluster via rsync (working tree)")
                    self._rsync_to_cluster(connection, base_dir)
                    job.commit_hash = self.git_sync.get_commit_hash()
                else:
                    logger.info("Syncing code to cluster via git")
                    job.commit_hash = self.git_sync.sync_to_cluster(
                        connection=connection,
                        remote_repo_path=base_dir,
                        branch=self.config.cluster.remote_branch,
                    )
            else:
                job.commit_hash = self.git_sync.get_commit_hash()
            job.branch = self.git_sync.get_current_branch()

            job.remote_workdir = remote_workdir
            connection.create_directory(remote_workdir)

            script_path = f"{remote_workdir}/job.slurm"
            connection.write_file(script_path, slurm_script)

            snapshot_path = f"{remote_workdir}/experiment.yaml"
            connection.write_file(snapshot_path, experiment.to_yaml())

            cluster_label = self.config.cluster.hostname or "(local)"
            sync_line = (
                f"Sync: {self.config.sync.strategy}\n"
                if self.config.cluster.mode == "ssh"
                else ""
            )
            submission_log = (
                f"Job ID: {job.job_id}\n"
                f"Experiment: {experiment.experiment.name}\n"
                f"Timestamp: {datetime.now().isoformat()}\n"
                f"Cluster: {cluster_label}\n"
                f"Script: {experiment.task.script}\n"
                f"Remote Script: {script_path}\n"
                f"Working Directory: {base_dir}\n"
                f"{sync_line}"
                f"Commit Hash: {job.commit_hash[:8]}\n"
                f"Branch: {job.branch}\n"
            )
            self._write_local_run_dir(
                job, experiment, submission_log, {"job.slurm": slurm_script}
            )

            logger.info("Submitting job to SLURM")
            exit_code, stdout, stderr = connection.execute_command(
                f"sbatch {quote_remote_path(script_path)}",
                workdir=base_dir,
            )

            if exit_code != 0:
                raise RuntimeError(f"Failed to submit job: {stderr}")

            match = re.search(r"Submitted batch job (\d+)", stdout)
            if match:
                job.slurm_job_id = match.group(1)
                logger.info("Job submitted with SLURM ID: %s", job.slurm_job_id)
            else:
                raise RuntimeError(f"Failed to parse SLURM job ID from output: {stdout}")

            job.save_to_db()
            logger.info("Successfully submitted job %s", job.job_id)

        return job

    # ------------------------------------------------------------------ #
    # Job management (unchanged from original)
    # ------------------------------------------------------------------ #

    def monitor_job(
        self,
        job_id: str,
        poll_interval: Optional[int] = None,
    ) -> JobStatus:
        job = ClusterJob.from_db(job_id, self.config, self.state_manager)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        with self._get_connection() as connection:
            return self.monitor.poll_status(job, connection, interval=poll_interval)

    def get_job_status(self, job_id: str) -> JobStatus:
        job = ClusterJob.from_db(job_id, self.config, self.state_manager)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        with self._get_connection() as connection:
            return job.update_slurm_status(connection)

    def cancel_job(self, job_id: str) -> bool:
        job = ClusterJob.from_db(job_id, self.config, self.state_manager)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        with self._get_connection() as connection:
            return job.cancel(connection)

    def fetch_results(
        self,
        job_id: str,
        output_dir: Optional[Path] = None,
    ) -> Path:
        job = ClusterJob.from_db(job_id, self.config, self.state_manager)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        with self._get_connection() as connection:
            return job.fetch_results(connection, local_dir=output_dir)

    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        job_type: Optional[JobType] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        return self.state_manager.list_jobs(status, job_type, limit)

    def get_job_logs(
        self,
        job_id: str,
        tail_lines: Optional[int] = None,
    ) -> Dict[str, str]:
        job = ClusterJob.from_db(job_id, self.config, self.state_manager)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        with self._get_connection() as connection:
            return job.get_logs(connection, tail_lines=tail_lines)

    # ------------------------------------------------------------------ #
    # SLURM parameter preparation
    # ------------------------------------------------------------------ #

    def _prepare_slurm_params(
        self,
        job: ClusterJob,
        job_name: str,
        resources: ResourceOverrides,
    ) -> Dict[str, Any]:
        """Merge experiment resources with cluster defaults."""
        params: Dict[str, Any] = {
            "job_name": job_name,
            "partition": resources.partition or self.config.slurm.partition,
            "nodes": resources.nodes or self.config.slurm.default_nodes,
            "ntasks": resources.ntasks or self.config.slurm.default_ntasks,
            "ntasks_per_node": self.config.slurm.default_ntasks_per_node,
            "cpus_per_task": resources.cpus_per_task or self.config.slurm.default_cpus_per_task,
            "time_limit": resources.time_limit or self.config.slurm.default_time_limit,
        }

        gpu_count = resources.gpus_per_node or self.config.slurm.default_gpus_per_node
        if gpu_count is not None:
            params["gpus_per_node"] = gpu_count

        mem = resources.mem_per_node or self.config.slurm.default_mem_per_node
        if mem:
            params["mem_per_node"] = mem

        if self.config.slurm.account:
            params["account"] = self.config.slurm.account
        if self.config.slurm.qos:
            params["qos"] = self.config.slurm.qos
        if self.config.slurm.constraint:
            params["constraint"] = self.config.slurm.constraint

        # Pass through optional per-cluster model staging config so the SLURM
        # template can render the stage-to-scratch block when enabled.
        # Default-constructed ModelStageConfig(enabled=False) is inert.
        params["model_stage"] = self.config.model_stage

        # Pass through optional per-cluster Python startup config; the template
        # renders a PYTHONPATH-prepend block when ``pythonpath_prepend`` is
        # non-empty. Independent of model_stage so any cluster can opt in.
        params["python_init"] = self.config.python_init

        return params


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


def _bash_single_quote(s: str) -> str:
    """Wrap *s* in bash single quotes (safe for eval)."""
    return "'" + s.replace("'", "'\\''") + "'"


def _merge_resources(
    from_yaml: ResourceOverrides,
    from_cli: Optional[ResourceOverrides],
) -> ResourceOverrides:
    """CLI resource overrides win over experiment YAML values."""
    if from_cli is None:
        return from_yaml
    return ResourceOverrides(
        nodes=from_cli.nodes or from_yaml.nodes,
        gpus_per_node=from_cli.gpus_per_node or from_yaml.gpus_per_node,
        time_limit=from_cli.time_limit or from_yaml.time_limit,
        cpus_per_task=from_cli.cpus_per_task or from_yaml.cpus_per_task,
        ntasks=from_cli.ntasks or from_yaml.ntasks,
        partition=from_cli.partition or from_yaml.partition,
        mem_per_node=from_cli.mem_per_node or from_yaml.mem_per_node,
    )
