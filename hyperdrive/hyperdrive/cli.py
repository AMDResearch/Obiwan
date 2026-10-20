"""Hyperdrive CLI - Experiment-centric cluster management."""

import logging
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from hyperdrive import ClusterManager, ClusterConfig
from hyperdrive.cluster_resolver import (
    ClusterResolutionError,
    resolve_cluster_for_job,
)
from hyperdrive.connection import expand_remote_home, is_home_relative
from hyperdrive.experiment import ExperimentConfig, ResourceOverrides
from hyperdrive.state import JobStateManager, JobStatus, JobType

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
)

logger = logging.getLogger("hyperdrive")
console = Console()


def _resolve_cluster_or_exit(job_id: Optional[str], cluster_name: Optional[str]) -> str:
    """Resolve the cluster name for a lookup-style subcommand.

    Centralizes resolver invocation + error rendering so every CLI command
    gives a consistent message (and exit code 2 for a missing binding, so
    it is distinguishable from runtime errors).
    """
    try:
        return resolve_cluster_for_job(
            job_id=job_id,
            explicit=cluster_name,
            state_manager=JobStateManager(),
        )
    except ClusterResolutionError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(2)


# ====================================================================== #
# Root group
# ====================================================================== #

@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.pass_context
def cli(ctx, verbose: bool):
    """Hyperdrive - Experiment-centric cluster management.

    Submit, monitor, and manage experiments on SLURM clusters.
    """
    if verbose:
        logger.setLevel(logging.DEBUG)
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


# ====================================================================== #
# run  --  primary command
# ====================================================================== #

@cli.command()
@click.argument("experiment_path", type=click.Path(exists=True))
@click.option(
    "--override", "-o", multiple=True,
    help="Hydra override appended to the task (repeatable).",
)
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config name.")
@click.option("--gpus", "-g", type=int, default=None, help="Override GPUs per node.")
@click.option("--time", "-t", "time_limit", default=None, help="Override time limit (e.g. '8:00:00').")
@click.option("--partition", "-p", default=None, help="Override SLURM partition.")
@click.option("--nodes", "-n", type=int, default=None, help="Override number of nodes.")
@click.option("--cpus", type=int, default=None, help="Override CPUs per task.")
@click.option("--job-name", default=None, help="Custom SLURM job name.")
@click.option("--monitor", "-m", is_flag=True, help="Monitor job after submission.")
@click.option("--dry-run", is_flag=True, help="Show generated SLURM script without submitting.")
@click.pass_context
def run(
    ctx,
    experiment_path: str,
    override: tuple,
    cluster_name: Optional[str],
    gpus: Optional[int],
    time_limit: Optional[str],
    partition: Optional[str],
    nodes: Optional[int],
    cpus: Optional[int],
    job_name: Optional[str],
    monitor: bool,
    dry_run: bool,
):
    """Submit an experiment to the cluster.

    EXPERIMENT_PATH is a YAML file describing what to run, which Hydra
    config to use, and what resources to request.

    \b
    Examples:
        hyperdrive run experiments/train.yaml
        hyperdrive run experiments/train.yaml -m
        hyperdrive run experiments/train.yaml -o 'lr=0.001' -o seed=123
        hyperdrive run experiments/infer.yaml --cluster remote_cluster
        hyperdrive run experiments/train.yaml --gpus 2 --time 8:00:00
        hyperdrive run experiments/train.yaml --dry-run
    """
    try:
        experiment = ExperimentConfig.from_yaml(Path(experiment_path))

        # Cluster precedence: --cluster/-c > experiment.cluster > resolver
        # (HYPERDRIVE_DEFAULT_CLUSTER / ~/.hyperdrive/config.yaml). The resolver
        # only runs when the experiment omits `cluster` and no -c was passed.
        used_cluster = cluster_name or experiment.cluster
        if not used_cluster:
            used_cluster = _resolve_cluster_or_exit(job_id=None, cluster_name=None)
        manager = ClusterManager.from_config(config_name=used_cluster)

        cli_resources = ResourceOverrides(
            nodes=nodes,
            gpus_per_node=gpus,
            time_limit=time_limit,
            partition=partition,
            cpus_per_task=cpus,
        )
        has_cli_resources = any(
            getattr(cli_resources, f) is not None
            for f in ("nodes", "gpus_per_node", "time_limit", "partition", "cpus_per_task")
        )

        extra_overrides = list(override) if override else None

        if not dry_run:
            console.print(f"\n[bold cyan]Submitting experiment:[/bold cyan] {experiment.experiment.name}")
            console.print(f"  Script:  {experiment.task.script}")
            if experiment.task.config_name:
                console.print(f"  Config:  {experiment.task.config_name}")
            console.print(f"  Cluster: {used_cluster}")
            if experiment.experiment.tags:
                console.print(f"  Tags:    {', '.join(experiment.experiment.tags)}")
            if extra_overrides:
                console.print(f"  Extra overrides: {extra_overrides}")
            console.print()

        job = manager.submit_experiment(
            experiment=experiment,
            extra_overrides=extra_overrides,
            resource_overrides=cli_resources if has_cli_resources else None,
            job_name=job_name,
            dry_run=dry_run,
        )

        if dry_run:
            return

        console.print(f"[bold green]Job submitted successfully![/bold green]")
        console.print(f"  Run ID:      [cyan]{job.job_id}[/cyan]")
        console.print(f"  SLURM ID:    [cyan]{job.slurm_job_id}[/cyan]")
        console.print(f"  Local logs:  runs/{job.job_id}/")
        console.print()

        if monitor:
            console.print("[bold]Monitoring job progress...[/bold]\n")
            status = manager.monitor_job(job.job_id)
            if status == JobStatus.COMPLETED:
                if click.confirm("\nJob completed. Fetch results now?", default=True):
                    results_dir = manager.fetch_results(job.job_id)
                    console.print(f"\n[green]Results saved to:[/green] {results_dir}")
        else:
            console.print(f"Monitor with: [cyan]hyperdrive monitor {job.job_id}[/cyan]")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if ctx.obj.get("verbose"):
            console.print_exception()
        sys.exit(1)


# ====================================================================== #
# experiments  --  list available experiment configs
# ====================================================================== #

@cli.command()
@click.option(
    "--dir", "-d", "experiments_dir", default="experiments",
    help="Directory containing experiment YAML files.",
)
def experiments(experiments_dir: str):
    """List available experiment configs.

    Scans the experiments/ directory tree (or --dir) for YAML files and
    displays their name, description, script, and tags.
    """
    exp_dir = Path(experiments_dir)
    if not exp_dir.is_dir():
        console.print(f"[yellow]Experiments directory not found:[/yellow] {exp_dir}")
        return

    yamls = sorted(exp_dir.rglob("*.yaml")) + sorted(exp_dir.rglob("*.yml"))
    if not yamls:
        console.print(f"[yellow]No experiment configs found in {exp_dir}[/yellow]")
        return

    table = Table(title="Available Experiments", show_header=True, header_style="bold cyan")
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Name", style="bold")
    table.add_column("Description")
    table.add_column("Script", style="dim")
    table.add_column("Tags", style="magenta")

    for yaml_path in yamls:
        try:
            exp = ExperimentConfig.from_yaml(yaml_path)
            table.add_row(
                str(yaml_path.relative_to(exp_dir)),
                exp.experiment.name,
                exp.experiment.description[:60] if exp.experiment.description else "",
                exp.task.script,
                ", ".join(exp.experiment.tags) if exp.experiment.tags else "",
            )
        except Exception as e:
            table.add_row(yaml_path.name, "[red]ERROR[/red]", str(e)[:60], "", "")

    console.print()
    console.print(table)
    console.print()


# ====================================================================== #
# Job management commands (retained from original)
# ====================================================================== #

@cli.command("list")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Cluster config name (resolved from default if omitted).")
@click.option("--all-clusters", "-A", "all_clusters", is_flag=True, help="Show jobs from every cluster in the state DB, grouped by cluster.")
@click.option("--status", type=click.Choice(["pending", "running", "completed", "failed", "cancelled"]))
@click.option("--type", "job_type", type=click.Choice(["training", "inference", "experiment"]))
@click.option("--limit", "-l", type=int, default=50, help="Maximum number of jobs to show.")
def list_cmd(
    cluster_name: Optional[str],
    all_clusters: bool,
    status: Optional[str],
    job_type: Optional[str],
    limit: int,
):
    """List cluster jobs.

    By default shows jobs for a single cluster (resolved via flag / env /
    user config). Pass --all-clusters / -A to get a unified view across
    every cluster present in the state DB.
    """
    try:
        if cluster_name and all_clusters:
            console.print("[red]--cluster and --all-clusters are mutually exclusive[/red]")
            sys.exit(2)

        status_enum = JobStatus(status.upper()) if status else None
        type_enum = JobType(job_type) if job_type else None

        if all_clusters:
            state_manager = JobStateManager()
            jobs = state_manager.list_jobs(status=status_enum, job_type=type_enum, limit=limit)
            if not jobs:
                console.print("[yellow]No jobs found[/yellow]")
                return
            _display_jobs_grouped_by_cluster(jobs)
            return

        resolved = _resolve_cluster_or_exit(job_id=None, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        jobs = manager.list_jobs(status=status_enum, job_type=type_enum, limit=limit)
        if not jobs:
            console.print("[yellow]No jobs found[/yellow]")
            return
        manager.monitor.display_job_list(jobs, title=f"Cluster Jobs ({resolved})")
    except Exception as e:
        console.print(f"[red]Error listing jobs:[/red] {e}")
        sys.exit(1)


def _display_jobs_grouped_by_cluster(jobs: list) -> None:
    """Render a multi-cluster job list grouped by ``cluster_config``.

    Jobs with a NULL ``cluster_config`` (legacy rows that predate the
    per-job binding) go into a trailing "unbound" bucket with a hint to
    re-bind them manually or pass ``-c`` when running follow-up commands.
    """
    from hyperdrive.monitor import JobMonitor
    from hyperdrive.config import MonitorConfig

    # A monitor instance with stock defaults is enough for rendering; we
    # don't need a full ClusterManager just to print a table.
    renderer = JobMonitor(MonitorConfig())

    buckets: dict = {}
    unbound: list = []
    for job in jobs:
        cluster = job.get("cluster_config")
        if cluster:
            buckets.setdefault(cluster, []).append(job)
        else:
            unbound.append(job)

    for cluster, group in sorted(buckets.items()):
        renderer.display_job_list(
            group,
            show_cluster=True,
            title=f"Cluster Jobs  —  {cluster}  ({len(group)})",
        )

    if unbound:
        console.print(
            "[yellow]Note:[/yellow] the rows below predate per-job cluster "
            "binding. Pass [bold]-c <cluster>[/bold] when running "
            "monitor/status/logs/fetch/cancel on them, or resubmit."
        )
        renderer.display_job_list(
            unbound,
            show_cluster=True,
            title=f"Cluster Jobs  —  <unbound>  ({len(unbound)})",
        )


@cli.command()
@click.argument("job_id")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config (resolved from job binding if omitted).")
def status(job_id: str, cluster_name: Optional[str]):
    """Check status of a specific job."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=job_id, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        job_status = manager.get_job_status(job_id)
        job_data = manager.state_manager.get_job(job_id)
        if not job_data:
            console.print(f"[red]Job {job_id} not found[/red]")
            sys.exit(1)
        # Re-read the row after `get_job_status` so any metadata the
        # poller persisted (e.g. sacct_unavailable) is reflected here.
        job_data = manager.state_manager.get_job(job_id) or job_data

        console.print(f"\n[bold]Job Status:[/bold] {manager.monitor._format_status(job_status)}")
        console.print(f"[bold]Job ID:[/bold] {job_id}")
        md = job_data.get("metadata") or {}
        if isinstance(md, dict) and md.get("execution") == "subprocess":
            console.print(f"[bold]Launcher PID:[/bold] {md.get('launcher_pid', 'N/A')}")
        else:
            console.print(f"[bold]SLURM Job ID:[/bold] {job_data.get('slurm_job_id', 'N/A')}")
        console.print(f"[bold]Type:[/bold] {job_data['job_type']}")
        if job_data.get("experiment_name"):
            console.print(f"[bold]Experiment:[/bold] {job_data['experiment_name']}")
        if isinstance(md, dict) and md.get("sacct_unavailable"):
            console.print(
                "[dim]SLURM accounting disabled on this cluster; "
                "using squeue + disk probes.[/dim]"
            )
        console.print()
    except Exception as e:
        console.print(f"[red]Error checking status:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("job_id")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config (resolved from job binding if omitted).")
@click.option("--interval", "-i", type=int, help="Poll interval in seconds.")
def monitor(job_id: str, cluster_name: Optional[str], interval: Optional[int]):
    """Monitor job with live updates until completion."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=job_id, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        console.print(f"[bold cyan]Monitoring job {job_id}...[/bold cyan]\n")
        final_status = manager.monitor_job(job_id, poll_interval=interval)
        if final_status == JobStatus.COMPLETED:
            if click.confirm("\nJob completed. Fetch results now?", default=True):
                results_dir = manager.fetch_results(job_id)
                console.print(f"\n[green]Results saved to:[/green] {results_dir}")
    except Exception as e:
        console.print(f"[red]Error monitoring job:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("job_id")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config (resolved from job binding if omitted).")
@click.option("--tail", "-n", type=int, help="Number of lines to show.")
@click.option("--follow", "-f", is_flag=True, help="Follow logs (like tail -f).")
def logs(job_id: str, cluster_name: Optional[str], tail: Optional[int], follow: bool):
    """View job logs."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=job_id, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        from hyperdrive.job import ClusterJob
        job = ClusterJob.from_db(job_id, manager.config, manager.state_manager)
        if job is None:
            console.print(f"[red]Job {job_id} not found[/red]")
            sys.exit(1)
        with manager._get_connection() as connection:
            manager.monitor.tail_logs(job, connection, lines=tail, follow=follow)
    except Exception as e:
        console.print(f"[red]Error viewing logs:[/red] {e}")
        if "--verbose" in sys.argv or "-v" in sys.argv:
            console.print_exception()
        sys.exit(1)


@cli.command()
@click.argument("job_id")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config (resolved from job binding if omitted).")
@click.option("--output-dir", "-o", type=click.Path(), help="Local output directory.")
def fetch(job_id: str, cluster_name: Optional[str], output_dir: Optional[str]):
    """Fetch job results from cluster."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=job_id, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        console.print(f"[bold cyan]Fetching results for job {job_id}...[/bold cyan]\n")
        output_path = Path(output_dir) if output_dir else None
        results_dir = manager.fetch_results(job_id, output_dir=output_path)
        console.print(f"\n[bold green]Results fetched successfully![/bold green]")
        console.print(f"Location: [cyan]{results_dir}[/cyan]")
    except Exception as e:
        console.print(f"[red]Error fetching results:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("job_id")
@click.option("--cluster", "-c", "cluster_name", default=None, help="Override cluster config (resolved from job binding if omitted).")
@click.confirmation_option(prompt="Are you sure you want to cancel this job?")
def cancel(job_id: str, cluster_name: Optional[str]):
    """Cancel a running job."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=job_id, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        console.print(f"[yellow]Cancelling job {job_id}...[/yellow]")
        success = manager.cancel_job(job_id)
        if success:
            console.print(f"[bold green]Job cancelled successfully[/bold green]")
        else:
            console.print(f"[red]Failed to cancel job[/red]")
            sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error cancelling job:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.option("--cluster", "-c", "cluster_name", default=None, help="Cluster config name (resolved from default if omitted).")
def config(cluster_name: Optional[str]):
    """Show current cluster configuration."""
    try:
        resolved = _resolve_cluster_or_exit(job_id=None, cluster_name=cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        from rich.panel import Panel
        from rich.syntax import Syntax

        config_dict = manager.config.to_dict()
        config_yaml = yaml.dump(config_dict, default_flow_style=False, sort_keys=False)
        syntax = Syntax(config_yaml, "yaml", theme="monokai", line_numbers=True)
        panel = Panel(syntax, title=f"[bold cyan]Cluster Configuration ({resolved})[/bold cyan]", border_style="cyan")
        console.print()
        console.print(panel)
        console.print()
    except Exception as e:
        console.print(f"[red]Error displaying config:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("cluster_name", required=False)
@click.option("--cluster", "-c", "cluster_opt", default=None, help="Cluster config name (else positional / resolver).")
def doctor(cluster_name: Optional[str], cluster_opt: Optional[str]):
    """Preflight-check a cluster: connectivity, sbatch, base_dir, venv, git repo.

    Read-only. Use before submitting to a freshly-configured cluster, or to
    diagnose why a submit failed.
    """
    try:
        resolved = _resolve_cluster_or_exit(job_id=None, cluster_name=cluster_opt or cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        cfg = manager.config
        mode = cfg.cluster.mode
        base_dir = manager._get_base_dir(resolve_remote=False)
        console.print(
            f"\n[bold cyan]Doctor: {resolved}[/bold cyan] "
            f"(mode={mode}, base_dir={base_dir})\n"
        )

        checks = []  # (label, ok, detail)
        try:
            with manager._get_connection() as conn:
                ec, out, err = conn.execute_command("echo hyperdrive-doctor-ok")
                conn_ok = ec == 0 and "hyperdrive-doctor-ok" in out
                checks.append(("connect / exec", conn_ok, "" if conn_ok else (err or "").strip()[:140]))

                if mode == "ssh" and is_home_relative(base_dir):
                    base_dir = expand_remote_home(base_dir, conn.home_directory())

                ec, _, _ = conn.execute_command(f"test -d {shlex.quote(base_dir)}")
                checks.append(("base_dir exists", ec == 0, base_dir))

                venv_rel = cfg.subprocess.venv_relative_path if mode == "subprocess" else "venv"
                activate = f"{base_dir.rstrip('/')}/{venv_rel}/bin/activate"
                ec, _, _ = conn.execute_command(f"test -f {shlex.quote(activate)}")
                checks.append(("venv present", ec == 0, f"{venv_rel}/bin/activate"))

                if mode in ("ssh", "local"):
                    ec, out, _ = conn.execute_command("command -v sbatch")
                    checks.append(("sbatch on PATH", ec == 0, out.strip()))

                if mode == "ssh" and cfg.sync.strategy == "git":
                    ec, _, _ = conn.execute_command(f"test -d {shlex.quote(base_dir.rstrip('/') + '/.git')}")
                    checks.append(("git repo at base_dir", ec == 0, "sync.strategy=git needs a clone here"))
        except Exception as e:
            checks.append(("connect / exec", False, str(e)[:160]))

        all_ok = True
        for label, ok, detail in checks:
            mark = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
            all_ok = all_ok and ok
            console.print(f"  [{mark}] {label}" + (f"  [dim]{detail}[/dim]" if detail else ""))
        console.print()
        if not all_ok:
            console.print(
                f"[yellow]Some checks failed.[/yellow] Run "
                f"[cyan]hyperdrive onboard {resolved}[/cyan] to set up the repo/venv."
            )
            sys.exit(1)
        console.print("[green]All checks passed.[/green]")
    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[red]Error running doctor:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("cluster_name", required=False)
@click.option("--cluster", "-c", "cluster_opt", default=None, help="Cluster config name (else positional / resolver).")
@click.option("--venv/--no-venv", "do_venv", default=True, help="Build the venv (sync.venv_setup_command) if missing.")
@click.option("--force-venv", is_flag=True, help="Rebuild the venv even if it already exists.")
def onboard(cluster_name: Optional[str], cluster_opt: Optional[str], do_venv: bool, force_venv: bool):
    """Prepare an ssh cluster: ensure the repo at base_dir, then build the venv.

    Idempotent. With sync.strategy=git the repo is cloned (first time) or
    fetched+pulled; with sync.strategy=rsync the local working tree is pushed
    (no git remote needed on the cluster). The venv is built via
    sync.venv_setup_command when missing.
    """
    try:
        resolved = _resolve_cluster_or_exit(job_id=None, cluster_name=cluster_opt or cluster_name)
        manager = ClusterManager.from_config(config_name=resolved)
        cfg = manager.config
        mode = cfg.cluster.mode
        base_dir = manager._get_base_dir()

        if mode != "ssh":
            console.print(
                f"[yellow]onboard targets ssh-mode clusters; {resolved} is mode={mode}.[/yellow]\n"
                "For local/subprocess the repo + venv already live on this machine."
            )
            return

        console.print(
            f"\n[bold cyan]Onboarding {resolved}[/bold cyan] -> "
            f"{cfg.cluster.hostname}:{base_dir}\n"
        )
        with manager._get_connection() as conn:
            repo_present = conn.file_exists(f"{base_dir.rstrip('/')}/.git")
            branch = cfg.cluster.remote_branch

            if cfg.sync.strategy == "rsync":
                console.print("Strategy [bold]rsync[/bold]: pushing working tree...")
                manager._rsync_to_cluster(conn, base_dir)
            elif repo_present:
                console.print(f"Repo present; fetch + checkout {branch} + pull...")
                quoted_branch = shlex.quote(str(branch))
                for cmd in (
                    "git fetch origin",
                    f"git checkout {quoted_branch}",
                    f"git pull origin {quoted_branch}",
                ):
                    ec, _, err = conn.execute_command(cmd, workdir=base_dir)
                    if ec != 0:
                        raise RuntimeError(f"'{cmd}' failed: {(err or '').strip()[:200]}")
            else:
                origin = manager.git_sync.get_remote_url()
                console.print(f"Cloning {origin} -> {base_dir} ...")
                conn.execute_command(f"mkdir -p {shlex.quote(str(Path(base_dir).parent))}")
                ec, _, err = conn.execute_command(
                    f"git clone {shlex.quote(origin)} {shlex.quote(base_dir)}"
                )
                if ec != 0:
                    raise RuntimeError(
                        f"git clone failed: {(err or '').strip()[:300]}\n"
                        f"Hint: the cluster needs access to {origin} "
                        "(add a deploy key, or use sync.strategy: rsync)."
                    )
                conn.execute_command(f"git checkout {shlex.quote(str(branch))}", workdir=base_dir)

            activate = f"{base_dir.rstrip('/')}/venv/bin/activate"
            venv_present = conn.file_exists(activate)
            if do_venv and (force_venv or not venv_present):
                console.print(
                    f"Building venv via [cyan]{cfg.sync.venv_setup_command}[/cyan] "
                    "(may take several minutes)..."
                )
                ec, _, err = conn.execute_command(
                    cfg.sync.venv_setup_command, workdir=base_dir, timeout=3600
                )
                if ec != 0:
                    raise RuntimeError(f"venv setup failed: {(err or '').strip()[:300]}")
                console.print("[green]venv built.[/green]")
            elif venv_present:
                console.print("venv already present; skipping build (use --force-venv to rebuild).")

        console.print(
            f"\n[green]{resolved} onboarded.[/green] Verify with: "
            f"[cyan]hyperdrive doctor {resolved}[/cyan]"
        )
    except Exception as e:
        console.print(f"[red]Error onboarding:[/red] {e}")
        sys.exit(1)


@cli.command()
def version():
    """Show Hyperdrive version."""
    from hyperdrive import __version__
    console.print(f"Hyperdrive version: [cyan]{__version__}[/cyan]")


if __name__ == "__main__":
    cli()
