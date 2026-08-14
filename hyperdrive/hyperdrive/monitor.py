"""Job monitoring with rich terminal output."""

import logging
import time
from typing import Optional
from datetime import datetime, timedelta

from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from hyperdrive.job import ClusterJob
from hyperdrive.connection import ClusterConnectionProtocol
from hyperdrive.state import JobStatus
from hyperdrive.config import MonitorConfig

logger = logging.getLogger(__name__)


class JobMonitor:
    """Monitors cluster job with rich terminal output."""
    
    def __init__(self, config: MonitorConfig, console: Optional[Console] = None):
        """Initialize job monitor.
        
        Args:
            config: Monitor configuration
            console: Rich console (creates new one if not provided)
        """
        self.config = config
        self.console = console or Console()
    
    def poll_status(
        self,
        job: ClusterJob,
        connection: ClusterConnectionProtocol,
        interval: Optional[int] = None,
        max_duration: Optional[int] = None,
    ) -> JobStatus:
        """Poll job status until completion.
        
        Args:
            job: Cluster job to monitor
            connection: Active cluster connection
            interval: Poll interval in seconds (uses config default if not provided)
            max_duration: Maximum poll duration in seconds (uses config default if not provided)
            
        Returns:
            Final job status
        """
        interval = interval or self.config.poll_interval
        max_duration = max_duration or self.config.max_poll_duration
        
        start_time = time.time()
        
        self.console.print(f"\n[bold cyan]Monitoring job {job.job_id}[/bold cyan]")
        if job.is_subprocess_execution():
            lp = job.metadata.get("launcher_pid")
            self.console.print(f"Launcher PID: {lp}")
        else:
            self.console.print(f"SLURM Job ID: {job.slurm_job_id}")
        self.console.print(f"Poll interval: {interval}s\n")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=self.console,
        ) as progress:
            
            task = progress.add_task("[cyan]Monitoring job...", total=None)
            
            while True:
                # Update status
                status = job.update_slurm_status(connection)
                
                # Update progress description
                progress.update(
                    task,
                    description=f"[cyan]Status: {self._format_status(status)}"
                )
                
                # Check if job is done
                if status in [
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                    JobStatus.TIMEOUT,
                    JobStatus.OUT_OF_MEMORY,
                ]:
                    progress.stop()
                    self._print_final_status(job)
                    return status
                
                # Check max duration
                elapsed = time.time() - start_time
                if elapsed > max_duration:
                    progress.stop()
                    self.console.print(
                        f"\n[yellow]⚠ Max poll duration ({max_duration}s) exceeded[/yellow]"
                    )
                    return status
                
                # Wait before next poll
                time.sleep(interval)
        
        return status
    
    def display_progress(self, job: ClusterJob, connection: ClusterConnectionProtocol) -> None:
        """Display job progress with live updates.
        
        Args:
            job: Cluster job
            connection: Active cluster connection
        """
        with Live(self._generate_status_panel(job, connection), refresh_per_second=1, console=self.console) as live:
            while True:
                status = job.update_slurm_status(connection)
                
                live.update(self._generate_status_panel(job, connection))
                
                if status in [
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                    JobStatus.TIMEOUT,
                    JobStatus.OUT_OF_MEMORY,
                ]:
                    break
                
                time.sleep(self.config.poll_interval)
        
        self._print_final_status(job)
    
    def tail_logs(
        self,
        job: ClusterJob,
        connection: ClusterConnectionProtocol,
        lines: Optional[int] = None,
        follow: bool = False,
    ) -> None:
        """Display job logs.
        
        Args:
            job: Cluster job
            connection: Active cluster connection
            lines: Number of lines to display
            follow: Whether to follow logs (like tail -f)
        """
        lines = lines or self.config.log_tail_lines
        
        if not follow:
            # One-time log fetch
            logs = job.get_logs(connection, tail_lines=lines)
            
            self.console.print("\n[bold cyan]Job Output (stdout):[/bold cyan]")
            self.console.print(Panel(logs["stdout"] or "[dim]No output[/dim]"))
            
            if logs["stderr"]:
                self.console.print("\n[bold red]Job Errors (stderr):[/bold red]")
                self.console.print(Panel(logs["stderr"], border_style="red"))
        else:
            # Follow logs
            self.console.print(f"\n[bold cyan]Following logs for job {job.job_id}[/bold cyan]")
            self.console.print("[dim]Press Ctrl+C to stop[/dim]\n")
            
            last_stdout_size = 0
            last_stderr_size = 0
            
            try:
                while True:
                    logs = job.get_logs(connection)
                    
                    # Print new stdout content
                    if len(logs["stdout"]) > last_stdout_size:
                        new_content = logs["stdout"][last_stdout_size:]
                        self.console.print(new_content, end="")
                        last_stdout_size = len(logs["stdout"])
                    
                    # Print new stderr content
                    if len(logs["stderr"]) > last_stderr_size:
                        new_content = logs["stderr"][last_stderr_size:]
                        self.console.print(f"[red]{new_content}[/red]", end="")
                        last_stderr_size = len(logs["stderr"])
                    
                    # Check if job is done
                    status = job.update_slurm_status(connection)
                    if status in [
                        JobStatus.COMPLETED,
                        JobStatus.FAILED,
                        JobStatus.CANCELLED,
                        JobStatus.TIMEOUT,
                        JobStatus.OUT_OF_MEMORY,
                    ]:
                        self.console.print(f"\n[bold]Job finished with status: {self._format_status(status)}[/bold]")
                        break
                    
                    time.sleep(2)  # Poll every 2 seconds for logs
            
            except KeyboardInterrupt:
                self.console.print("\n\n[yellow]Stopped following logs[/yellow]")
    
    def display_job_list(self, jobs: list, show_cluster: bool = False, title: str = "Cluster Jobs") -> None:
        """Display list of jobs in a table.

        Args:
            jobs: List of job dictionaries from database
            show_cluster: If True, include a Cluster column sourced from
                each row's ``cluster_config`` field. Intended for multi-
                cluster views (e.g. ``hyperdrive list --all-clusters``).
            title: Table title.
        """
        if not jobs:
            self.console.print("[yellow]No jobs found[/yellow]")
            return
        
        table = Table(title=title, show_header=True, header_style="bold cyan")
        
        table.add_column("Job ID", style="cyan", no_wrap=True)
        if show_cluster:
            table.add_column("Cluster", style="blue")
        table.add_column("Type", style="magenta")
        table.add_column("Status", style="bold")
        table.add_column("SLURM / PID", style="dim")
        table.add_column("Submitted", style="dim")
        table.add_column("Duration", style="dim")
        
        for job_data in jobs:
            # Format status with color
            status_text = self._format_status(JobStatus(job_data["status"]))
            
            # Calculate duration
            submit_time = datetime.fromisoformat(job_data["submit_time"])
            if job_data.get("end_time"):
                end_time = datetime.fromisoformat(job_data["end_time"])
                duration = self._format_duration(end_time - submit_time)
            elif job_data.get("start_time"):
                start_time = datetime.fromisoformat(job_data["start_time"])
                duration = self._format_duration(datetime.now() - start_time) + " (running)"
            else:
                duration = "N/A"
            
            md = job_data.get("metadata") or {}
            if isinstance(md, dict) and md.get("execution") == "subprocess":
                sid = str(md.get("launcher_pid", "N/A"))
            else:
                sid = job_data.get("slurm_job_id") or "N/A"

            row = [job_data["job_id"][:30]]
            if show_cluster:
                row.append(job_data.get("cluster_config") or "[dim]<unbound>[/dim]")
            row.extend(
                [
                    job_data["job_type"],
                    status_text,
                    sid,
                    submit_time.strftime("%Y-%m-%d %H:%M"),
                    duration,
                ]
            )
            table.add_row(*row)
        
        self.console.print(table)
    
    def _generate_status_panel(self, job: ClusterJob, connection: ClusterConnectionProtocol) -> Panel:
        """Generate rich panel with job status.
        
        Args:
            job: Cluster job
            connection: Active cluster connection
            
        Returns:
            Rich Panel with job information
        """
        # Create status text
        lines = []
        lines.append(f"[bold]Job ID:[/bold] {job.job_id}")
        if job.is_subprocess_execution():
            lines.append(
                f"[bold]Launcher PID:[/bold] {job.metadata.get('launcher_pid', 'N/A')}"
            )
        else:
            lines.append(f"[bold]SLURM Job ID:[/bold] {job.slurm_job_id or 'N/A'}")
        lines.append(f"[bold]Type:[/bold] {job.job_type.value}")
        lines.append(f"[bold]Status:[/bold] {self._format_status(job.status)}")
        
        if job.submit_time:
            lines.append(f"[bold]Submitted:[/bold] {job.submit_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        if job.start_time:
            lines.append(f"[bold]Started:[/bold] {job.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            elapsed = datetime.now() - job.start_time
            lines.append(f"[bold]Running for:[/bold] {self._format_duration(elapsed)}")
        
        if job.end_time:
            lines.append(f"[bold]Ended:[/bold] {job.end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            if job.start_time:
                duration = job.end_time - job.start_time
                lines.append(f"[bold]Duration:[/bold] {self._format_duration(duration)}")
        
        content = "\n".join(lines)
        
        return Panel(content, title="[bold cyan]Job Status[/bold cyan]", border_style="cyan")
    
    def _print_final_status(self, job: ClusterJob) -> None:
        """Print final job status message.
        
        Args:
            job: Cluster job
        """
        status_messages = {
            JobStatus.COMPLETED: "[bold green]✓ Job completed successfully![/bold green]",
            JobStatus.FAILED: "[bold red]✗ Job failed[/bold red]",
            JobStatus.CANCELLED: "[bold yellow]⊘ Job was cancelled[/bold yellow]",
            JobStatus.TIMEOUT: "[bold red]⏱ Job exceeded time limit[/bold red]",
            JobStatus.OUT_OF_MEMORY: "[bold red]⚠ Job ran out of memory[/bold red]",
        }
        
        message = status_messages.get(job.status, f"Job status: {job.status.value}")
        self.console.print(f"\n{message}\n")
    
    def _format_status(self, status: JobStatus) -> str:
        """Format status with color.
        
        Args:
            status: Job status
            
        Returns:
            Colored status string
        """
        status_colors = {
            JobStatus.PENDING: "[yellow]PENDING[/yellow]",
            JobStatus.RUNNING: "[cyan]RUNNING[/cyan]",
            JobStatus.COMPLETED: "[green]COMPLETED[/green]",
            JobStatus.FAILED: "[red]FAILED[/red]",
            JobStatus.CANCELLED: "[yellow]CANCELLED[/yellow]",
            JobStatus.TIMEOUT: "[red]TIMEOUT[/red]",
            JobStatus.OUT_OF_MEMORY: "[red]OUT_OF_MEMORY[/red]",
            JobStatus.UNKNOWN: "[dim]UNKNOWN[/dim]",
        }
        
        return status_colors.get(status, status.value)
    
    def _format_duration(self, duration: timedelta) -> str:
        """Format duration in human-readable form.
        
        Args:
            duration: Time duration
            
        Returns:
            Formatted duration string
        """
        total_seconds = int(duration.total_seconds())
        
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"
