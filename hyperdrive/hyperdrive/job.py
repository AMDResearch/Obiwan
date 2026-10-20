"""Cluster job representation and management."""

import logging
import os
import re
import shlex
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import uuid

from hyperdrive.config import ClusterConfig
from hyperdrive.connection import ClusterConnectionProtocol, quote_remote_path
from hyperdrive.state import JobStatus, JobType, JobStateManager

logger = logging.getLogger(__name__)

# (status, start_time, end_time) returned by the SLURM status probes.
_ProbeResult = Tuple[JobStatus, Optional[datetime], Optional[datetime]]


class ClusterJob:
    """Represents a single SLURM job on the cluster.
    
    Manages job lifecycle including submission, status checking,
    log retrieval, and result fetching.
    """
    
    def __init__(
        self,
        job_id: str,
        job_type: JobType,
        config: ClusterConfig,
        state_manager: JobStateManager,
        slurm_job_id: Optional[str] = None,
        config_path: Optional[str] = None,
        remote_workdir: Optional[str] = None,
        commit_hash: Optional[str] = None,
        branch: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        experiment_name: Optional[str] = None,
        experiment_config_yaml: Optional[str] = None,
        cluster_config: Optional[str] = None,
    ):
        self.job_id = job_id
        self.job_type = job_type
        self.config = config
        self.state_manager = state_manager
        self.slurm_job_id = slurm_job_id
        self.config_path = config_path
        self.remote_workdir = remote_workdir
        self.commit_hash = commit_hash
        self.branch = branch
        self.metadata = metadata or {}
        self.experiment_name = experiment_name
        self.experiment_config_yaml = experiment_config_yaml
        self.cluster_config = cluster_config
        
        self.status = JobStatus.PENDING
        self.submit_time: Optional[datetime] = None
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None

    def is_subprocess_execution(self) -> bool:
        """True if this job was started with ``cluster.mode: subprocess``."""
        return self.metadata.get("execution") == "subprocess"
    
    @classmethod
    def create(
        cls,
        job_type: JobType,
        config: ClusterConfig,
        state_manager: JobStateManager,
        config_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        experiment_name: Optional[str] = None,
        experiment_config_yaml: Optional[str] = None,
        cluster_config: Optional[str] = None,
    ) -> "ClusterJob":
        """Create a new cluster job with a human-readable run ID.

        ID format: ``<timestamp>_<name>_<uuid8>`` where *name* is the
        experiment name (sanitised) or the job type.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(experiment_name) if experiment_name else job_type.value
        short_uuid = uuid.uuid4().hex[:8]
        job_id = f"{ts}_{slug}_{short_uuid}"

        return cls(
            job_id=job_id,
            job_type=job_type,
            config=config,
            state_manager=state_manager,
            config_path=config_path,
            metadata=metadata,
            experiment_name=experiment_name,
            experiment_config_yaml=experiment_config_yaml,
            cluster_config=cluster_config,
        )
    
    @classmethod
    def from_db(
        cls,
        job_id: str,
        config: ClusterConfig,
        state_manager: JobStateManager,
    ) -> Optional["ClusterJob"]:
        """Load job from database.
        
        Args:
            job_id: Job identifier
            config: Cluster configuration
            state_manager: Job state manager
            
        Returns:
            ClusterJob instance or None if not found
        """
        job_data = state_manager.get_job(job_id)
        if job_data is None:
            return None
        
        job = cls(
            job_id=job_id,
            job_type=JobType(job_data["job_type"]),
            config=config,
            state_manager=state_manager,
            slurm_job_id=job_data.get("slurm_job_id"),
            config_path=job_data.get("config_path"),
            remote_workdir=job_data.get("remote_workdir"),
            commit_hash=job_data.get("commit_hash"),
            branch=job_data.get("branch"),
            metadata=job_data.get("metadata"),
            experiment_name=job_data.get("experiment_name"),
            experiment_config_yaml=job_data.get("experiment_config"),
            cluster_config=job_data.get("cluster_config"),
        )
        
        job.status = JobStatus(job_data["status"])
        
        if job_data.get("submit_time"):
            job.submit_time = datetime.fromisoformat(job_data["submit_time"])
        if job_data.get("start_time"):
            job.start_time = datetime.fromisoformat(job_data["start_time"])
        if job_data.get("end_time"):
            job.end_time = datetime.fromisoformat(job_data["end_time"])
        
        return job
    
    def save_to_db(self) -> None:
        """Save job state to database."""
        self.state_manager.save_job(
            job_id=self.job_id,
            job_type=self.job_type,
            status=self.status,
            config_path=self.config_path,
            slurm_job_id=self.slurm_job_id,
            cluster_hostname=self.config.cluster.hostname,
            cluster_config=self.cluster_config,
            remote_workdir=self.remote_workdir,
            commit_hash=self.commit_hash,
            branch=self.branch,
            metadata=self.metadata,
            experiment_name=self.experiment_name,
            experiment_config=self.experiment_config_yaml,
        )
    
    # SLURM state string -> internal JobStatus. Shared by sacct and squeue paths.
    _SLURM_STATE_MAP: Dict[str, JobStatus] = {
        "PENDING": JobStatus.PENDING,
        "RUNNING": JobStatus.RUNNING,
        "COMPLETED": JobStatus.COMPLETED,
        "FAILED": JobStatus.FAILED,
        "CANCELLED": JobStatus.CANCELLED,
        "TIMEOUT": JobStatus.TIMEOUT,
        "OUT_OF_MEMORY": JobStatus.OUT_OF_MEMORY,
        "NODE_FAIL": JobStatus.FAILED,
        "PREEMPTED": JobStatus.CANCELLED,
        # squeue also emits these abbreviations in some versions:
        "CONFIGURING": JobStatus.PENDING,
        "COMPLETING": JobStatus.RUNNING,
    }

    _EXIT_CODE_REGEX = re.compile(r"Experiment finished with exit code:\s*(-?\d+)")

    def update_slurm_status(self, connection: ClusterConnectionProtocol) -> JobStatus:
        """Query SLURM or local subprocess state for current job status.

        Calls ``_query_via_sacct``, ``_query_via_squeue``, and
        ``_query_via_disk`` in order; the first to return data wins. This
        keeps the ``sacct`` happy path on clusters with accounting enabled
        while making progress on clusters without ``slurmdbd``, where
        ``sacct`` exits with ``Slurm accounting storage is disabled``.

        Args:
            connection: Active cluster connection.

        Returns:
            Updated job status. If no source has information yet (job
            freshly submitted, not yet in the controller's memory, no
            log file on disk), keeps the current in-memory status.
        """
        if self.is_subprocess_execution():
            return self._update_subprocess_status(connection)

        if not self.slurm_job_id:
            logger.warning(f"Job {self.job_id} has no SLURM job ID")
            return self.status

        try:
            probe = (
                self._query_via_sacct(connection)
                or self._query_via_squeue(connection)
                or self._query_via_disk(connection)
            )
            if probe is None:
                return self.status

            new_status, start, end = probe
            if start is not None:
                self.start_time = start
            if end is not None:
                self.end_time = end

            if new_status != self.status:
                logger.info(
                    "Job %s status changed: %s -> %s",
                    self.job_id,
                    self.status.value,
                    new_status.value,
                )
                self.status = new_status
                self.state_manager.update_status(
                    job_id=self.job_id,
                    status=new_status,
                    start_time=self.start_time.isoformat() if self.start_time else None,
                    end_time=self.end_time.isoformat() if self.end_time else None,
                )
            return self.status

        except Exception as e:
            logger.error(f"Error checking SLURM status: {e}")
            return self.status

    # --------------------------------------------------------------
    # SLURM status probes (called in order by update_slurm_status)
    # --------------------------------------------------------------

    def _query_via_sacct(
        self, connection: ClusterConnectionProtocol
    ) -> Optional["_ProbeResult"]:
        """Ask slurmdbd via ``sacct``; authoritative when accounting is enabled."""
        exit_code, stdout, stderr = connection.execute_command(
            f"sacct -j {shlex.quote(str(self.slurm_job_id))} "
            "--format=State,Start,End --noheader --parsable2"
        )

        if exit_code != 0:
            stderr_text = (stderr or "").strip()
            if "accounting storage is disabled" in stderr_text.lower():
                # Expected on clusters without slurmdbd. Remember
                # this so callers (e.g. `hyperdrive status`) can annotate
                # output, and so we don't wake anyone up with a red WARNING.
                if not self.metadata.get("sacct_unavailable"):
                    logger.debug(
                        "sacct unavailable for job %s: %s",
                        self.job_id,
                        stderr_text,
                    )
                    self.metadata["sacct_unavailable"] = True
                    # Persist the flag so subsequent processes (e.g. a new
                    # `hyperdrive status` invocation) can surface it without
                    # having to reproduce the sacct failure themselves.
                    try:
                        self.save_to_db()
                    except Exception as persist_err:  # pragma: no cover
                        logger.debug(
                            "Could not persist sacct_unavailable flag: %s",
                            persist_err,
                        )
            else:
                logger.warning("Failed to query SLURM via sacct: %s", stderr_text)
            return None

        lines = (stdout or "").strip().split("\n")
        if not lines or not lines[0].strip():
            return None

        parts = lines[0].split("|")
        slurm_state = parts[0].strip() if parts else ""
        if not slurm_state:
            return None

        new_status = self._SLURM_STATE_MAP.get(slurm_state, JobStatus.UNKNOWN)
        start = self._parse_slurm_time(parts[1]) if len(parts) >= 2 else None
        end = self._parse_slurm_time(parts[2]) if len(parts) >= 3 else None
        return new_status, start, end

    def _query_via_squeue(
        self, connection: ClusterConnectionProtocol
    ) -> Optional["_ProbeResult"]:
        """Ask slurmctld via ``squeue``; covers pending/running without slurmdbd.

        ``squeue`` only tracks active jobs; once the controller purges
        the record (after ``MinJobAge``, typically 5 min), this returns
        ``None`` and the caller falls through to the disk probe.
        """
        exit_code, stdout, stderr = connection.execute_command(
            f"squeue -j {shlex.quote(str(self.slurm_job_id))} -h -o '%T|%S|%e'"
        )

        if exit_code != 0:
            stderr_text = (stderr or "").strip()
            if "invalid job id" in stderr_text.lower():
                # Job no longer tracked by the controller; fall through to disk.
                return None
            logger.debug("squeue returned non-zero for job %s: %s", self.job_id, stderr_text)
            return None

        line = (stdout or "").strip().split("\n", 1)[0].strip()
        if not line:
            # squeue exits 0 with empty output when the job is no longer active
            return None

        parts = line.split("|")
        slurm_state = parts[0].strip() if parts else ""
        if not slurm_state:
            return None

        new_status = self._SLURM_STATE_MAP.get(slurm_state, JobStatus.UNKNOWN)
        start = self._parse_slurm_time(parts[1]) if len(parts) >= 2 else None
        end = self._parse_slurm_time(parts[2]) if len(parts) >= 3 else None
        return new_status, start, end

    def _query_via_disk(
        self, connection: ClusterConnectionProtocol
    ) -> Optional["_ProbeResult"]:
        """Derive a terminal status from run-dir artifacts.

        Used after the controller has purged the job and ``squeue``
        returns nothing. Prefers ``exit_code.txt`` (written by the
        SLURM template post-completion) over regex on the stdout tail.
        """
        if not self.remote_workdir:
            return None

        workdir = self.remote_workdir.rstrip("/")
        exit_code_path = f"{workdir}/exit_code.txt"
        stdout_path = f"{workdir}/slurm-{self.slurm_job_id}.out"

        try:
            has_exit_file = connection.file_exists(exit_code_path)
        except Exception as e:  # pragma: no cover - connection-specific
            logger.debug("file_exists(%s) raised %s", exit_code_path, e)
            has_exit_file = False

        if has_exit_file:
            try:
                raw = connection.read_file(exit_code_path).strip()
                first = raw.splitlines()[0] if raw else ""
                code = int(first) if first else 1
            except (ValueError, OSError, IndexError):
                code = 1
            new_status = JobStatus.COMPLETED if code == 0 else JobStatus.FAILED
            end = self._stat_mtime(connection, exit_code_path)
            start = self._stat_mtime(connection, stdout_path)
            return new_status, start, end

        try:
            has_stdout = connection.file_exists(stdout_path)
        except Exception as e:  # pragma: no cover
            logger.debug("file_exists(%s) raised %s", stdout_path, e)
            has_stdout = False

        if not has_stdout:
            # Pre-execution window: nothing on disk yet.
            return None

        # No sentinel but stdout exists -- try regex on the tail.
        exit_code_cmd, tail_stdout, _ = connection.execute_command(
            f"tail -n 50 {quote_remote_path(stdout_path)}"
        )
        if exit_code_cmd == 0:
            match = self._EXIT_CODE_REGEX.search(tail_stdout or "")
            if match:
                try:
                    code = int(match.group(1))
                except ValueError:
                    code = 1
                new_status = JobStatus.COMPLETED if code == 0 else JobStatus.FAILED
                end = self._stat_mtime(connection, stdout_path)
                start = end
                return new_status, start, end

        # Stdout exists but no terminal marker yet; status unchanged.
        return None

    # --------------------------------------------------------------
    # Small utilities shared by the probes
    # --------------------------------------------------------------

    @staticmethod
    def _parse_slurm_time(value: str) -> Optional[datetime]:
        """Parse a SLURM Start/End timestamp; ``None``/``Unknown`` -> ``None``."""
        value = (value or "").strip()
        if not value or value in {"Unknown", "N/A"}:
            return None
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    @staticmethod
    def _stat_mtime(
        connection: ClusterConnectionProtocol, path: str
    ) -> Optional[datetime]:
        """Return the mtime of ``path`` as a ``datetime``, or ``None`` on failure.

        Uses ``stat -c %Y`` (GNU coreutils; present on every Linux login
        node we target). If the command fails or parsing fails, returns
        ``None`` so callers just fall back to leaving the timestamp unset.
        """
        try:
            exit_code, stdout, _ = connection.execute_command(
                f"stat -c %Y {quote_remote_path(path)}"
            )
        except Exception:  # pragma: no cover - connection-specific
            return None
        if exit_code != 0:
            return None
        try:
            epoch = int((stdout or "").strip().splitlines()[0])
        except (ValueError, IndexError):
            return None
        return datetime.fromtimestamp(epoch)

    def _update_subprocess_status(self, connection: ClusterConnectionProtocol) -> JobStatus:
        """Poll PID / exit_code.txt for local subprocess runs (no SLURM)."""
        _ = connection  # logs read from local run dir
        terminal = {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.TIMEOUT,
            JobStatus.OUT_OF_MEMORY,
        }
        if self.status in terminal:
            return self.status

        pid = self.metadata.get("launcher_pid")
        if pid is None:
            logger.warning("Subprocess job %s has no launcher_pid in metadata", self.job_id)
            return self.status

        if not self.remote_workdir:
            return self.status

        run_dir = Path(self.remote_workdir)
        exit_file = run_dir / "exit_code.txt"

        if exit_file.exists():
            try:
                raw = exit_file.read_text(encoding="utf-8").strip()
                first_line = raw.splitlines()[0] if raw else ""
                code = int(first_line) if first_line else 1
            except (ValueError, OSError, IndexError):
                code = 1
            new_status = JobStatus.COMPLETED if code == 0 else JobStatus.FAILED
            if new_status != self.status:
                logger.info(
                    "Job %s subprocess finished: %s -> %s (exit %s)",
                    self.job_id,
                    self.status.value,
                    new_status.value,
                    code,
                )
                self.status = new_status
                self.end_time = datetime.now()
                self.state_manager.update_status(
                    job_id=self.job_id,
                    status=new_status,
                    end_time=self.end_time.isoformat(),
                )
            return self.status

        try:
            os.kill(int(pid), 0)
        except OSError:
            self.metadata["subprocess_note"] = (
                "Process exited without writing exit_code.txt; inspect run.stderr.log under the run directory."
            )
            new_status = JobStatus.FAILED
            if self.status != new_status:
                self.status = new_status
                self.end_time = datetime.now()
                self.state_manager.update_status(
                    job_id=self.job_id,
                    status=new_status,
                    end_time=self.end_time.isoformat(),
                )
                self.save_to_db()
            return self.status

        if self.status == JobStatus.PENDING:
            self.status = JobStatus.RUNNING
            self.state_manager.update_status(
                job_id=self.job_id,
                status=JobStatus.RUNNING,
                start_time=self.start_time.isoformat() if self.start_time else None,
            )
        return self.status
    
    def get_logs(
        self,
        connection: ClusterConnectionProtocol,
        tail_lines: Optional[int] = None,
    ) -> Dict[str, str]:
        """Retrieve job logs from cluster.
        
        Args:
            connection: Active cluster connection
            tail_lines: Number of lines to tail (None for all)
            
        Returns:
            Dictionary with 'stdout' and 'stderr' keys
        """
        if self.is_subprocess_execution() and self.remote_workdir:
            logs: Dict[str, str] = {}
            out_path = Path(self.remote_workdir) / "run.stdout.log"
            err_path = Path(self.remote_workdir) / "run.stderr.log"
            for key, path in (("stdout", out_path), ("stderr", err_path)):
                try:
                    if path.exists():
                        text = path.read_text(encoding="utf-8", errors="replace")
                        if tail_lines:
                            lines = text.splitlines()
                            text = "\n".join(lines[-tail_lines:])
                        logs[key] = text
                    else:
                        logs[key] = ""
                except OSError:
                    logs[key] = ""
            return logs

        if not self.slurm_job_id or not self.remote_workdir:
            return {"stdout": "", "stderr": ""}
        
        logs = {}
        
        # Get stdout log
        stdout_path = f"{self.remote_workdir}/slurm-{self.slurm_job_id}.out"
        try:
            if tail_lines:
                exit_code, stdout, _ = connection.execute_command(
                    f"tail -n {int(tail_lines)} {quote_remote_path(stdout_path)}"
                )
            else:
                exit_code, stdout, _ = connection.execute_command(
                    f"cat {quote_remote_path(stdout_path)}"
                )
            
            logs["stdout"] = stdout if exit_code == 0 else ""
        except:
            logs["stdout"] = ""
        
        # Get stderr log
        stderr_path = f"{self.remote_workdir}/slurm-{self.slurm_job_id}.err"
        try:
            if tail_lines:
                exit_code, stderr, _ = connection.execute_command(
                    f"tail -n {int(tail_lines)} {quote_remote_path(stderr_path)}"
                )
            else:
                exit_code, stderr, _ = connection.execute_command(
                    f"cat {quote_remote_path(stderr_path)}"
                )
            
            logs["stderr"] = stderr if exit_code == 0 else ""
        except:
            logs["stderr"] = ""
        
        return logs
    
    def cancel(self, connection: ClusterConnectionProtocol) -> bool:
        """Cancel running job.
        
        Args:
            connection: Active cluster connection
            
        Returns:
            True if successfully cancelled
        """
        if self.is_subprocess_execution():
            pid = self.metadata.get("launcher_pid")
            if pid is None:
                logger.warning("Subprocess job %s has no launcher_pid; cannot cancel", self.job_id)
                return False
            if self.status in (
                JobStatus.COMPLETED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
            ):
                logger.info(
                    "Job %s is already finished (%s); nothing to cancel",
                    self.job_id,
                    self.status.value,
                )
                return False
            try:
                os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
            except ProcessLookupError:
                logger.info(
                    "Process group for PID %s no longer exists (job may have just finished)",
                    pid,
                )
            except PermissionError as e:
                logger.error("Permission denied sending signal to process group: %s", e)
                return False
            except OSError as e:
                logger.error("Could not cancel subprocess: %s", e)
                return False

            self.status = JobStatus.CANCELLED
            self.end_time = datetime.now()
            self.state_manager.update_status(
                job_id=self.job_id,
                status=JobStatus.CANCELLED,
                end_time=self.end_time.isoformat(),
            )
            logger.info("Sent SIGTERM to subprocess group for job %s", self.job_id)
            return True

        if not self.slurm_job_id:
            logger.warning(f"Job {self.job_id} has no SLURM job ID")
            return False
        
        try:
            logger.info(f"Cancelling job {self.job_id} (SLURM ID: {self.slurm_job_id})")
            exit_code, stdout, stderr = connection.execute_command(
                f"scancel {shlex.quote(str(self.slurm_job_id))}"
            )
            
            if exit_code == 0:
                self.status = JobStatus.CANCELLED
                self.end_time = datetime.now()
                self.state_manager.update_status(
                    job_id=self.job_id,
                    status=JobStatus.CANCELLED,
                    end_time=self.end_time.isoformat(),
                )
                logger.info(f"Job {self.job_id} cancelled successfully")
                return True
            else:
                logger.error(f"Failed to cancel job: {stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error cancelling job: {e}")
            return False
    
    def fetch_results(
        self,
        connection: ClusterConnectionProtocol,
        local_dir: Optional[Path] = None,
    ) -> Path:
        """Fetch job results from cluster.
        
        Args:
            connection: Active cluster connection
            local_dir: Local directory to save results (auto-generated if not provided)
            
        Returns:
            Path to local results directory
        """
        if local_dir is None:
            results_base = Path(self.config.results.local_results_dir)
            local_dir = results_base / self.job_id
        
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Fetching results for job {self.job_id} to {local_dir}")
        
        # Fetch each pattern
        for pattern in self.config.results.fetch_patterns:
            remote_path = f"{self.remote_workdir}/{pattern}"
            
            try:
                # Check if path exists
                if connection.file_exists(remote_path):
                    logger.debug(f"Downloading {pattern}")
                    
                    # Determine if recursive
                    is_dir = pattern.endswith("/")
                    
                    connection.download_file(
                        remote_path=remote_path,
                        local_path=local_dir / pattern.rstrip("/"),
                        recursive=is_dir,
                    )
                else:
                    logger.debug(f"Pattern {pattern} not found, skipping")
            
            except Exception as e:
                logger.warning(f"Failed to download {pattern}: {e}")
        
        # Mark results as fetched
        self.state_manager.mark_results_fetched(self.job_id, str(local_dir))
        
        logger.info(f"Results fetched to {local_dir}")
        return local_dir
    
    def __repr__(self) -> str:
        return (
            f"ClusterJob(id={self.job_id}, type={self.job_type.value}, "
            f"status={self.status.value}, slurm_id={self.slurm_job_id})"
        )


def _slugify(name: str, max_len: int = 40) -> str:
    """Turn a human experiment name into a safe filesystem/ID slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return slug[:max_len]
