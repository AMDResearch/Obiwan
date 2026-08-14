"""Local state management for tracking cluster jobs."""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from enum import Enum

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    """SLURM job status enumeration."""
    
    PENDING = "PENDING"          # Job is queued
    RUNNING = "RUNNING"          # Job is executing
    COMPLETED = "COMPLETED"      # Job finished successfully
    FAILED = "FAILED"            # Job failed
    CANCELLED = "CANCELLED"      # Job was cancelled
    TIMEOUT = "TIMEOUT"          # Job exceeded time limit
    OUT_OF_MEMORY = "OUT_OF_MEMORY"  # Job ran out of memory
    UNKNOWN = "UNKNOWN"          # Status unknown


class JobType(Enum):
    """Type of cluster job."""
    
    TRAINING = "training"
    INFERENCE = "inference"
    EXPERIMENT = "experiment"
    CUSTOM = "custom"


class JobStateManager:
    """Manages local database of submitted cluster jobs."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize job state manager.
        
        Args:
            db_path: Path to SQLite database (defaults to ~/.hyperdrive/jobs.db)
        """
        if db_path is None:
            db_path = Path.home() / ".hyperdrive" / "jobs.db"
        
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._init_database()
    
    def _init_database(self) -> None:
        """Initialize database schema (migration-safe)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    slurm_job_id TEXT,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_path TEXT,
                    submit_time TEXT NOT NULL,
                    start_time TEXT,
                    end_time TEXT,
                    cluster_hostname TEXT,
                    cluster_config TEXT,
                    remote_workdir TEXT,
                    local_results_dir TEXT,
                    results_fetched INTEGER DEFAULT 0,
                    commit_hash TEXT,
                    branch TEXT,
                    metadata TEXT,
                    notes TEXT,
                    experiment_name TEXT,
                    experiment_config TEXT
                )
            """)
            # Migrate older databases that lack newer columns.
            # Use try/except because PRAGMA-based detection can race with
            # concurrent processes or cached connections.
            for col in ("experiment_name", "experiment_config", "cluster_config"):
                try:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} TEXT")
                except sqlite3.OperationalError:
                    pass  # column already exists
            conn.commit()
    
    def save_job(
        self,
        job_id: str,
        job_type: JobType,
        status: JobStatus,
        config_path: Optional[str] = None,
        slurm_job_id: Optional[str] = None,
        cluster_hostname: Optional[str] = None,
        cluster_config: Optional[str] = None,
        remote_workdir: Optional[str] = None,
        commit_hash: Optional[str] = None,
        branch: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        notes: Optional[str] = None,
        experiment_name: Optional[str] = None,
        experiment_config: Optional[str] = None,
    ) -> None:
        """Save or update job in database."""
        submit_time = datetime.now().isoformat()
        metadata_json = json.dumps(metadata) if metadata else None
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO jobs (
                    job_id, slurm_job_id, job_type, status, config_path,
                    submit_time, cluster_hostname, cluster_config, remote_workdir,
                    commit_hash, branch, metadata, notes,
                    experiment_name, experiment_config
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                job_id,
                slurm_job_id,
                job_type.value,
                status.value,
                config_path,
                submit_time,
                cluster_hostname,
                cluster_config,
                remote_workdir,
                commit_hash,
                branch,
                metadata_json,
                notes,
                experiment_name,
                experiment_config,
            ))
            conn.commit()
        
        logger.debug(f"Saved job {job_id} to database")
    
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get job information from database.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job information dictionary or None if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
            row = cursor.fetchone()
            
            if row is None:
                return None
            
            job_data = dict(row)
            if job_data["metadata"]:
                job_data["metadata"] = json.loads(job_data["metadata"])
            
            return job_data
    
    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> None:
        """Update job status.
        
        Args:
            job_id: Job identifier
            status: New status
            start_time: Job start time (ISO format)
            end_time: Job end time (ISO format)
        """
        with sqlite3.connect(self.db_path) as conn:
            updates = ["status = ?"]
            params = [status.value]
            
            if start_time:
                updates.append("start_time = ?")
                params.append(start_time)
            
            if end_time:
                updates.append("end_time = ?")
                params.append(end_time)
            
            params.append(job_id)
            
            query = f"UPDATE jobs SET {', '.join(updates)} WHERE job_id = ?"
            conn.execute(query, params)
            conn.commit()
        
        logger.debug(f"Updated job {job_id} status to {status.value}")
    
    def mark_results_fetched(self, job_id: str, local_results_dir: str) -> None:
        """Mark job results as fetched.
        
        Args:
            job_id: Job identifier
            local_results_dir: Path to local results directory
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE jobs
                SET results_fetched = 1, local_results_dir = ?
                WHERE job_id = ?
            """, (local_results_dir, job_id))
            conn.commit()
        
        logger.debug(f"Marked results fetched for job {job_id}")
    
    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        job_type: Optional[JobType] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """List jobs from database.
        
        Args:
            status: Filter by status
            job_type: Filter by job type
            limit: Maximum number of jobs to return
            
        Returns:
            List of job dictionaries
        """
        query = "SELECT * FROM jobs"
        conditions = []
        params = []
        
        if status:
            conditions.append("status = ?")
            params.append(status.value)
        
        if job_type:
            conditions.append("job_type = ?")
            params.append(job_type.value)
        
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        
        query += " ORDER BY submit_time DESC LIMIT ?"
        params.append(limit)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()
            
            jobs = []
            for row in rows:
                job_data = dict(row)
                if job_data["metadata"]:
                    job_data["metadata"] = json.loads(job_data["metadata"])
                jobs.append(job_data)
            
            return jobs
    
    def delete_job(self, job_id: str) -> None:
        """Delete job from database.
        
        Args:
            job_id: Job identifier
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
        
        logger.debug(f"Deleted job {job_id} from database")
    
    def get_active_jobs(self) -> List[Dict[str, Any]]:
        """Get all active (pending or running) jobs.
        
        Returns:
            List of active job dictionaries
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM jobs
                WHERE status IN ('PENDING', 'RUNNING')
                ORDER BY submit_time DESC
            """)
            rows = cursor.fetchall()
            
            jobs = []
            for row in rows:
                job_data = dict(row)
                if job_data["metadata"]:
                    job_data["metadata"] = json.loads(job_data["metadata"])
                jobs.append(job_data)
            
            return jobs
