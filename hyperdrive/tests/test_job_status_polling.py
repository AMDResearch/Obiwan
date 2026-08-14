"""Tests for the sacct -> squeue -> disk fallback in ``update_slurm_status``.

Uses a stub :class:`ClusterConnectionProtocol` that routes commands by
prefix to canned responses, plus an in-memory virtual filesystem for
the disk probe. No real SLURM is required.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Optional, Tuple

import pytest

from hyperdrive.job import ClusterJob
from hyperdrive.state import JobStatus, JobType


# ----------------------------------------------------------------------
# Stub connection
# ----------------------------------------------------------------------


class StubConnection:
    """Route ``execute_command`` / ``file_exists`` / ``read_file`` via tables."""

    def __init__(
        self,
        command_responses: Optional[Dict[str, Tuple[int, str, str]]] = None,
        files: Optional[Dict[str, str]] = None,
    ):
        # Key is a prefix; first match wins.
        self.command_responses: Dict[str, Tuple[int, str, str]] = command_responses or {}
        self.files: Dict[str, str] = files or {}
        self.calls: list = []

    def execute_command(self, command: str, workdir=None, timeout: int = 300):
        self.calls.append(command)
        for prefix, response in self.command_responses.items():
            if command.startswith(prefix):
                return response
        return (127, "", f"unmocked command: {command!r}")

    def file_exists(self, remote_path: str) -> bool:
        return remote_path in self.files

    def read_file(self, remote_path: str) -> str:
        return self.files[remote_path]

    # Context manager stubs (tests don't use them, but keep the protocol happy).
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


# ----------------------------------------------------------------------
# Fixture helpers
# ----------------------------------------------------------------------


@pytest.fixture
def submitted_job(test_config, state_manager):
    """A freshly-submitted ClusterJob with slurm_job_id and remote_workdir."""
    job = ClusterJob.create(
        job_type=JobType.EXPERIMENT,
        config=test_config,
        state_manager=state_manager,
        experiment_name="stubjob",
    )
    job.slurm_job_id = "12345"
    job.remote_workdir = "/remote/runs/stubjob"
    job.save_to_db()
    return job


def _sacct_ok(state: str, start: str = "2026-04-23T18:00:00", end: str = "Unknown"):
    """Build a canned sacct success response for the stub connection."""
    return (0, f"{state}|{start}|{end}", "")


SACCT_DISABLED = (1, "", "Slurm accounting storage is disabled")
SQUEUE_INVALID = (1, "", "slurm_load_jobs error: Invalid job id specified")


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


def test_sacct_happy_path_unchanged(submitted_job, caplog):
    """sacct returns PENDING -> status becomes PENDING via sacct path."""
    conn = StubConnection(
        command_responses={
            "sacct ": _sacct_ok("PENDING", start="Unknown"),
        }
    )
    with caplog.at_level(logging.WARNING):
        status = submitted_job.update_slurm_status(conn)

    assert status == JobStatus.PENDING
    # Only sacct should have been called; no fallback.
    assert len(conn.calls) == 1
    assert conn.calls[0].startswith("sacct ")
    # No warning on the happy path.
    assert caplog.records == []


def test_sacct_happy_path_running_sets_start_time(submitted_job):
    conn = StubConnection(
        command_responses={
            "sacct ": _sacct_ok("RUNNING", start="2026-04-23T18:05:00"),
        }
    )
    status = submitted_job.update_slurm_status(conn)
    assert status == JobStatus.RUNNING
    assert submitted_job.start_time == datetime.fromisoformat("2026-04-23T18:05:00")
    assert submitted_job.end_time is None


def test_accounting_disabled_falls_back_to_squeue_pending(submitted_job, caplog):
    """sacct disabled -> squeue PENDING without any WARNING logs."""
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": (0, "PENDING|N/A|N/A", ""),
        }
    )
    with caplog.at_level(logging.WARNING):
        status = submitted_job.update_slurm_status(conn)

    assert status == JobStatus.PENDING
    # No WARNING on the expected accounting-disabled path.
    assert all(r.levelno < logging.WARNING for r in caplog.records), [
        (r.levelname, r.getMessage()) for r in caplog.records
    ]
    # The sacct_unavailable flag is set and persisted.
    assert submitted_job.metadata.get("sacct_unavailable") is True


def test_accounting_disabled_falls_back_to_squeue_running_with_start(submitted_job):
    """squeue reports RUNNING with a start time -> start_time populated."""
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": (0, "RUNNING|2026-04-23T18:05:30|Unknown", ""),
        }
    )
    status = submitted_job.update_slurm_status(conn)
    assert status == JobStatus.RUNNING
    assert submitted_job.start_time == datetime.fromisoformat("2026-04-23T18:05:30")


def test_disk_probe_exit_code_zero_marks_completed(submitted_job):
    """Controller purged the job and exit_code.txt says 0 -> COMPLETED."""
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": SQUEUE_INVALID,
            "stat -c %Y /remote/runs/stubjob/exit_code.txt": (0, "1745431200", ""),
            "stat -c %Y /remote/runs/stubjob/slurm-12345.out": (0, "1745427600", ""),
        },
        files={"/remote/runs/stubjob/exit_code.txt": "0\n"},
    )
    status = submitted_job.update_slurm_status(conn)
    assert status == JobStatus.COMPLETED
    assert submitted_job.end_time == datetime.fromtimestamp(1745431200)
    assert submitted_job.start_time == datetime.fromtimestamp(1745427600)


def test_disk_probe_nonzero_exit_code_marks_failed(submitted_job):
    """exit_code.txt says non-zero -> FAILED."""
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": SQUEUE_INVALID,
            "stat -c %Y ": (0, "1745431200", ""),  # both stat calls -> same mtime
        },
        files={"/remote/runs/stubjob/exit_code.txt": "137\n"},
    )
    status = submitted_job.update_slurm_status(conn)
    assert status == JobStatus.FAILED


def test_disk_probe_regex_fallback_when_no_exit_code_file(submitted_job):
    """No exit_code.txt, but stdout tail has the SLURM template marker."""
    tail = (
        "some earlier log line\n"
        "================================================================\n"
        "Experiment finished with exit code: 137\n"
    )
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": SQUEUE_INVALID,
            "tail -n 50 /remote/runs/stubjob/slurm-12345.out": (0, tail, ""),
            "stat -c %Y /remote/runs/stubjob/slurm-12345.out": (0, "1745431100", ""),
        },
        files={
            # exit_code.txt absent; slurm-*.out present.
            "/remote/runs/stubjob/slurm-12345.out": tail,
        },
    )
    status = submitted_job.update_slurm_status(conn)
    assert status == JobStatus.FAILED
    assert submitted_job.end_time == datetime.fromtimestamp(1745431100)


def test_pre_execution_window_keeps_pending(submitted_job):
    """sacct disabled, squeue gone, nothing on disk -> keep PENDING."""
    conn = StubConnection(
        command_responses={
            "sacct ": SACCT_DISABLED,
            "squeue ": SQUEUE_INVALID,
        },
        files={},  # neither exit_code.txt nor slurm-*.out yet
    )
    original_status = submitted_job.status
    status = submitted_job.update_slurm_status(conn)
    # No probe produced data; current in-memory status is preserved.
    assert status == original_status
    assert status == JobStatus.PENDING


def test_non_accounting_sacct_failure_logs_warning(submitted_job, caplog):
    """sacct failing for unrelated reasons still surfaces as WARNING."""
    conn = StubConnection(
        command_responses={
            "sacct ": (1, "", "sacct: error: Problem talking to the database"),
            "squeue ": (0, "PENDING|N/A|N/A", ""),
        }
    )
    with caplog.at_level(logging.WARNING):
        status = submitted_job.update_slurm_status(conn)

    assert status == JobStatus.PENDING
    # A real sacct breakage still logs a WARNING so ops notice.
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings
    assert "sacct" in warnings[0].getMessage()
    # And we do NOT set sacct_unavailable on generic failures -- only on
    # the explicit "accounting storage is disabled" signature.
    assert not submitted_job.metadata.get("sacct_unavailable")
