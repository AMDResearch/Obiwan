"""Git-based code synchronization for cluster operations."""

import hashlib
import logging
import shlex
from pathlib import Path
from typing import Optional, List
import git
from git import Repo, GitCommandError

from hyperdrive.config import SyncConfig
from hyperdrive.connection import ClusterConnectionProtocol, quote_remote_path

logger = logging.getLogger(__name__)


class GitSync:
    """Handles Git-based synchronization between local and cluster.
    
    Provides methods for committing local changes, pushing to remote,
    and pulling on the cluster.
    """
    
    def __init__(self, repo_path: Path, config: SyncConfig):
        """Initialize Git sync manager.
        
        Args:
            repo_path: Path to local Git repository
            config: Synchronization configuration
        """
        self.repo_path = repo_path
        self.config = config
        
        try:
            self.repo = Repo(repo_path)
        except (git.InvalidGitRepositoryError, git.exc.NoSuchPathError):
            raise ValueError(f"Not a valid Git repository: {repo_path}")
        
        if self.repo.bare:
            raise ValueError(f"Cannot sync bare repository: {repo_path}")
    
    def get_current_branch(self) -> str:
        """Get name of current branch.

        Returns:
            Current branch name
        """
        return self.repo.active_branch.name

    def get_commit_hash(self) -> str:
        """Get current HEAD commit hash (for recording in job metadata without syncing).

        Returns:
            Full commit hash hex string
        """
        return self.repo.head.commit.hexsha

    def has_uncommitted_changes(self) -> bool:
        """Check if repository has uncommitted changes.
        
        Returns:
            True if there are uncommitted changes
        """
        return self.repo.is_dirty() or len(self.repo.untracked_files) > 0
    
    def get_uncommitted_files(self) -> List[str]:
        """Get list of uncommitted files.
        
        Returns:
            List of file paths with changes
        """
        changed_files = [item.a_path for item in self.repo.index.diff(None)]
        changed_files += [item.a_path for item in self.repo.index.diff("HEAD")]
        changed_files += self.repo.untracked_files
        
        return list(set(changed_files))
    
    def ensure_clean_state(self) -> None:
        """Ensure repository is in clean state.
        
        Raises:
            RuntimeError: If there are uncommitted changes and auto_commit is disabled
        """
        if not self.has_uncommitted_changes():
            logger.debug("Repository is clean")
            return
        
        if not self.config.auto_commit:
            uncommitted = self.get_uncommitted_files()
            raise RuntimeError(
                f"Repository has uncommitted changes and auto_commit is disabled.\n"
                f"Uncommitted files:\n" + "\n".join(f"  - {f}" for f in uncommitted)
            )
        
        logger.info("Repository has uncommitted changes, will auto-commit")
    
    def commit_and_push(
        self,
        message: Optional[str] = None,
        branch: Optional[str] = None,
    ) -> str:
        """Commit all changes and push to remote.
        
        Args:
            message: Commit message (auto-generated if not provided)
            branch: Branch to push (uses current branch if not provided)
            
        Returns:
            Commit hash
            
        Raises:
            RuntimeError: If commit or push fails
        """
        if not self.has_uncommitted_changes():
            logger.info("No changes to commit")
            return self.repo.head.commit.hexsha
        
        try:
            # Stage all changes
            logger.info("Staging all changes")
            self.repo.git.add(A=True)
            
            # Generate commit message if not provided
            if message is None:
                uncommitted = self.get_uncommitted_files()
                file_list = ", ".join(uncommitted[:5])
                if len(uncommitted) > 5:
                    file_list += f" and {len(uncommitted) - 5} more"
                
                message = (
                    f"{self.config.commit_message_prefix} Auto-commit before cluster job submission\n\n"
                    f"Modified files: {file_list}"
                )
            else:
                message = f"{self.config.commit_message_prefix} {message}"
            
            # Commit changes
            logger.info(f"Committing changes: {message.split(chr(10))[0]}")
            commit = self.repo.index.commit(message)
            logger.info(f"Created commit: {commit.hexsha[:8]}")
            
            # Push to remote
            if branch is None:
                branch = self.get_current_branch()
            
            logger.info(f"Pushing to origin/{branch}")
            origin = self.repo.remote("origin")
            origin.push(branch)
            logger.info("Push successful")
            
            return commit.hexsha
            
        except GitCommandError as e:
            logger.error(f"Git operation failed: {e}")
            raise RuntimeError(f"Failed to commit and push: {e}")
    
    def pull_on_remote(
        self,
        connection: ClusterConnectionProtocol,
        remote_repo_path: str,
        branch: Optional[str] = None,
    ) -> None:
        """Pull latest changes on remote cluster.
        
        Args:
            connection: Active cluster connection
            remote_repo_path: Path to repository on cluster
            branch: Branch to pull (uses current branch if not provided)
            
        Raises:
            RuntimeError: If pull fails
        """
        if branch is None:
            branch = self.get_current_branch()
        
        logger.info(f"Pulling {branch} on remote cluster")
        
        try:
            # Ensure we're in the repository directory
            commands = [
                f"cd {quote_remote_path(remote_repo_path)}",
                "git fetch origin",
                f"git checkout {shlex.quote(branch)}",
                f"git pull origin {shlex.quote(branch)}",
            ]
            
            for cmd in commands:
                exit_code, stdout, stderr = connection.execute_command(
                    cmd,
                    workdir=remote_repo_path,
                )
                
                if exit_code != 0:
                    raise RuntimeError(f"Command failed: {cmd}\nError: {stderr}")
                
                if stdout:
                    logger.debug(f"Output: {stdout}")
            
            logger.info("Successfully pulled latest changes on remote")
            
        except Exception as e:
            logger.error(f"Failed to pull on remote: {e}")
            raise RuntimeError(f"Failed to pull on remote: {e}")
    
    def get_requirements_hash(self) -> str:
        """Compute combined hash of the configured requirements files.

        Hashes each path listed in ``sync.requirements_files`` (resolved
        relative to the repo root) in order, so a change to any dependency
        manifest triggers a venv rebuild on the cluster.

        Returns:
            Hex digest of combined hash
        """
        hasher = hashlib.sha256()

        for rel_path in self.config.requirements_files:
            req_file = self.repo_path / rel_path
            if req_file.exists():
                with open(req_file, "rb") as f:
                    hasher.update(f.read())
            else:
                logger.warning(f"Requirements file not found: {req_file}")

        return hasher.hexdigest()
    
    def check_venv_needs_update(
        self,
        connection: ClusterConnectionProtocol,
        remote_repo_path: str,
    ) -> bool:
        """Check if venv needs to be created or updated.
        
        Args:
            connection: Active cluster connection
            remote_repo_path: Path to repository on cluster
            
        Returns:
            True if venv needs update (missing or requirements changed)
        """
        # Check if venv exists
        venv_activate = f"{remote_repo_path}/venv/bin/activate"
        if not connection.file_exists(venv_activate):
            logger.info("Virtual environment not found on cluster")
            return True
        
        # Check if requirements hash changed
        current_hash = self.get_requirements_hash()
        hash_file = f"{remote_repo_path}/.hyperdrive_requirements_hash"
        
        # Try to read stored hash
        exit_code, stored_hash, _ = connection.execute_command(
            f"cat {quote_remote_path(hash_file)}",
            workdir=remote_repo_path,
        )
        
        if exit_code != 0:
            logger.info("No stored requirements hash found")
            return True
        
        stored_hash = stored_hash.strip()
        if current_hash != stored_hash:
            logger.info(f"Requirements changed (hash: {current_hash[:8]}... != {stored_hash[:8]}...)")
            return True
        
        logger.debug("Virtual environment is up to date")
        return False
    
    def setup_venv(
        self,
        connection: ClusterConnectionProtocol,
        remote_repo_path: str,
    ) -> None:
        """Setup or update virtual environment on cluster.

        Runs the configured ``sync.venv_setup_command`` (default ``make venv``)
        on the login node and stores the requirements hash.

        Args:
            connection: Active cluster connection
            remote_repo_path: Path to repository on cluster
            
        Raises:
            RuntimeError: If venv setup fails
        """
        venv_command = self.config.venv_setup_command
        logger.info("Setting up virtual environment on cluster (this may take 5-10 minutes)...")
        logger.info(f"Running: {venv_command}")
        
        try:
            # Run the configured venv setup command on login node
            exit_code, stdout, stderr = connection.execute_command(
                venv_command,
                workdir=remote_repo_path,
            )
            
            # Stream output to user
            if stdout:
                for line in stdout.split('\n'):
                    if line.strip():
                        logger.info(f"  {line}")
            
            if exit_code != 0:
                logger.error("Failed to setup virtual environment")
                if stderr:
                    logger.error(f"Error output:\n{stderr}")
                raise RuntimeError(f"'{venv_command}' failed with exit code {exit_code}")
            
            # Store requirements hash
            current_hash = self.get_requirements_hash()
            hash_file = f"{remote_repo_path}/.hyperdrive_requirements_hash"
            
            connection.write_file(hash_file, current_hash)
            logger.info(f"Stored requirements hash: {current_hash[:8]}...")
            logger.info("Virtual environment setup complete")
            
        except Exception as e:
            logger.error(f"Failed to setup venv: {e}")
            raise RuntimeError(f"Failed to setup virtual environment: {e}")
    
    def sync_to_cluster(
        self,
        connection: ClusterConnectionProtocol,
        remote_repo_path: str,
        commit_message: Optional[str] = None,
        branch: Optional[str] = None,
    ) -> str:
        """Complete sync workflow: commit, push, pull on remote, and update venv.
        
        Args:
            connection: Active cluster connection
            remote_repo_path: Path to repository on cluster
            commit_message: Optional commit message
            branch: Branch to sync (from ``cluster.remote_branch``). Falls back
                to the checked-out branch; if the requested branch differs from
                the checked-out one, the checked-out branch is used (we can only
                push the branch that actually holds the new commit) and a
                warning is logged.
            
        Returns:
            Commit hash
        """
        # Ensure clean state or auto-commit
        self.ensure_clean_state()

        current = self.get_current_branch()
        if branch and branch != current:
            logger.warning(
                "Configured remote_branch=%r differs from the checked-out "
                "branch %r; syncing %r instead.",
                branch,
                current,
                current,
            )
        branch = current

        # Commit and push local changes on the active branch
        commit_hash = self.commit_and_push(message=commit_message, branch=branch)

        # Pull the same branch on the remote cluster
        self.pull_on_remote(connection, remote_repo_path, branch=branch)
        
        # Check and update venv if needed
        if self.config.auto_update_venv:
            if self.check_venv_needs_update(connection, remote_repo_path):
                self.setup_venv(connection, remote_repo_path)
            else:
                logger.info("Virtual environment is up to date, skipping setup")
        else:
            logger.debug("auto_update_venv is disabled, skipping venv check")
        
        return commit_hash
    
    def get_remote_url(self, remote: str = "origin") -> str:
        """Get URL of remote repository.
        
        Args:
            remote: Remote name (default: "origin")
            
        Returns:
            Remote URL
        """
        return self.repo.remote(remote).url
    
    def get_commit_info(self, commit_hash: Optional[str] = None) -> dict:
        """Get information about a commit.
        
        Args:
            commit_hash: Commit hash (uses HEAD if not provided)
            
        Returns:
            Dictionary with commit information
        """
        if commit_hash:
            commit = self.repo.commit(commit_hash)
        else:
            commit = self.repo.head.commit
        
        return {
            "hash": commit.hexsha,
            "short_hash": commit.hexsha[:8],
            "author": str(commit.author),
            "date": commit.committed_datetime.isoformat(),
            "message": commit.message.strip(),
        }
