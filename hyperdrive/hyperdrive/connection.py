"""Connection management for cluster operations (SSH and local/direct)."""

import logging
import os
import shlex
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union
import paramiko
from scp import SCPClient

from hyperdrive.config import ClusterConnectionConfig

logger = logging.getLogger(__name__)

# Default OpenSSH client config consulted in ssh mode (overridable per-instance
# via ``ClusterConnection.ssh_config_path`` for tests / non-standard locations).
DEFAULT_SSH_CONFIG_PATH = Path("~/.ssh/config").expanduser()

# OpenSSH's defaults when ~/.ssh/config names no known_hosts files for a host.
DEFAULT_USER_KNOWN_HOSTS = ("~/.ssh/known_hosts", "~/.ssh/known_hosts2")
DEFAULT_GLOBAL_KNOWN_HOSTS = ("/etc/ssh/ssh_known_hosts", "/etc/ssh/ssh_known_hosts2")


class _RejectUnknownHost(paramiko.MissingHostKeyPolicy):
    """Refuse a server whose host key is not in any known_hosts file."""

    def __init__(self, alias: str):
        self.alias = alias

    def missing_host_key(self, client, hostname, key):
        raise paramiko.SSHException(
            f"host key for {hostname} is not known; run `ssh {self.alias}` once to "
            "verify and record it, or set StrictHostKeyChecking in ~/.ssh/config"
        )


class _RecordNewHost(paramiko.MissingHostKeyPolicy):
    """``StrictHostKeyChecking accept-new`` or ``no``: record an unknown host's key.

    OpenSSH also records new keys under ``no``; unlike OpenSSH, a key that
    differs from a recorded one stays fatal here, because paramiko raises
    ``BadHostKeyException`` before it consults this policy.
    """

    def __init__(self, known_hosts: Path, hash_names: bool):
        self.known_hosts = known_hosts
        self.hash_names = hash_names

    def missing_host_key(self, client, hostname, key):
        client.get_host_keys().add(hostname, key.get_name(), key)
        name = paramiko.HostKeys.hash_host(hostname) if self.hash_names else hostname
        self.known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        needs_newline = (
            self.known_hosts.is_file()
            and self.known_hosts.stat().st_size > 0
            and not self.known_hosts.read_bytes().endswith(b"\n")
        )
        with self.known_hosts.open("a", encoding="utf-8") as fh:
            fh.write(("\n" if needs_newline else "") + f"{name} {key.get_name()} {key.get_base64()}\n")
        logger.warning(
            "Permanently added %s (%s) to %s", hostname, key.get_name(), self.known_hosts
        )


def _known_hosts_paths(value: Any, defaults: Tuple[str, ...]) -> List[Path]:
    """Split an ssh_config known-hosts value: whitespace-separated, quotable."""
    if not value:
        parts = list(defaults)
    elif isinstance(value, (list, tuple)):
        parts = [p for v in value for p in shlex.split(str(v))]
    else:
        parts = shlex.split(str(value))
    return [Path(p).expanduser() for p in parts]


def _apply_host_key_policy(
    client: paramiko.SSHClient, ssh_cfg: Dict[str, Any], alias: str
) -> None:
    """Verify server host keys for *alias* the way OpenSSH would.

    Loads the known_hosts files ``~/.ssh/config`` names for the host, or
    OpenSSH's defaults, then lets ``StrictHostKeyChecking`` decide what happens
    to a server with no recorded key: unset, ``yes`` and ``ask`` refuse it
    (there is no terminal to ask on), while ``accept-new`` and ``no`` record it.
    """
    user_files = _known_hosts_paths(ssh_cfg.get("userknownhostsfile"), DEFAULT_USER_KNOWN_HOSTS)
    global_files = _known_hosts_paths(
        ssh_cfg.get("globalknownhostsfile"), DEFAULT_GLOBAL_KNOWN_HOSTS
    )
    for path in global_files + user_files:
        if not path.is_file():
            continue
        try:
            client.load_system_host_keys(str(path))
        except OSError as e:
            logger.debug("Could not read known_hosts file %s: %s", path, e)

    mode = str(ssh_cfg.get("stricthostkeychecking") or "yes").strip().lower()
    if mode in ("accept-new", "no", "off"):
        hashed = str(ssh_cfg.get("hashknownhosts") or "").strip().lower() == "yes"
        client.set_missing_host_key_policy(_RecordNewHost(user_files[0], hashed))
    else:
        client.set_missing_host_key_policy(_RejectUnknownHost(alias))


_HOME_PREFIXES = ("~", "$HOME", "${HOME}")


def _split_home_prefix(path: str) -> Tuple[Optional[str], str]:
    """Split a leading ``~``, ``$HOME`` or ``${HOME}`` (alone or before ``/``) off *path*."""
    for prefix in _HOME_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return prefix, path[len(prefix):]
    return None, path


def is_home_relative(path: Optional[str]) -> bool:
    """True when *path* starts with the remote home: ``~``, ``$HOME`` or ``${HOME}``."""
    return bool(path) and _split_home_prefix(path)[0] is not None


def expand_remote_home(path: str, home: str) -> str:
    """Replace a leading ``~``, ``$HOME`` or ``${HOME}`` in *path* with *home*."""
    prefix, rest = _split_home_prefix(path)
    if prefix is None:
        return path
    return home.rstrip("/") + rest if rest else home


def quote_remote_path(path: Union[str, Path]) -> str:
    """Shell-quote *path* for a command, leaving a leading home prefix expandable.

    Job records written before ``base_dir`` resolution can still hold
    ``~/...`` or ``$HOME/...`` paths, and the shell expands neither once quoted.
    """
    path = str(path)
    prefix, rest = _split_home_prefix(path)
    if prefix is None:
        return shlex.quote(path)
    head = "~" if prefix == "~" else f'"{prefix}"'
    tail = rest[1:]
    if not rest:
        return head
    return f"{head}/{shlex.quote(tail)}" if tail else f"{head}/"


class ClusterConnectionProtocol(Protocol):
    """Protocol for cluster connections (SSH or local direct).

    Both ClusterConnection (SSH) and LocalConnection (direct/subprocess)
    implement this interface so manager, job, and monitor can use either.
    """

    def connect(self) -> None:
        """Establish connection (no-op for local)."""
        ...

    def disconnect(self) -> None:
        """Close connection (no-op for local)."""
        ...

    def execute_command(
        self,
        command: str,
        workdir: Optional[str] = None,
        timeout: int = 300,
    ) -> Tuple[int, str, str]:
        """Execute command; returns (exit_code, stdout, stderr)."""
        ...

    def home_directory(self) -> str:
        """Home directory of the user the commands run as."""
        ...

    def file_exists(self, remote_path: str) -> bool:
        """Check if file or directory exists."""
        ...

    def create_directory(self, remote_path: str) -> None:
        """Create directory (and parents)."""
        ...

    def read_file(self, remote_path: str) -> str:
        """Read file content as string."""
        ...

    def write_file(self, remote_path: str, content: str) -> None:
        """Write content to file."""
        ...

    def download_file(
        self,
        remote_path: str,
        local_path: Union[str, Path],
        recursive: bool = False,
    ) -> None:
        """Download file or directory from cluster (or copy locally)."""
        ...

    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_path: str,
        recursive: bool = False,
    ) -> None:
        """Upload file or directory to cluster (no-op for local)."""
        ...

    def __enter__(self) -> "ClusterConnectionProtocol":
        """Context manager entry."""
        ...

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit."""
        ...


class ClusterConnection:
    """Manages SSH connection to cluster head node.
    
    Provides methods for executing commands, transferring files,
    and managing the connection lifecycle.
    """
    
    def __init__(self, config: ClusterConnectionConfig):
        """Initialize cluster connection.
        
        Args:
            config: Cluster connection configuration
        """
        self.config = config
        self.client: Optional[paramiko.SSHClient] = None
        self._connected = False
        # SSH clients opened for ProxyJump hops; kept alive for the lifetime of
        # the connection so the forwarded channel stays open, closed on disconnect.
        self._jump_clients: List[paramiko.SSHClient] = []
        # Overridable OpenSSH config path (tests point this at a temp file).
        self.ssh_config_path: Optional[Path] = None

    # ------------------------------------------------------------------ #
    # SSH-config resolution
    # ------------------------------------------------------------------ #

    def _lookup_ssh_config(self, host: str) -> Dict[str, Any]:
        """Return the ``~/.ssh/config`` lookup for *host* (empty if unavailable).

        Uses ``paramiko.SSHConfig``; missing file or parse errors degrade to an
        empty mapping so resolution simply falls back to the explicit YAML/
        built-in values.
        """
        path = Path(self.ssh_config_path) if self.ssh_config_path else DEFAULT_SSH_CONFIG_PATH
        try:
            if not path.is_file():
                return {}
            ssh_cfg = paramiko.SSHConfig.from_path(str(path))
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Could not parse ssh config %s: %s", path, e)
            return {}
        return dict(ssh_cfg.lookup(host))

    def _cluster_ssh_config(self) -> Dict[str, Any]:
        """``~/.ssh/config`` settings for this cluster's host, when consulted."""
        cfg = self.config
        if cfg.mode == "ssh" and cfg.use_ssh_config and cfg.hostname:
            return self._lookup_ssh_config(cfg.hostname)
        return {}

    def _resolve_ssh_params(self) -> Dict[str, Any]:
        """Compute ``paramiko.SSHClient.connect`` kwargs for this cluster.

        Precedence: explicit YAML value > ``~/.ssh/config`` value > built-in
        default. ``hostname`` is always resolved through ssh-config when
        enabled (the YAML ``hostname`` is treated as the lookup alias), so a
        cluster YAML can reference a bare Host alias and inherit its real
        HostName / User / Port / IdentityFile / ProxyJump.
        """
        cfg = self.config
        default_user = os.environ.get("USER", "")

        ssh_cfg = self._cluster_ssh_config()

        params: Dict[str, Any] = {}

        # hostname: prefer the ssh-config-resolved real host (falls back to the
        # alias itself when there is no matching Host block).
        params["hostname"] = ssh_cfg.get("hostname") or cfg.hostname

        # username: explicit YAML wins (i.e. differs from the $USER default),
        # else ssh-config User, else the default.
        if cfg.username and cfg.username != default_user:
            params["username"] = cfg.username
        elif ssh_cfg.get("user"):
            params["username"] = ssh_cfg["user"]
        else:
            params["username"] = cfg.username or default_user

        # port: explicit non-default YAML wins, else ssh-config Port, else 22.
        if cfg.port and cfg.port != 22:
            params["port"] = cfg.port
        elif ssh_cfg.get("port"):
            params["port"] = int(ssh_cfg["port"])
        else:
            params["port"] = cfg.port or 22

        # auth: explicit key_file > ssh-config IdentityFile > password > agent.
        key_files: Optional[List[str]] = None
        if cfg.key_file:
            key_files = [str(Path(cfg.key_file).expanduser())]
        elif ssh_cfg.get("identityfile"):
            key_files = [str(Path(p).expanduser()) for p in ssh_cfg["identityfile"]]

        if key_files:
            params["key_filename"] = key_files
            # Honor `IdentitiesOnly yes` so paramiko does not offer other keys.
            if str(ssh_cfg.get("identitiesonly", "")).lower() in ("yes", "true"):
                params["look_for_keys"] = False
                params["allow_agent"] = False
        elif cfg.password:
            params["password"] = cfg.password
        else:
            params["look_for_keys"] = True

        # ProxyJump / ProxyCommand -> paramiko sock (dest is the resolved host).
        sock = self._build_proxy_sock(ssh_cfg, params["hostname"], params["port"])
        if sock is not None:
            params["sock"] = sock

        return params

    def _build_proxy_sock(
        self, ssh_cfg: Dict[str, Any], dest_host: str, dest_port: int
    ):
        """Build a paramiko ``sock`` for ProxyJump/ProxyCommand, or ``None``.

        Explicit ``cluster.proxy_jump`` wins over ssh-config ``ProxyJump``,
        which wins over ``ProxyCommand``.
        """
        proxy_jump = self.config.proxy_jump or ssh_cfg.get("proxyjump")
        if proxy_jump:
            return self._open_jump_channel(proxy_jump, dest_host, dest_port)
        proxy_command = ssh_cfg.get("proxycommand")
        if proxy_command:
            logger.info("Using ProxyCommand for %s", dest_host)
            return paramiko.ProxyCommand(proxy_command)
        return None

    def _open_jump_channel(self, jump_spec: str, dest_host: str, dest_port: int):
        """Open a direct-tcpip channel to (dest_host, dest_port) via a jump host.

        Supports a single hop (the first entry of a comma-separated ProxyJump
        chain). The jump host spec (``[user@]host[:port]``) is itself resolved
        through ``~/.ssh/config`` so a bare alias works.
        """
        first = jump_spec.split(",")[0].strip()
        if len(jump_spec.split(",")) > 1:
            logger.warning(
                "Multi-hop ProxyJump %r not fully supported; using first hop %r",
                jump_spec,
                first,
            )

        j_user: Optional[str] = None
        j_host = first
        j_port = 22
        if "@" in j_host:
            j_user, j_host = j_host.split("@", 1)
        if ":" in j_host:
            j_host, p = j_host.rsplit(":", 1)
            try:
                j_port = int(p)
            except ValueError:
                pass

        jcfg = self._lookup_ssh_config(j_host) if self.config.use_ssh_config else {}
        real_j_host = jcfg.get("hostname") or j_host
        j_user = j_user or jcfg.get("user") or self.config.username or os.environ.get("USER", "")
        if "port" not in jump_spec and jcfg.get("port"):
            j_port = int(jcfg["port"])
        j_keys = [str(Path(p).expanduser()) for p in jcfg.get("identityfile", [])] or None

        logger.info("Opening ProxyJump channel via %s@%s:%s", j_user, real_j_host, j_port)
        jump = paramiko.SSHClient()
        _apply_host_key_policy(jump, jcfg, j_host)
        jkw: Dict[str, Any] = {"hostname": real_j_host, "port": j_port, "username": j_user, "timeout": 30}
        if j_keys:
            jkw["key_filename"] = j_keys
        else:
            jkw["look_for_keys"] = True
        jump.connect(**jkw)
        self._jump_clients.append(jump)

        transport = jump.get_transport()
        return transport.open_channel("direct-tcpip", (dest_host, int(dest_port)), ("", 0))

    def connect(self) -> None:
        """Establish SSH connection to cluster.
        
        Raises:
            ConnectionError: If connection fails
        """
        if self._connected:
            logger.debug("Already connected to cluster")
            return
        
        try:
            self.client = paramiko.SSHClient()
            _apply_host_key_policy(self.client, self._cluster_ssh_config(), self.config.hostname or "")

            connect_kwargs = self._resolve_ssh_params()

            logger.info(
                "Connecting to %s@%s:%s",
                connect_kwargs.get("username"),
                connect_kwargs.get("hostname"),
                connect_kwargs.get("port"),
            )
            self.client.connect(**connect_kwargs, timeout=30)
            
            self._connected = True
            logger.info("Successfully connected to cluster")
            
        except Exception as e:
            logger.error(f"Failed to connect to cluster: {e}")
            self._close_jump_clients()
            raise ConnectionError(f"Failed to connect to cluster: {e}")
    
    def _close_jump_clients(self) -> None:
        """Close any ProxyJump SSH clients opened for this connection."""
        for jc in self._jump_clients:
            try:
                jc.close()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
        self._jump_clients = []

    def disconnect(self) -> None:
        """Close SSH connection."""
        if self.client:
            self.client.close()
            self._connected = False
            logger.info("Disconnected from cluster")
        self._close_jump_clients()
    
    def execute_command(
        self,
        command: str,
        workdir: Optional[str] = None,
        timeout: int = 300,
    ) -> Tuple[int, str, str]:
        """Execute command on cluster.
        
        Args:
            command: Command to execute
            workdir: Working directory for command execution
            timeout: Command timeout in seconds
            
        Returns:
            Tuple of (exit_code, stdout, stderr)
            
        Raises:
            ConnectionError: If not connected
            TimeoutError: If command times out
        """
        if not self._connected:
            raise ConnectionError("Not connected to cluster. Call connect() first.")
        
        try:
            # Change to working directory if specified
            if workdir:
                command = f"cd {quote_remote_path(workdir)} && {command}"
            
            logger.debug(f"Executing command: {command}")
            stdin, stdout, stderr = self.client.exec_command(command, timeout=timeout)
            
            # Wait for command to complete
            exit_code = stdout.channel.recv_exit_status()
            
            # Read output
            stdout_str = stdout.read().decode("utf-8")
            stderr_str = stderr.read().decode("utf-8")
            
            logger.debug(f"Command exit code: {exit_code}")
            
            return exit_code, stdout_str, stderr_str
            
        except paramiko.SSHException as e:
            logger.error(f"SSH error executing command: {e}")
            raise
        except Exception as e:
            logger.error(f"Error executing command: {e}")
            raise

    def home_directory(self) -> str:
        """The remote user's home directory, as the remote shell reports it."""
        exit_code, stdout, stderr = self.execute_command('printf %s "$HOME"')
        home = stdout.strip()
        if exit_code != 0 or not home.startswith("/"):
            raise RuntimeError(
                f"could not determine the remote home directory: {(stderr or stdout).strip()}"
            )
        return home
    
    def file_exists(self, remote_path: str) -> bool:
        """Check if file or directory exists on cluster.
        
        Args:
            remote_path: Path to check on cluster
            
        Returns:
            True if file/directory exists, False otherwise
        """
        exit_code, _, _ = self.execute_command(f"test -e {quote_remote_path(remote_path)}")
        return exit_code == 0
    
    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_path: str,
        recursive: bool = False,
    ) -> None:
        """Upload file or directory to cluster.
        
        Args:
            local_path: Local file or directory path
            remote_path: Remote destination path
            recursive: Whether to upload directories recursively
            
        Raises:
            FileNotFoundError: If local file doesn't exist
            ConnectionError: If not connected
        """
        if not self._connected:
            raise ConnectionError("Not connected to cluster. Call connect() first.")
        
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Local path not found: {local_path}")
        
        try:
            logger.info(f"Uploading {local_path} to {remote_path}")
            
            with SCPClient(self.client.get_transport()) as scp:
                scp.put(
                    str(local_path),
                    remote_path=remote_path,
                    recursive=recursive,
                )
            
            logger.info("Upload complete")
            
        except Exception as e:
            logger.error(f"Failed to upload file: {e}")
            raise
    
    def download_file(
        self,
        remote_path: str,
        local_path: Union[str, Path],
        recursive: bool = False,
    ) -> None:
        """Download file or directory from cluster.
        
        Args:
            remote_path: Remote file or directory path
            local_path: Local destination path
            recursive: Whether to download directories recursively
            
        Raises:
            FileNotFoundError: If remote file doesn't exist
            ConnectionError: If not connected
        """
        if not self._connected:
            raise ConnectionError("Not connected to cluster. Call connect() first.")
        
        if not self.file_exists(remote_path):
            raise FileNotFoundError(f"Remote path not found: {remote_path}")
        
        try:
            local_path = Path(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Downloading {remote_path} to {local_path}")
            
            with SCPClient(self.client.get_transport()) as scp:
                scp.get(
                    remote_path=remote_path,
                    local_path=str(local_path),
                    recursive=recursive,
                )
            
            logger.info("Download complete")
            
        except Exception as e:
            logger.error(f"Failed to download file: {e}")
            raise
    
    def create_directory(self, remote_path: str) -> None:
        """Create directory on cluster.
        
        Args:
            remote_path: Path to directory to create
        """
        logger.debug(f"Creating directory: {remote_path}")
        self.execute_command(f"mkdir -p {quote_remote_path(remote_path)}")
    
    def read_file(self, remote_path: str) -> str:
        """Read file content from cluster.
        
        Args:
            remote_path: Path to file on cluster
            
        Returns:
            File content as string
        """
        exit_code, stdout, stderr = self.execute_command(f"cat {quote_remote_path(remote_path)}")
        
        if exit_code != 0:
            raise FileNotFoundError(f"Failed to read file {remote_path}: {stderr}")
        
        return stdout
    
    def write_file(self, remote_path: str, content: str) -> None:
        """Write content to file on cluster.
        
        Args:
            remote_path: Path to file on cluster
            content: Content to write
        """
        # Create parent directory
        parent_dir = str(Path(remote_path).parent)
        self.create_directory(parent_dir)
        
        # A fresh delimiter per call, so no line of the content can end the
        # heredoc early and have the rest run as shell commands.
        delimiter = f"HYPERDRIVE_EOF_{uuid.uuid4().hex}"
        command = (
            f"cat > {quote_remote_path(remote_path)} << '{delimiter}'\n{content}\n{delimiter}"
        )
        exit_code, stdout, stderr = self.execute_command(command)
        
        if exit_code != 0:
            raise IOError(f"Failed to write file {remote_path}: {stderr}")
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
    
    def __del__(self):
        """Cleanup on deletion."""
        if self._connected:
            self.disconnect()


class LocalConnection:
    """Local/direct connection: run commands via subprocess, use local filesystem.

    For use when already on the HPC headnode; no SSH. Paths are interpreted
    as local. SLURM commands (sbatch, squeue, sacct, scancel) run in subprocess.
    """

    def __init__(self, base_dir: Union[str, Path]):
        """Initialize local connection.

        Args:
            base_dir: Repository root on shared filesystem (same path visible
                from headnode and compute nodes).
        """
        self._base_dir = Path(base_dir).resolve()
        self._connected = False

    def connect(self) -> None:
        """No-op for local connection."""
        self._connected = True
        logger.debug("Local connection ready")

    def disconnect(self) -> None:
        """No-op for local connection."""
        self._connected = False

    def execute_command(
        self,
        command: str,
        workdir: Optional[str] = None,
        timeout: int = 300,
    ) -> Tuple[int, str, str]:
        """Execute command in subprocess; workdir defaults to base_dir."""
        cwd = Path(workdir).resolve() if workdir else self._base_dir
        if not cwd.exists():
            raise FileNotFoundError(f"Work directory does not exist: {cwd}")
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.returncode, result.stdout or "", result.stderr or ""
        except subprocess.TimeoutExpired as e:
            logger.error(f"Command timed out after {timeout}s: {e}")
            raise

    def home_directory(self) -> str:
        """Home directory of the local user."""
        return str(Path.home())

    def file_exists(self, remote_path: str) -> bool:
        """Check if file or directory exists (local path)."""
        p = Path(remote_path)
        if not p.is_absolute():
            p = self._base_dir / p
        return p.exists()

    def create_directory(self, remote_path: str) -> None:
        """Create directory locally (and parents)."""
        p = Path(remote_path)
        if not p.is_absolute():
            p = self._base_dir / p
        p.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created directory: {p}")

    def read_file(self, remote_path: str) -> str:
        """Read file content from local path."""
        p = Path(remote_path)
        if not p.is_absolute():
            p = self._base_dir / p
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        return p.read_text(encoding="utf-8")

    def write_file(self, remote_path: str, content: str) -> None:
        """Write content to local file."""
        p = Path(remote_path)
        if not p.is_absolute():
            p = self._base_dir / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        logger.debug(f"Wrote file: {p}")

    def download_file(
        self,
        remote_path: str,
        local_path: Union[str, Path],
        recursive: bool = False,
    ) -> None:
        """Copy from local path to local path (same filesystem in direct mode)."""
        src = Path(remote_path)
        if not src.is_absolute():
            src = self._base_dir / src
        if not src.exists():
            raise FileNotFoundError(f"Remote path not found: {src}")
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        logger.debug(f"Copied {src} to {dst}")

    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_path: str,
        recursive: bool = False,
    ) -> None:
        """No-op for local mode (code already on same filesystem)."""
        logger.debug("upload_file no-op in local mode")

    def __enter__(self) -> "LocalConnection":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.disconnect()
