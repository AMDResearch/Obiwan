# Hyperdrive Troubleshooting Guide

Common issues and solutions for Hyperdrive cluster management.

## Connection Issues

### Cannot Connect to Cluster

**Symptoms:**
```
Error loading configuration: Failed to connect to cluster: [Errno -2] Name or service not known
```

**Solutions:**

1. **Check hostname:**
   ```bash
   ping login.cluster.edu
   ```

2. **Verify SSH access:**
   ```bash
   ssh username@login.cluster.edu
   ```

3. **Check configuration:**
   ```yaml
   cluster:
     hostname: "login.cluster.edu"  # Correct hostname?
     username: "your_username"      # Correct username?
     port: 22                        # Correct SSH port?
   ```

### Host Key Not Known

**Symptoms:**
```
Failed to connect to cluster: host key for login.cluster.edu is not known; run `ssh mycluster` once to verify and record it, or set StrictHostKeyChecking in ~/.ssh/config
```

Hyperdrive checks every server's host key against your known_hosts files and,
like `ssh` without a terminal, refuses a server it has never seen.

**Solutions:**

1. **Record the key once, interactively:**
   ```bash
   ssh mycluster    # compare the fingerprint with the one your site publishes
   ```

2. **Trust new hosts automatically** (for example short-lived cloud nodes) in
   `~/.ssh/config`:
   ```
   Host mycluster
       StrictHostKeyChecking accept-new
   ```
   A key that later changes is still refused.

### SSH Authentication Failed

**Symptoms:**
```
Failed to connect to cluster: Authentication failed
```

**Solutions:**

1. **Use SSH keys (recommended):**
   ```bash
   # Generate SSH key if you don't have one
   ssh-keygen -t rsa -b 4096
   
   # Copy key to cluster
   ssh-copy-id username@login.cluster.edu
   ```

2. **Specify key file in config:**
   ```yaml
   cluster:
     key_file: "~/.ssh/id_rsa_cluster"
   ```

3. **Check key permissions:**
   ```bash
   chmod 600 ~/.ssh/id_rsa_cluster
   chmod 700 ~/.ssh
   ```

### SSH Timeout

**Symptoms:**
```
Failed to connect to cluster: timed out
```

**Solutions:**

1. **Check network connectivity:**
   ```bash
   ping login.cluster.edu
   ```

2. **Verify you're on correct network** (some clusters require VPN)

3. **Increase timeout** (not currently configurable, will be added)

## Job Submission Issues

### Git Sync Fails

**Symptoms:**
```
Failed to commit and push: fatal: not a git repository
```

**Solutions:**

1. **Ensure you're in a Git repository:**
   ```bash
   git status
   ```

2. **Initialize Git if needed:**
   ```bash
   git init
   git remote add origin <repository-url>
   ```

3. **Check remote configuration:**
   ```bash
   git remote -v
   ```

### Uncommitted Changes Error

**Symptoms:**
```
Repository has uncommitted changes and auto_commit is disabled
```

**Solutions:**

1. **Enable auto-commit:**
   ```yaml
   sync:
     auto_commit: true
   ```

2. **Or commit manually:**
   ```bash
   git add .
   git commit -m "Your commit message"
   git push
   ```

### SLURM Job Submission Fails

**Symptoms:**
```
Failed to submit job: sbatch: error: Batch job submission failed: Invalid partition name
```

**Solutions:**

1. **Check available partitions:**
   ```bash
   # On cluster
   sinfo -o "%P %a %l"
   ```

2. **Update configuration:**
   ```yaml
   slurm:
     partition: "gpu"  # Use correct partition name
   ```

3. **Check SLURM account:**
   ```bash
   # On cluster
   sacctmgr show user $USER
   ```

### Invalid Configuration

**Symptoms:**
```
Failed to submit job: ValueError: hostname is required
```

**Solutions:**

1. **Validate configuration:**
   ```bash
   hyperdrive --config my_cluster config
   ```

2. **Check required fields:**
   ```yaml
   cluster:
     hostname: "cluster.edu"  # REQUIRED
     username: "your_user"     # REQUIRED
   ```

## Job Monitoring Issues

### Cannot Find Job

**Symptoms:**
```
Job training_20260120_143022_a1b2c3d4 not found
```

**Solutions:**

1. **List all jobs:**
   ```bash
   hyperdrive list
   ```

2. **Check job database:**
   ```bash
   ls ~/.hyperdrive/jobs.db
   ```

3. **Job ID might be incorrect** - verify from submission output

### SLURM Status Query Fails

Hyperdrive polls SLURM using a three-tier fallback:

1. `sacct -j <id>` — authoritative when the cluster runs `slurmdbd`
   (accounting enabled).
2. `squeue -j <id>` — covers pending/running when `sacct` is
   unavailable.
3. Disk probe in the run directory: prefers `exit_code.txt` (written
   by the SLURM template after the user command returns), else
   regexes the tail of `slurm-<id>.out` for
   `Experiment finished with exit code: N`.

You should not normally see "Failed to query SLURM status" any more;
that message only appears for unexpected failures (the expected
"accounting storage is disabled" case is logged at `debug` and
annotated in `hyperdrive status`).

#### Case A: "Slurm accounting storage is disabled"

**Symptoms:**
```
hyperdrive status <run-id>
  Job Status: PENDING
  ...
  SLURM accounting disabled on this cluster; using squeue + disk probes.
```

Nothing is broken. The cluster's `slurmctld` runs without `slurmdbd`,
so `sacct` isn't queryable. Hyperdrive falls back to `squeue` and the
run directory automatically. Start/end timestamps are filled from
file mtimes rather than SLURM-reported values.

#### Case B: Real `sacct` failure (accounting expected)

**Symptoms:**
```
WARNING  Failed to query SLURM via sacct: sacct: error: Problem talking to the database
```

**Solutions:**

1. **Wait a few minutes** - SLURM database might be temporarily unavailable.
2. **Check SLURM on cluster:**
   ```bash
   # On cluster
   sacct -j YOUR_SLURM_ID
   ```
3. **Contact cluster administrator** if problem persists. Hyperdrive
   will still make progress via `squeue` and disk probes while this is
   unresolved, but completed-long-ago jobs won't be observable.

### Job Shows Unknown Status

**Symptoms:**
Job status shows as `UNKNOWN` in list

**Solutions:**

1. **Update status:**
   ```bash
   hyperdrive status JOB_ID
   ```

2. **Check on cluster:**
   ```bash
   # On cluster
   squeue -u $USER
   sacct -j SLURM_ID
   ```

## Results Fetching Issues

### Download Fails

**Symptoms:**
```
Failed to download checkpoints/: [Errno 2] No such file or directory
```

**Solutions:**

1. **Check if files exist on cluster:**
   ```bash
   # On cluster
   ls <repo-root>/runs/RUN_ID/output/
   ```

2. **Job might not have created expected files** - check job logs:
   ```bash
   hyperdrive logs JOB_ID
   ```

3. **Adjust fetch patterns:**
   ```yaml
   results:
     fetch_patterns:
       - "checkpoints/"  # Directory exists?
       - "logs/"
   ```

### Partial Download

**Symptoms:**
Only some files downloaded, others missing

**Solutions:**

1. **Check fetch patterns:**
   ```yaml
   results:
     fetch_patterns:
       - "checkpoints/**"  # Recursive
       - "logs/**"         # Recursive
       - "*.log"          # Only in job directory
   ```

2. **Check remote directory:**
   ```bash
   # On cluster
   find <repo-root>/runs/RUN_ID -type f
   ```

3. **Fetch manually:**
   ```bash
   scp -r user@cluster:<repo-root>/runs/RUN_ID/output/ ./
   ```

## Performance Issues

### Slow Job Submission

**Symptoms:**
Job submission takes several minutes

**Solutions:**

1. **Large repository:**
   - Add more patterns to `exclude_patterns`
   - Use `.gitignore` to exclude unnecessary files

2. **Many uncommitted files:**
   - Commit or clean up before submission
   - Remove generated files

3. **Slow network:**
   - Use local network or VPN for better connection

### Slow Result Fetching

**Symptoms:**
Fetching results takes very long

**Solutions:**

1. **Enable compression:**
   ```yaml
   results:
     compress_before_transfer: true
   ```

2. **Limit fetch patterns:**
   ```yaml
   results:
     fetch_patterns:
       - "checkpoints/*.ckpt"  # Only checkpoint files
       - "*.log"                # Only log files
   ```

3. **Use parallel transfer** (future feature)

## Configuration Issues

### Configuration File Not Found

**Symptoms:**
```
Config file not found: hyperdrive/configs/my_cluster.yaml
```

**Solutions:**

1. **Check file exists:**
   ```bash
   ls hyperdrive/configs/
   ```

2. **Use correct name:**
   ```bash
   hyperdrive run experiments/train.yaml --cluster my_cluster
   # Looks for: hyperdrive/configs/my_cluster.yaml
   ```

3. **Create configuration:**
   ```bash
   cp hyperdrive/configs/default.yaml hyperdrive/configs/my_cluster.yaml
   ```

### Invalid YAML Syntax

**Symptoms:**
```
Error loading configuration: yaml.scanner.ScannerError
```

**Solutions:**

1. **Validate YAML:**
   ```bash
   python -c "import yaml; yaml.safe_load(open('hyperdrive/configs/my_cluster.yaml'))"
   ```

2. **Common issues:**
   - Incorrect indentation (use spaces, not tabs)
   - Missing quotes around special characters
   - Unmatched brackets or quotes

## Installation Issues

### Module Not Found

**Symptoms:**
```
ModuleNotFoundError: No module named 'hyperdrive'
```

**Solutions:**

1. **Install Hyperdrive:**
   ```bash
   cd hyperdrive
   pip install -e .
   ```

2. **Check installation:**
   ```bash
   pip list | grep hyperdrive
   ```

3. **Verify Python environment:**
   ```bash
   which python
   which hyperdrive
   ```

### Dependency Conflicts

**Symptoms:**
```
ERROR: Cannot install hyperdrive because these package versions have conflicting dependencies
```

**Solutions:**

1. **Create clean environment:**
   ```bash
   python -m venv hyperdrive_env
   source hyperdrive_env/bin/activate
   pip install -e ./hyperdrive
   ```

2. **Update dependencies:**
   ```bash
   pip install --upgrade -r hyperdrive/requirements.txt
   ```

3. **Install specific versions:**
   ```bash
   # Check hyperdrive/requirements.txt for compatible versions
   pip install 'paramiko>=3.0.0'
   ```

## Remote Execution Issues

### Python Not Found on Cluster

**Symptoms:**
Job fails with "python: command not found"

**Solutions:**

1. **Check Python on cluster:**
   ```bash
   # On cluster
   which python
   python --version
   ```

2. **Modify SLURM template** to load Python:
   ```bash
   # Edit hyperdrive/templates/experiment.slurm.j2
   module load python/3.12
   source {{ base_dir }}/venv/bin/activate
   ```

### Virtual Environment Not Found

**Symptoms:**
```
ERROR: Virtual environment not found at <repo-root>/venv
```

**Solutions:**

1. **Automatic setup (recommended):**
   In `ssh` mode Hyperdrive automatically sets up the venv when you submit a job by running the configured `sync.venv_setup_command` (default `make venv`). If this error occurs, the automatic setup likely failed. Check the submission logs for errors during that step.

2. **Manual setup on cluster:**
   ```bash
   # On cluster, from the repo root
   make venv   # or whatever you set as sync.venv_setup_command
   ```
   
   On ROCm/AMD targets this installs the ROCm PyTorch stack and can take 5-10 minutes.

3. **Check for venv setup errors:**
   Look for errors in the hyperdrive submission output related to:
   - Python version issues
   - Disk space problems
   - Permission issues
   - Network connectivity for downloading packages

4. **Disable automatic venv updates temporarily:**
   ```yaml
   sync:
     auto_update_venv: false
   ```
   
   Then manually set up the venv on the cluster before submitting jobs.

5. **Verify the configured requirements files exist:**
   ```bash
   # Whatever you listed under sync.requirements_files
   ls requirements.txt
   ```

### Virtual Environment Setup Takes Too Long

**Symptoms:**
Job submission hangs during "Setting up virtual environment" step

**Solutions:**

1. **This is expected behavior:**
   - First-time setup: minutes (e.g. installing a ROCm PyTorch stack)
   - Subsequent setups (when requirements change): similar
   - No setup needed (when requirements unchanged): < 1 second

2. **Monitor progress:**
   The output from `sync.venv_setup_command` is streamed to your terminal. Watch for:
   - Package downloads
   - Compilation steps
   - Installation progress

3. **If it hangs (no output for > 5 minutes):**
   - Ctrl+C to cancel
   - SSH to the cluster manually and check:
     ```bash
     cd <repo-root>
     ps aux | grep make
     # Kill any stuck setup processes
     rm -rf venv/  # Clean up partial install
     # Try submitting again
     ```

4. **Network issues:**
   Some clusters have slow PyPI access. Consider:
   - Setting up a PyPI mirror (cluster admin)
   - Pre-downloading wheels
   - Using cached packages

### Requirements Changed But Venv Not Updating

**Symptoms:**
Job fails with import errors even though you added new dependencies to requirements.txt

**Solutions:**

1. **Verify hash detection:**
   The system tracks a combined hash of every file listed under
   `sync.requirements_files` (relative to the repo root). Make sure your
   dependency change is in a listed file and was committed and pushed.

2. **Force venv rebuild:**
   ```bash
   # On cluster, from the repo root
   rm .hyperdrive_requirements_hash
   make venv   # or your sync.venv_setup_command
   ```

3. **Check hash file:**
   ```bash
   # On cluster
   cat <repo-root>/.hyperdrive_requirements_hash
   ```

4. **Disable and manually control:**
   ```yaml
   sync:
     auto_update_venv: false
   ```
   
   Then manually run your venv setup command on the cluster when needed.

### Missing Dependencies on Cluster

**Symptoms:**
Job fails with "ModuleNotFoundError"

**Solutions:**

1. **Let automatic venv update handle it:**
   ```bash
   # Add the dependency to a file listed in sync.requirements_files
   echo "new-package>=1.0.0" >> requirements.txt
   
   # Commit and submit job
   git add requirements.txt
   git commit -m "Add new dependency"
   hyperdrive run experiments/train.yaml
   # Venv will be automatically updated on the cluster (ssh mode)
   ```

2. **Multi-package monorepos:**
   List every dependency manifest under `sync.requirements_files` so a change
   to any one of them triggers a rebuild:
   ```yaml
   sync:
     requirements_files:
       - "requirements.txt"
       - "subpkg/requirements.txt"
   ```

3. **Manual installation if auto_update_venv is disabled:**
   ```bash
   # On cluster, from the repo root
   source venv/bin/activate
   pip install new-package
   ```

4. **Check if dependencies are GPU-specific:**
   ```bash
   # ROCm environment variables are set automatically in SLURM templates
   export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
   export BUILD_TYPE="rocm"
   ```

## Database Issues

### Corrupted Job Database

**Symptoms:**
```
sqlite3.DatabaseError: database disk image is malformed
```

**Solutions:**

1. **Backup and recreate:**
   ```bash
   mv ~/.hyperdrive/jobs.db ~/.hyperdrive/jobs.db.backup
   # Database will be recreated on next run
   ```

2. **Recover from backup:**
   ```bash
   sqlite3 ~/.hyperdrive/jobs.db.backup .dump | sqlite3 ~/.hyperdrive/jobs.db
   ```

### Cannot Write to Database

**Symptoms:**
```
sqlite3.OperationalError: unable to open database file
```

**Solutions:**

1. **Check permissions:**
   ```bash
   ls -la ~/.hyperdrive/
   chmod 755 ~/.hyperdrive
   ```

2. **Check disk space:**
   ```bash
   df -h ~
   ```

## Getting Help

If you're still experiencing issues:

1. **Enable verbose logging:**
   ```bash
   hyperdrive --verbose run experiments/train.yaml
   ```

2. **Check logs:**
   ```bash
   hyperdrive logs JOB_ID
   ```

3. **Test individual components:**
   ```python
   from hyperdrive import ClusterConfig, ClusterConnection
   
   config = ClusterConfig.from_name("my_cluster")
   
   with ClusterConnection(config.cluster) as conn:
       exit_code, stdout, stderr = conn.execute_command("pwd")
       print(f"Exit code: {exit_code}")
       print(f"Output: {stdout}")
   ```

4. **Report issue:**
   - Include error message
   - Include relevant configuration (remove sensitive info)
   - Include steps to reproduce
   - Include `hyperdrive --version` output

## Common Error Messages

### "Connection refused"
- Cluster SSH server might be down
- Check with cluster administrator

### "Permission denied (publickey)"
- SSH key authentication failed
- Verify SSH keys are set up correctly

### "Disk quota exceeded"
- Check disk space on cluster: `df -h ~`
- Clean up old files

### "Job dependency problem"
- SLURM dependency issue
- Check job dependencies with `squeue -u $USER`

### "Node failure"
- Hardware issue on compute node
- Job will usually be automatically rescheduled

### "Time limit exceeded"
- Job ran longer than specified time limit
- Increase time limit or optimize code

## Best Practices to Avoid Issues

1. **Test locally first:**
   ```bash
   python train.py epochs=1 batch_size=1
   ```

2. **Use a small/debug experiment for testing:**
   ```bash
   hyperdrive run experiments/train.yaml \
       --nodes 1 --gpus 1 --time 00:30:00 -o epochs=1
   ```

3. **Verify cluster setup before first use:**
   ```bash
   # On cluster, from the repo root
   git pull
   source venv/bin/activate
   python -c "import torch; print('OK')"
   ```

4. **Keep real cluster profiles out of the repository:**
   ```bash
   export HYPERDRIVE_CONFIG_DIR=~/.hyperdrive/configs   # profiles live here
   ```
   A site profile names hosts, partitions, and paths. Version that directory
   separately if you want history for it.

5. **Monitor jobs actively:**
   ```bash
   hyperdrive run experiments/train.yaml --monitor
   ```

6. **Regular cleanup:**
   - Remove old jobs from database
   - Clean up old results
   - Remove temporary files on cluster
