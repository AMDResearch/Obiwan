# Cluster registry

Hyperdrive ships no real cluster definitions: a machine profile describes one
site's topology and is useless anywhere else. What ships instead is the
composition mechanism plus a worked example you can copy.

- Field meanings: [cluster_config_reference.md](cluster_config_reference.md)
- Layering rules: [cluster_config_reference.md](cluster_config_reference.md#composition-extends)

## What ships

| Config | Kind | Use |
|---|---|---|
| [`configs/default.yaml`](../configs/default.yaml) | template | SSH submission, placeholder values throughout |
| [`configs/local.yaml`](../configs/local.yaml) | template | `sbatch` directly from a head node, no SSH |
| [`configs/local_workstation.yaml`](../configs/local_workstation.yaml) | template | Local subprocess, no SLURM at all |
| [`configs/clusters/example_slurm_gpu.yaml`](../configs/clusters/example_slurm_gpu.yaml) | example machine profile | Copy for your own site |
| [`configs/projects/example_project.yaml`](../configs/projects/example_project.yaml) | example project overlay | Copy for your own repository |
| [`configs/remote_example.yaml`](../configs/remote_example.yaml) | example combo | Shows the two composed with `extends:` |

## The three layers

Configuration is split by what the value describes, so one machine profile can
serve several projects and one project overlay can target several machines.

| Layer | Location | Holds | Never holds |
|---|---|---|---|
| Machine | `configs/clusters/<machine>.yaml` | hostname alias, partitions, CPU and GPU defaults, time limits, site quirks | `base_dir`, `sync`, `results` |
| Project | `configs/projects/<project>.yaml` | `base_dir`, `remote_branch`, `sync`, `results`, `monitor` | anything machine-specific |
| Combo | `configs/<name>.yaml` | `extends:` plus `mode`, and a `base_dir` override where needed | duplicated facts from either layer |

```yaml
# configs/remote_mysite.yaml
extends: [clusters/mysite, projects/myproject]
cluster:
  mode: "ssh"
```

Credentials never appear in any of them. With `use_ssh_config: true` (the
default), hyperdrive reads `HostName`, `User`, `Port`, `IdentityFile`, and
`ProxyJump` from your `~/.ssh/config` entry for the alias, so a machine profile
needs only the alias name.

## Adding a cluster

1. Add the host to your `~/.ssh/config` and confirm `ssh <alias>` works.
2. Discover the site's facts (read-only):

   ```bash
   ssh <alias> 'hostname; whoami; echo "== partitions =="; sinfo -s; \
     echo "== gres =="; sinfo -o "%P %l %D %G"'
   ```

3. Copy `configs/clusters/example_slurm_gpu.yaml` to
   `configs/clusters/<machine>.yaml` and fill in the header block and the
   `slurm:` defaults. Leave `default_gpus_per_node: null` unless you know your
   partition's GRES syntax — a mismatched GPU request is rejected by SLURM.
4. Copy `configs/projects/example_project.yaml` to
   `configs/projects/<project>.yaml` and set `base_dir`. An absolute path or
   one starting with `~/` both work; hyperdrive resolves `~` against the
   remote home directory, since SLURM's `--output` would take it literally.
5. Create the combo, then check and onboard:

   ```bash
   hyperdrive doctor remote_<machine>     # ssh, sbatch, base_dir, venv, git
   hyperdrive onboard remote_<machine>    # clone or pull, build the venv
   hyperdrive run experiments/<exp>.yaml -c remote_<machine>
   ```

## Keeping profiles out of the repository

Site profiles need not be committed at all. Hyperdrive searches
`$HYPERDRIVE_CONFIG_DIR`, then repo-local `./config` and `./configs`, then the
packaged directory, so a private profile can live outside the tree:

```bash
export HYPERDRIVE_CONFIG_DIR=~/.hyperdrive/configs
export HYPERDRIVE_DEFAULT_CLUSTER=remote_mysite
```

This is the recommended arrangement. Experiment files in this repository
deliberately do not name a cluster, so the same experiment runs anywhere once
your default is set.
