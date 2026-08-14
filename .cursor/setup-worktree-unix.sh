#!/usr/bin/env bash
# Setup script run by Cursor when a new worktree of obiwan is created.
#
# The environment build is delegated entirely to `make venv`, which performs a
# very specific sequence (clean, fresh venv, editable installs of
# holocron/hyperdrive/yoda, requirements.txt, kenobi[dev], then setenv.sh for
# the ROCm wheels and flash-attention build). Do not replicate those steps
# here — keep this script as a thin wrapper around the Makefile.
#
# Env provided by Cursor:
#   $ROOT_WORKTREE_PATH  - absolute path to the main checkout

set -euo pipefail

WORKTREE_DIR="$(pwd)"
ROOT="${ROOT_WORKTREE_PATH:-}"

log() { printf '[obiwan-worktree-setup] %s\n' "$*"; }

if [[ -z "$ROOT" || ! -d "$ROOT" ]]; then
    log "WARNING: ROOT_WORKTREE_PATH is not set or does not exist; skipping copies from main worktree."
    ROOT=""
fi

# 1. Copy untracked-but-required files from the main worktree.
#    (.env is gitignored, so it will not be present in the fresh checkout.)
if [[ -n "$ROOT" && -f "$ROOT/.env" ]]; then
    log "Copying .env from main worktree."
    cp "$ROOT/.env" "$WORKTREE_DIR/.env"
fi

# 2. Hardlink any cached ROCm wheels from main into this worktree's root so
#    setenv.sh's existence checks succeed and it skips the multi-GB wget step.
#    `make clean` (run by `make venv`) does not delete root-level *.whl files,
#    so this survives the clean.
if [[ -n "$ROOT" ]]; then
    shopt -s nullglob
    for whl in "$ROOT"/*.whl; do
        name="$(basename "$whl")"
        if [[ ! -e "$WORKTREE_DIR/$name" ]]; then
            log "Linking cached wheel: $name"
            ln "$whl" "$WORKTREE_DIR/$name" 2>/dev/null || cp "$whl" "$WORKTREE_DIR/$name"
        fi
    done
    shopt -u nullglob
fi

# 3. Share heavy, read-mostly gitignored data directories with the main
#    worktree via symlinks. Code and experiment YAMLs reference these by
#    repo-relative paths (e.g. "models/wan22/Wan2.2-TI2V-5B/..."), so the
#    symlink lets the new worktree see the existing 100s-of-GB cache without
#    re-downloading.
#
#    WARNING: these are symlinks, not copies. `rm -rf models/` (or
#    huggingface/, data/) inside a worktree will delete the contents of the
#    main checkout's directory. Treat them as shared, read-only state.
SHARED_DIRS=("models" "huggingface" "data")
if [[ -n "$ROOT" ]]; then
    for d in "${SHARED_DIRS[@]}"; do
        src="$ROOT/$d"
        dst="$WORKTREE_DIR/$d"
        if [[ -d "$src" && ! -e "$dst" ]]; then
            log "Symlinking shared directory: $d -> $src (do NOT 'rm -rf' from this worktree)"
            ln -s "$src" "$dst"
        fi
    done
fi

# 4. Build the environment via the Makefile. This is the canonical sequence;
#    see the `venv` target in Makefile for details.
log "Running 'make venv' (this is slow on first run; expect wheel downloads and a flash-attention build)."
make venv

log "Done. Activate with: source venv/bin/activate"
