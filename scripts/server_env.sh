#!/usr/bin/env bash
# Build model-family environments on the lab server: a thin wrapper around scripts/envs.py (plan.md §12.4).
#
#   bash scripts/server_env.sh <family> [<family> ...] [--fresh] [--cuda-tag cu128] ...
#
# Families, pins, no-deps packages, post steps and clones: configs/families.yaml and configs/pins/ (the same
# steps as the Kaggle launcher and CI). Environments in <base>/envs/<family>, every cache in <base>/cache;
# base = the repository's parent (MNARFM_BASE overrides). Every family, chronos included, gets its own environment.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${MNARFM_BASE:-$(dirname "$REPO")}"
(( $# >= 1 )) || { echo "usage: bash scripts/server_env.sh <family> [...] [envs.py build options]"; exit 1; }

# an interpreter with pyyaml to run the builder (it only reads configs; the environments get their own python)
PY="${MNARFM_PYTHON:-}"
if [[ -z "$PY" ]]; then
    for c in "$REPO/.venv/bin/python" python3; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import yaml' >/dev/null 2>&1; then PY="$c"; break; fi
    done
fi
if [[ -z "$PY" ]]; then
    command -v uv >/dev/null || { echo "no python with pyyaml to run scripts/envs.py: set MNARFM_PYTHON"; exit 1; }
    export UV_CACHE_DIR="$BASE/cache/uv" UV_PYTHON_INSTALL_DIR="$BASE/cache/uv-python"  # inside base
    exec uv run -q --no-project --with pyyaml python "$REPO/scripts/envs.py" build --base "$BASE" "$@"
fi
exec "$PY" "$REPO/scripts/envs.py" build --base "$BASE" "$@"
