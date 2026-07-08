#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-env_isaaclab}"
CONDA_PREFIX_PATH="${CONDA_PREFIX_PATH:-/home/ubt2204/anaconda3/envs/${CONDA_ENV}}"
export LD_LIBRARY_PATH="${CONDA_PREFIX_PATH}/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

conda run --no-capture-output -n "${CONDA_ENV}" env LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" python "${SCRIPT_DIR}/check_isaac_env.py" "$@"
