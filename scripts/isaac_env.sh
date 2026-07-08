#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/ubt2204/IsaacLab}"
CONDA_ENV="${CONDA_ENV:-env_isaaclab}"
CONDA_PREFIX_PATH="${CONDA_PREFIX_PATH:-/home/ubt2204/anaconda3/envs/${CONDA_ENV}}"

if [[ -z "${TERM:-}" || "${TERM}" == "dumb" ]]; then
  export TERM="xterm"
else
  export TERM
fi
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/happy_humanoid_mpl}"
export LD_LIBRARY_PATH="${CONDA_PREFIX_PATH}/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

mkdir -p "${MPLCONFIGDIR}"
cd "${REPO_ROOT}"

exec conda run --no-capture-output -n "${CONDA_ENV}" env \
  TERM="${TERM}" \
  MPLCONFIGDIR="${MPLCONFIGDIR}" \
  LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
  PYTHONPATH="${PYTHONPATH}" \
  "${ISAACLAB_ROOT}/isaaclab.sh" -p "$@"
