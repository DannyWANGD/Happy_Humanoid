#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECKPOINT="${HAPPY_G1_FLAT_CHECKPOINT:-${REPO_ROOT}/.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt}"
CONDA_ENV="${CONDA_ENV:-env_isaaclab}"

BACKEND="isaac"
EXPECT_BACKEND_VALUE=0
for arg in "$@"; do
  if [[ "${EXPECT_BACKEND_VALUE}" == "1" ]]; then
    BACKEND="${arg}"
    EXPECT_BACKEND_VALUE=0
    continue
  fi
  case "${arg}" in
    --backend)
      EXPECT_BACKEND_VALUE=1
      ;;
    --backend=*)
      BACKEND="${arg#--backend=}"
      ;;
  esac
done

if [[ "${BACKEND}" == "fallback" ]]; then
  cd "${REPO_ROOT}"
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
  exec python -m happy_humanoid.interactive.console \
    --checkpoint "${CHECKPOINT}" \
    "$@"
fi

"${SCRIPT_DIR}/require_isaac_cuda.sh"

"${SCRIPT_DIR}/isaac_env.sh" -m happy_humanoid.interactive.console \
  --checkpoint "${CHECKPOINT}" \
  "$@"
