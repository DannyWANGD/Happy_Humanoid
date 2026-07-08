#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECKPOINT="${HAPPY_G1_FLAT_CHECKPOINT:-${REPO_ROOT}/.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt}"

"${SCRIPT_DIR}/require_isaac_cuda.sh"

"${SCRIPT_DIR}/isaac_env.sh" -m happy_humanoid.main \
  --backend isaac \
  --env flat \
  --checkpoint "${CHECKPOINT}" \
  --policy-format rsl-rl \
  "$@"
