#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-env_isaaclab}"

if [[ "${HAPPY_SKIP_CUDA_CHECK:-0}" == "1" ]]; then
  exit 0
fi

if conda run -n "${CONDA_ENV}" python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  exit 0
fi

cat >&2 <<EOF
[ERROR] env '${CONDA_ENV}' cannot see a usable CUDA device.
        Real Isaac G1 mode needs torch.cuda.is_available() == True.

Check:
  bash scripts/check_isaac_env.sh --strict-cuda
  nvidia-smi

If nvidia-smi works in your normal terminal, do not change the driver first.
Check that you are in the project directory and using the env_isaaclab launch scripts.

Only if normal nvidia-smi also fails or /dev/nvidia* is clearly missing, run:
  bash scripts/fix_nvidia_devices.sh

For a no-GPU logic demo:
  bash scripts/run_interactive.sh --backend fallback --no-gui

If you intentionally want to bypass this check:
  HAPPY_SKIP_CUDA_CHECK=1 <your original command>
EOF
exit 2
