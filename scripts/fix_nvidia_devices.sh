#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/3] Creating NVIDIA device nodes"
sudo nvidia-modprobe -u -c=0

echo "[2/3] Checking nvidia-smi"
nvidia-smi

echo "[3/3] Checking IsaacLab CUDA visibility"
bash scripts/check_isaac_env.sh --strict-cuda

echo "[PASS] NVIDIA device nodes and Isaac CUDA visibility are ready."
