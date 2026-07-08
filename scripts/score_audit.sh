#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "Happy Humanoid scoring audit"
echo
echo "[Rubric]"
echo "- Basic tasks: 30"
echo "- Advanced tasks: 30"
echo "- Obstacle/unknown terrain task: 20"
echo "- Report/video/source: 20"
echo

echo "[1/3] Code and fallback closed-loop evidence"
bash scripts/preflight_check.sh
echo

echo "[2/3] Real Isaac GUI readiness"
set +e
bash scripts/check_isaac_env.sh --strict-cuda
cuda_status=$?
set -e
if [[ "${cuda_status}" -eq 0 ]]; then
  echo "[PASS] CUDA is ready for real Isaac GUI recording."
else
  echo "[WARN] This command environment cannot verify real Isaac GUI CUDA readiness."
  echo "       If nvidia-smi works in your normal terminal, do not change the driver first."
  echo "       Try: bash scripts/run_interactive.sh --gui"
  echo "       If GUI startup fails, run: bash scripts/check_isaac_env.sh --strict-cuda"
  echo "       Use scripts/fix_nvidia_devices.sh only when normal nvidia-smi also fails"
  echo "       or the diagnostic clearly reports missing /dev/nvidia* nodes."
fi
echo

echo "[3/3] Manual deliverable checklist"
echo "- Record GUI video for: walk 10 steps, overspeed repair, green marker/red box."
echo "- Capture replay latest output for the report."
echo "- Keep checkpoints/logs/videos out of git unless the instructor explicitly asks for them."
echo

if [[ "${cuda_status}" -eq 0 ]]; then
  echo "[RESULT] Code path and real Isaac readiness passed."
else
  echo "[RESULT] Code path passed; real Isaac GUI readiness was not proven in this command environment."
fi
