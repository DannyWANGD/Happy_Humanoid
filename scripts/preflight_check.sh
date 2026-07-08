#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/5] Unit tests"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/

echo "[2/5] Fallback demo suite"
bash scripts/run_demo_suite.sh --backend fallback --no-gui --log-dir /tmp/happy_humanoid_preflight_demo

echo "[3/5] Tracked large files"
large_files="$(
  git ls-files -s | awk '{print $4}' | while read -r file; do
    if [[ -f "${file}" ]]; then
      size="$(wc -c < "${file}")"
      if [[ "${size}" -gt 10000000 ]]; then
        printf '%s %s bytes\n' "${file}" "${size}"
      fi
    fi
  done
)"
if [[ -n "${large_files}" ]]; then
  printf '%s\n' "${large_files}"
  echo "[FAIL] Tracked files larger than 10 MB found." >&2
  exit 1
fi

echo "[4/5] Git ignore sanity"
git check-ignore -q .pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt
git check-ignore -q logs/run_example.jsonl
git check-ignore -q .vscode/browse.vc.db

echo "[5/5] Submission package"
archive="$(bash scripts/package_submission.sh /tmp/happy_humanoid_preflight_package)"
bad_entries="$(
  tar -tzf "${archive}" | grep -E '(^|/)(\.vscode|logs|\.pretrained_checkpoints|checkpoints|artifacts|videos|outputs|runs|wandb)(/|$)|\.(pt|pth|onnx|usd|usda|usdc)$' || true
)"
if [[ -n "${bad_entries}" ]]; then
  printf '%s\n' "${bad_entries}"
  echo "[FAIL] Submission package contains generated or heavy assets." >&2
  exit 1
fi

echo "[PASS] Preflight checks completed."
