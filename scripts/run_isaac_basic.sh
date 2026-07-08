#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/require_isaac_cuda.sh"
"${SCRIPT_DIR}/isaac_env.sh" -m happy_humanoid.main \
  --backend isaac \
  --scenario basic \
  "$@"
