#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/require_isaac_cuda.sh"
"${SCRIPT_DIR}/isaac_env.sh" "${SCRIPT_DIR}/isaac_smoke_g1.py" "$@"
