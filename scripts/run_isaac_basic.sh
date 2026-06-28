#!/usr/bin/env bash
set -euo pipefail

"$(dirname "${BASH_SOURCE[0]}")/isaac_env.sh" -m happy_humanoid.main \
  --backend isaac \
  --scenario basic \
  "$@"
