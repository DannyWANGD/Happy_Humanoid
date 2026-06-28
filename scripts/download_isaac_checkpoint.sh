#!/usr/bin/env bash
set -euo pipefail

"$(dirname "${BASH_SOURCE[0]}")/isaac_env.sh" "$(dirname "${BASH_SOURCE[0]}")/download_isaac_checkpoint.py" "$@"
