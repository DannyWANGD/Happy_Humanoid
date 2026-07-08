#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

printf '%s\n' \
  "向前走10步停下" \
  "先慢速向前走，如果速度超过1m/s就立即减速，然后停止" \
  "走到绿色标点，过程中注意避开红色的箱子" \
  ":replay latest" \
  ":quit" | "${SCRIPT_DIR}/run_interactive.sh" "$@"
