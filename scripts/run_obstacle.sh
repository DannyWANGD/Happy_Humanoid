#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
python -m happy_humanoid.main --scenario obstacle --backend fallback --env obstacle --log-dir logs/obstacle
