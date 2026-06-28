#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
python -m happy_humanoid.main --scenario basic --backend fallback --log-dir logs/basic
