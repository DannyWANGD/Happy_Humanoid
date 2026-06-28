#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
python - <<'PY'
from pathlib import Path
from happy_humanoid.utils.replay import read_replay

logs = sorted(Path("logs").glob("**/*.jsonl"))
if not logs:
    raise SystemExit("No replay logs found. Run a demo first.")
latest = logs[-1]
events = read_replay(latest)
print(f"Replay: {latest}")
print(f"Events: {len(events)}")
print(f"Last event: {events[-1]['type']}")
PY
