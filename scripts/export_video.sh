#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
python - <<'PY'
from pathlib import Path
from happy_humanoid.isaac.video_recorder import VideoRecorder

logs = sorted(Path("logs").glob("**/*.jsonl"))
if not logs:
    raise SystemExit("No replay logs found. Run a demo first.")
manifest = VideoRecorder().export_manifest(logs[-1], name="happy_humanoid_demo")
print(manifest)
PY
