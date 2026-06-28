"""Video export placeholder for Isaac Sim and fallback replay."""

from __future__ import annotations

import json
from pathlib import Path


class VideoRecorder:
    def __init__(self, output_dir: str | Path = "artifacts/videos") -> None:
        self.output_dir = Path(output_dir)

    def export_manifest(self, replay_file: str | Path, name: str = "demo") -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.output_dir / f"{name}_video_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "replay_file": str(replay_file),
                    "note": "In Isaac Sim, replace this manifest export with viewport recording.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest
