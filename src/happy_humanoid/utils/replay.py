"""Replay log reader for report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_replay(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
