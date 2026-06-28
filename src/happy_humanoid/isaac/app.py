"""Isaac application launcher boundary.

This file intentionally avoids importing Isaac modules at import time. On
machines without Isaac Lab installed, the rest of the project still runs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IsaacAppConfig:
    backend: str = "fallback"
    headless: bool = False
    device: str = "cuda:0"
    seed: int = 7


class IsaacApp:
    def __init__(self, config: IsaacAppConfig | None = None) -> None:
        self.config = config or IsaacAppConfig()
        self.launched = False

    def launch(self) -> None:
        if self.config.backend == "fallback":
            self.launched = True
            return

        try:
            import omni.isaac.lab.app  # type: ignore  # noqa: F401
        except Exception as exc:  # pragma: no cover - requires Isaac install
            raise RuntimeError("Isaac Lab is not available; use backend=fallback for local preview") from exc
        self.launched = True

    def close(self) -> None:
        self.launched = False
