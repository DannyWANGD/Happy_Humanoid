"""Safety thresholds for G1 task execution."""

from __future__ import annotations

import math
from dataclasses import dataclass

from happy_humanoid.agent.schemas import RobotState


@dataclass
class SafetyConfig:
    max_roll_deg: float = 18.0
    max_pitch_deg: float = 18.0
    max_speed_mps: float = 1.0
    min_obstacle_distance_m: float = 0.45
    target_success_distance_m: float = 0.5


class SafetyGuard:
    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def state_flags(self, state: RobotState) -> list[str]:
        flags: list[str] = []
        roll = abs(math.degrees(state.base_rpy[0]))
        pitch = abs(math.degrees(state.base_rpy[1]))
        speed = math.hypot(state.base_velocity[0], state.base_velocity[1])
        if roll > self.config.max_roll_deg:
            flags.append(f"roll_tilt:{roll:.1f}")
        if pitch > self.config.max_pitch_deg:
            flags.append(f"pitch_tilt:{pitch:.1f}")
        if speed > self.config.max_speed_mps:
            flags.append(f"overspeed:{speed:.2f}")
        if state.collision:
            flags.append("collision")
        return flags

    def is_stable(self, state: RobotState) -> bool:
        return not self.state_flags(state)
