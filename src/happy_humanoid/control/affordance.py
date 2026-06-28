"""SayCan-style skill feasibility scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from happy_humanoid.agent.schemas import RobotState
from .safety_guard import SafetyConfig, SafetyGuard


@dataclass
class AffordanceScore:
    allowed: bool
    score: float
    reasons: list[str]

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "score": self.score, "reasons": list(self.reasons)}


class AffordanceScorer:
    def __init__(self, safety: SafetyGuard | None = None) -> None:
        self.safety = safety or SafetyGuard()

    def score(self, skill: str, args: dict[str, Any], state: RobotState) -> AffordanceScore:
        reasons = self.safety.state_flags(state)
        score = 1.0

        if reasons and skill not in {"stop", "recover_balance"}:
            return AffordanceScore(False, 0.05, reasons)

        if skill in {"walk_velocity", "walk_steps", "navigate_to_marker"}:
            score = min(score, self._locomotion_score(args, state))
            obstacle_distance = self._nearest_obstacle_distance(state)
            if obstacle_distance < self.safety.config.min_obstacle_distance_m:
                reasons.append(f"obstacle_near:{obstacle_distance:.2f}")
                score *= 0.3

        allowed = score >= 0.25 or skill in {"stop", "recover_balance"}
        return AffordanceScore(allowed, round(score, 3), reasons)

    def _locomotion_score(self, args: dict[str, Any], state: RobotState) -> float:
        vx = abs(float(args.get("vx", 0.5)))
        speed_margin = max(0.0, self.safety.config.max_speed_mps - vx)
        speed_score = 0.35 + 0.65 * min(1.0, speed_margin / self.safety.config.max_speed_mps)
        tilt = abs(math.degrees(state.base_rpy[0])) + abs(math.degrees(state.base_rpy[1]))
        tilt_score = max(0.2, 1.0 - tilt / 40.0)
        return min(speed_score, tilt_score)

    @staticmethod
    def _nearest_obstacle_distance(state: RobotState) -> float:
        obstacles = [obj for obj in state.objects if obj.kind == "box"]
        if not obstacles:
            return float("inf")
        x, y = state.base_position[:2]
        return min(math.hypot(x - obj.position[0], y - obj.position[1]) - obj.radius for obj in obstacles)


def score_skill(skill: str, args: dict[str, Any], state: RobotState, config: SafetyConfig | None = None) -> AffordanceScore:
    return AffordanceScorer(SafetyGuard(config)).score(skill, args, state)
