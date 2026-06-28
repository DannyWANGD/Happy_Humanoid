"""Small safe evaluator for task success conditions."""

from __future__ import annotations

import math
import operator
import re
from dataclasses import dataclass
from typing import Any

from happy_humanoid.agent.schemas import RobotState


@dataclass
class EvaluationResult:
    ok: bool
    checks: dict[str, bool]
    reason: str = ""

    def to_dict(self) -> dict:
        return {"ok": self.ok, "checks": dict(self.checks), "reason": self.reason}


OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}


def evaluate_success_condition(
    condition: str,
    before: RobotState,
    after: RobotState,
    metrics: dict[str, Any] | None = None,
) -> EvaluationResult:
    metrics = dict(metrics or {})
    condition = condition.strip()
    if not condition or condition == "stable":
        ok = _is_stable(after)
        return EvaluationResult(ok, {"stable": ok}, "" if ok else "robot is not stable")

    checks: dict[str, bool] = {}
    for raw_part in re.split(r"\s+and\s+", condition):
        part = raw_part.strip()
        name, ok = _eval_part(part, before, after, metrics)
        checks[name] = ok

    ok_all = all(checks.values())
    failed = [name for name, ok in checks.items() if not ok]
    return EvaluationResult(ok_all, checks, "" if ok_all else f"failed checks: {', '.join(failed)}")


def _eval_part(part: str, before: RobotState, after: RobotState, metrics: dict[str, Any]) -> tuple[str, bool]:
    normalized = part.replace(" ", "")
    if normalized == "collision==false":
        return "collision == false", not after.collision and not bool(metrics.get("collision", False))
    if normalized == "collision==true":
        return "collision == true", after.collision or bool(metrics.get("collision", False))

    match = re.fullmatch(r"abs\((?P<name>[a-zA-Z_]+)\)(?P<op><=|>=|<|>|==)(?P<value>-?\d+(\.\d+)?)", normalized)
    if match:
        name = match.group("name")
        value = abs(float(_metric_value(name, before, after, metrics)))
        threshold = float(match.group("value"))
        return part, OPS[match.group("op")](value, threshold)

    match = re.fullmatch(r"(?P<name>[a-zA-Z_]+)(?P<op><=|>=|<|>|==)(?P<value>-?\d+(\.\d+)?)", normalized)
    if match:
        name = match.group("name")
        value = float(_metric_value(name, before, after, metrics))
        threshold = float(match.group("value"))
        return part, OPS[match.group("op")](value, threshold)

    return part, False


def _metric_value(name: str, before: RobotState, after: RobotState, metrics: dict[str, Any]) -> float:
    if name in metrics:
        return float(metrics[name])
    if name == "distance":
        return math.hypot(after.base_position[0] - before.base_position[0], after.base_position[1] - before.base_position[1])
    if name == "max_speed":
        return math.hypot(after.base_velocity[0], after.base_velocity[1])
    if name == "height":
        return after.base_position[2]
    if name == "steps_completed":
        return float(after.task_progress.get("steps_completed", 0))
    if name == "yaw_error_deg":
        return float(metrics.get("yaw_error_deg", 999.0))
    if name == "target_distance":
        return float(metrics.get("target_distance", 999.0))
    return float(metrics.get(name, 0.0))


def _is_stable(state: RobotState) -> bool:
    roll = abs(math.degrees(state.base_rpy[0]))
    pitch = abs(math.degrees(state.base_rpy[1]))
    speed = math.hypot(state.base_velocity[0], state.base_velocity[1])
    return roll < 18.0 and pitch < 18.0 and speed < 1.2 and not state.collision
