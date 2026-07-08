"""Run metrics used in reports and CLI output."""

from __future__ import annotations

import math
from typing import Any

from happy_humanoid.agent.schemas import RobotState


def summarize_run(events: list[dict[str, Any]], final_state: RobotState) -> dict[str, Any]:
    max_speed = 0.0
    collisions = 0
    repairs = 0
    speed_violation_seen = False
    task_metrics: dict[str, Any] = {}
    for event in events:
        if event.get("type") == "repair_plan":
            repairs += 1
        if event.get("type") != "step":
            continue
        result = event.get("result", {}).get("skill_result", {})
        metrics = result.get("metrics", {})
        for key in (
            "yaw_error_deg",
            "target_yaw_deg",
            "target_distance",
            "path_length",
            "rerouted",
            "min_obstacle_distance",
            "steps_completed",
            "distance",
        ):
            if key in metrics:
                task_metrics[key] = metrics[key]
        max_speed = max(max_speed, float(metrics.get("max_speed", 0.0)))
        if metrics.get("collision") or result.get("status") == "failed":
            if "collision" in str(result.get("reason", "")).lower() or metrics.get("collision"):
                collisions += 1
        critic = event.get("critic", {})
        evaluation = critic.get("evaluation", {})
        checks = evaluation.get("checks", {})
        if isinstance(checks, dict):
            speed_violation_seen = speed_violation_seen or any(
                "max_speed" in str(name) and ok is False for name, ok in checks.items()
            )

    final_speed = math.hypot(final_state.base_velocity[0], final_state.base_velocity[1])

    summary = {
        "final_position": final_state.base_position,
        "final_yaw_deg": math.degrees(final_state.base_rpy[2]),
        "max_speed": round(max_speed, 3),
        "peak_speed": round(max_speed, 3),
        "final_speed": round(final_speed, 3),
        "speed_violation_repaired": bool(speed_violation_seen and repairs > 0 and final_speed <= 0.1),
        "collisions": collisions,
        "repairs": repairs,
        "sim_time": round(final_state.sim_time, 3),
    }
    summary.update(_rounded_task_metrics(task_metrics))
    return summary


def _rounded_task_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            rounded[key] = value
        elif isinstance(value, int):
            rounded[key] = value
        elif isinstance(value, float):
            rounded[key] = round(value, 3)
        else:
            rounded[key] = value
    return rounded
