"""Run metrics used in reports and CLI output."""

from __future__ import annotations

import math
from typing import Any

from happy_humanoid.agent.schemas import RobotState


def summarize_run(events: list[dict[str, Any]], final_state: RobotState) -> dict[str, Any]:
    max_speed = 0.0
    collisions = 0
    repairs = 0
    for event in events:
        if event.get("type") == "repair_plan":
            repairs += 1
        if event.get("type") != "step":
            continue
        result = event.get("result", {}).get("skill_result", {})
        metrics = result.get("metrics", {})
        max_speed = max(max_speed, float(metrics.get("max_speed", 0.0)))
        if metrics.get("collision") or result.get("status") == "failed":
            if "collision" in str(result.get("reason", "")).lower() or metrics.get("collision"):
                collisions += 1

    return {
        "final_position": final_state.base_position,
        "final_yaw_deg": math.degrees(final_state.base_rpy[2]),
        "max_speed": round(max_speed, 3),
        "collisions": collisions,
        "repairs": repairs,
        "sim_time": round(final_state.sim_time, 3),
    }
