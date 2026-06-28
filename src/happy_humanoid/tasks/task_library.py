"""Named demo tasks for scoring and scripts."""

from __future__ import annotations

BASIC_TASKS = {
    "basic_stand": "平稳起立",
    "basic_turn_90": "让机器人向左转90度并停下",
    "basic_walk_10_steps": "向前走10步停下",
}

ADVANCED_TASKS = {
    "advanced_speed_guard": "先慢速向前走，如果速度超过1m/s就立即减速，然后停止",
    "advanced_squat_stand": "先蹲下，再起立",
}

OBSTACLE_TASKS = {
    "obstacle_green_marker": "走到绿色标点，过程中注意避开红色的箱子",
}

SCENARIOS = {
    "basic": BASIC_TASKS,
    "advanced": ADVANCED_TASKS,
    "obstacle": OBSTACLE_TASKS,
}


def get_task(task_id: str) -> str:
    for tasks in SCENARIOS.values():
        if task_id in tasks:
            return tasks[task_id]
    raise KeyError(f"unknown task id: {task_id}")


def scenario_tasks(name: str) -> dict[str, str]:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario: {name}")
    return dict(SCENARIOS[name])
