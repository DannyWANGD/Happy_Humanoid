"""Scene builders for obstacle and terrain demos."""

from __future__ import annotations

import random

from happy_humanoid.agent.schemas import SceneObject


def build_obstacle_scene(seed: int = 7, obstacle_count: int = 2) -> list[SceneObject]:
    rng = random.Random(seed)
    objects = [SceneObject("green_goal", "marker", [3.0, 0.0, 0.05], 0.2, "green")]
    for index in range(obstacle_count):
        x = 1.0 + index * 0.75 + rng.uniform(-0.1, 0.1)
        y = rng.choice([-1.0, 1.0]) * rng.uniform(0.0, 0.35)
        objects.append(SceneObject(f"red_box_{index + 1}", "box", [x, y, 0.25], 0.32, "red"))
    return objects
