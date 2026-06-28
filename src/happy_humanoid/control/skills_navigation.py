"""Navigation and obstacle-avoidance skills."""

from __future__ import annotations

from .skill_base import SkillRegistry, env_skill


def register_navigation_skills(registry: SkillRegistry) -> None:
    registry.register("navigate_to_marker", env_skill("navigate_to_marker"))
    registry.register("avoid_obstacle", env_skill("avoid_obstacle"))
