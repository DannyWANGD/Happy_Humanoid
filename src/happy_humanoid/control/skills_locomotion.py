"""Locomotion skills."""

from __future__ import annotations

from .skill_base import SkillRegistry, env_skill


def register_locomotion_skills(registry: SkillRegistry) -> None:
    registry.register("turn_yaw", env_skill("turn_yaw"))
    registry.register("walk_velocity", env_skill("walk_velocity"))
    registry.register("walk_steps", env_skill("walk_steps"))
