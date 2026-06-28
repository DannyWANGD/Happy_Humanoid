"""Posture and safety skills."""

from __future__ import annotations

from .skill_base import SkillRegistry, env_skill


def register_posture_skills(registry: SkillRegistry) -> None:
    registry.register("stand_up", env_skill("stand_up"))
    registry.register("stop", env_skill("stop"))
    registry.register("squat", env_skill("squat"))
    registry.register("recover_balance", env_skill("recover_balance"))
