"""Skill registry for high-level G1 commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from happy_humanoid.agent.schemas import SkillResult

SkillHandler = Callable[[Any, dict[str, Any]], SkillResult]


class SkillRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, SkillHandler] = {}

    def register(self, name: str, handler: SkillHandler) -> None:
        self._handlers[name] = handler

    def execute(self, name: str, env: Any, args: dict[str, Any]) -> SkillResult:
        handler = self._handlers.get(name)
        if handler is None:
            return SkillResult("failed", f"skill not registered: {name}", {"skill": name}, "replan", env.get_state())
        return handler(env, args)

    @property
    def names(self) -> list[str]:
        return sorted(self._handlers)


def env_skill(name: str) -> SkillHandler:
    def _handler(env: Any, args: dict[str, Any]) -> SkillResult:
        return env.execute_skill(name, args)

    return _handler


def build_default_registry() -> SkillRegistry:
    registry = SkillRegistry()
    from .skills_locomotion import register_locomotion_skills
    from .skills_navigation import register_navigation_skills
    from .skills_posture import register_posture_skills

    register_posture_skills(registry)
    register_locomotion_skills(registry)
    register_navigation_skills(registry)
    return registry
