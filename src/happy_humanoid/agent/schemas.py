"""Shared JSON-like schemas for the closed-loop controller."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


class PlanValidationError(ValueError):
    """Raised when a generated task plan cannot be executed safely."""


def _vector(values: Iterable[float], length: int, name: str) -> list[float]:
    data = [float(v) for v in values]
    if len(data) != length:
        raise PlanValidationError(f"{name} must have length {length}, got {len(data)}")
    return data


@dataclass
class SceneObject:
    object_id: str
    kind: str
    position: list[float]
    radius: float = 0.25
    color: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneObject":
        return cls(
            object_id=str(data.get("object_id") or data.get("id") or "object"),
            kind=str(data.get("kind", "object")),
            position=_vector(data.get("position", [0.0, 0.0, 0.0]), 3, "object.position"),
            radius=float(data.get("radius", 0.25)),
            color=str(data.get("color", "unknown")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobotState:
    base_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.78])
    base_rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    base_velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    joint_pos: dict[str, float] = field(default_factory=dict)
    joint_vel: dict[str, float] = field(default_factory=dict)
    contacts: list[str] = field(default_factory=list)
    objects: list[SceneObject] = field(default_factory=list)
    collision: bool = False
    safety_flags: list[str] = field(default_factory=list)
    sim_time: float = 0.0
    task_progress: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotState":
        objects = [SceneObject.from_dict(obj) for obj in data.get("objects", [])]
        return cls(
            base_position=_vector(data.get("base_position", [0.0, 0.0, 0.78]), 3, "base_position"),
            base_rpy=_vector(data.get("base_rpy", [0.0, 0.0, 0.0]), 3, "base_rpy"),
            base_velocity=_vector(data.get("base_velocity", [0.0, 0.0, 0.0]), 3, "base_velocity"),
            joint_pos={str(k): float(v) for k, v in data.get("joint_pos", {}).items()},
            joint_vel={str(k): float(v) for k, v in data.get("joint_vel", {}).items()},
            contacts=[str(item) for item in data.get("contacts", [])],
            objects=objects,
            collision=bool(data.get("collision", False)),
            safety_flags=[str(item) for item in data.get("safety_flags", [])],
            sim_time=float(data.get("sim_time", 0.0)),
            task_progress=dict(data.get("task_progress", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["objects"] = [obj.to_dict() for obj in self.objects]
        return data


@dataclass
class PlanStep:
    skill: str
    args: dict[str, Any] = field(default_factory=dict)
    success_condition: str = "stable"
    fallback: str = "stop_and_replan"
    max_retries: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        skill = str(data.get("skill", "")).strip()
        if not skill:
            raise PlanValidationError("plan step requires a non-empty skill")
        return cls(
            skill=skill,
            args=dict(data.get("args", {})),
            success_condition=str(data.get("success_condition", "stable")),
            fallback=str(data.get("fallback", "stop_and_replan")),
            max_retries=int(data.get("max_retries", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskPlan:
    goal: str
    steps: list[PlanStep]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskPlan":
        payload = data.get("task_plan", data)
        goal = str(payload.get("goal", "")).strip()
        if not goal:
            raise PlanValidationError("task plan requires a goal")
        steps = [PlanStep.from_dict(step) for step in payload.get("steps", [])]
        if not steps:
            raise PlanValidationError("task plan requires at least one step")
        return cls(goal=goal, steps=steps, metadata=dict(payload.get("metadata", {})))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_plan": {
                "goal": self.goal,
                "steps": [step.to_dict() for step in self.steps],
                "metadata": dict(self.metadata),
            }
        }


@dataclass
class SkillResult:
    status: str
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    next_action: str = "continue"
    state: RobotState | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "status": self.status,
            "reason": self.reason,
            "metrics": dict(self.metrics),
            "next_action": self.next_action,
        }
        if self.state is not None:
            data["state"] = self.state.to_dict()
        return {"skill_result": data}
