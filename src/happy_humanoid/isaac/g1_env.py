"""G1 Isaac environment facade with a deterministic fallback backend."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from happy_humanoid.agent.schemas import RobotState, SceneObject, SkillResult


@dataclass
class G1IsaacEnv:
    spec: Any
    backend: str = "fallback"
    seed: int = 7
    dt: float = 0.02
    device: str = "cuda:0"
    headless: bool = True
    num_envs: int = 1
    checkpoint_path: str | None = None
    policy_format: str = "torchscript"
    allow_zero_policy: bool = False
    state: RobotState = field(default_factory=RobotState)
    _real_backend: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        if self.backend == "fallback":
            self.reset()

    def reset(self, scene: str | None = None) -> RobotState:
        if self.backend == "isaac":
            self.state = self._backend().reset()
            return self.get_state()

        self.state = RobotState(
            base_position=[0.0, 0.0, 0.78],
            base_rpy=[0.0, 0.0, 0.0],
            base_velocity=[0.0, 0.0, 0.0],
            joint_pos={},
            joint_vel={},
            contacts=["left_foot", "right_foot"],
            objects=[],
            collision=False,
            safety_flags=[],
            sim_time=0.0,
            task_progress={},
        )
        if scene == "obstacle" or getattr(self.spec, "name", "") == "obstacle":
            self.state.objects = self._default_obstacle_scene()
        return self.get_state()

    def get_state(self) -> RobotState:
        if self.backend == "isaac":
            self.state = self._backend().get_state()
            return RobotState.from_dict(self.state.to_dict())
        return RobotState.from_dict(self.state.to_dict())

    def execute_skill(self, skill: str, args: dict[str, Any]) -> SkillResult:
        if self.backend == "isaac":
            result = self._backend().execute_skill(skill, args)
            if result.state is not None:
                self.state = result.state
            return result

        handlers = {
            "stand_up": self._stand_up,
            "stop": self._stop,
            "recover_balance": self._recover_balance,
            "squat": self._squat,
            "turn_yaw": self._turn_yaw,
            "walk_velocity": self._walk_velocity,
            "walk_steps": self._walk_steps,
            "navigate_to_marker": self._navigate_to_marker,
            "avoid_obstacle": self._avoid_obstacle,
        }
        handler = handlers.get(skill)
        if handler is None:
            return SkillResult("failed", f"unknown skill: {skill}", {"skill": skill}, "replan", self.get_state())
        return handler(args)

    def smoke_step(self, steps: int = 10) -> RobotState:
        if self.backend != "isaac":
            return self.get_state()
        self.state = self._backend().smoke_step(steps)
        return self.get_state()

    def close(self) -> None:
        if self._real_backend is not None:
            self._real_backend.close()
            self._real_backend = None

    def keep_app_alive(self) -> None:
        if self.backend == "isaac":
            self._backend().keep_app_alive()

    def _backend(self):
        if self._real_backend is None:
            from happy_humanoid.isaac.isaac_lab_backend import IsaacLabG1Backend

            self._real_backend = IsaacLabG1Backend(
                task_id=getattr(self.spec, "isaac_task", "Isaac-Velocity-Flat-G1-v0"),
                device=self.device,
                headless=self.headless,
                num_envs=self.num_envs,
                seed=self.seed,
                checkpoint_path=self.checkpoint_path,
                policy_format=self.policy_format,
                allow_zero_policy=self.allow_zero_policy,
            )
        return self._real_backend

    def _stand_up(self, args: dict[str, Any]) -> SkillResult:
        duration = float(args.get("duration", 1.0))
        self.state.base_position[2] = 0.78
        self.state.base_rpy[0] *= 0.2
        self.state.base_rpy[1] *= 0.2
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.sim_time += duration
        return SkillResult("success", "standing posture reached", {"height": 0.78}, "continue", self.get_state())

    def _stop(self, args: dict[str, Any]) -> SkillResult:
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.sim_time += float(args.get("duration", 0.4))
        return SkillResult("success", "robot stopped", {"max_speed": 0.0}, "continue", self.get_state())

    def _recover_balance(self, args: dict[str, Any]) -> SkillResult:
        self.state.base_rpy[0] = 0.0
        self.state.base_rpy[1] = 0.0
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.collision = False
        self.state.safety_flags = []
        self.state.sim_time += float(args.get("duration", 0.8))
        return SkillResult("success", "balance recovered", {"roll_deg": 0.0, "pitch_deg": 0.0}, "continue", self.get_state())

    def _squat(self, args: dict[str, Any]) -> SkillResult:
        depth = float(args.get("depth", 0.25))
        duration = float(args.get("duration", 1.0))
        height = max(0.48, 0.78 - depth)
        self.state.base_position[2] = height
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.sim_time += duration
        return SkillResult("success", "squat posture reached", {"height": height}, "continue", self.get_state())

    def _turn_yaw(self, args: dict[str, Any]) -> SkillResult:
        angle = float(args.get("angle_deg", 0.0))
        direction = str(args.get("direction", "left"))
        sign = -1.0 if direction == "right" else 1.0
        before = self.state.base_rpy[2]
        target = before + math.radians(sign * angle)
        achieved = target + math.radians(1.8 if sign > 0 else -1.8)
        self.state.base_rpy[2] = self._wrap_angle(achieved)
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.sim_time += max(0.5, abs(angle) / 90.0)
        yaw_error = abs(math.degrees(self._wrap_angle(target - self.state.base_rpy[2])))
        return SkillResult(
            "success",
            "yaw turn completed",
            {"target_yaw_deg": math.degrees(target), "yaw_error_deg": yaw_error, "max_speed": 0.0},
            "continue",
            self.get_state(),
        )

    def _walk_velocity(self, args: dict[str, Any]) -> SkillResult:
        vx = float(args.get("vx", 0.4))
        duration = float(args.get("duration", 1.0))
        yaw = self.state.base_rpy[2]
        overshoot = 1.15 if args.get("demo_overspeed") else 1.0
        max_speed = abs(vx) * overshoot
        distance = vx * duration
        self.state.base_position[0] += math.cos(yaw) * distance
        self.state.base_position[1] += math.sin(yaw) * distance
        self.state.base_velocity = [vx, 0.0, 0.0]
        self.state.sim_time += duration
        self._update_collision()
        metrics = {
            "distance": abs(distance),
            "max_speed": max_speed,
            "collision": self.state.collision,
        }
        status = "failed" if self.state.collision else "success"
        reason = "collision during walk" if self.state.collision else "velocity command executed"
        return SkillResult(status, reason, metrics, "continue", self.get_state())

    def _walk_steps(self, args: dict[str, Any]) -> SkillResult:
        steps = int(args.get("steps", 1))
        step_length = float(args.get("step_length", 0.35))
        yaw = self.state.base_rpy[2]
        distance = steps * step_length
        self.state.base_position[0] += math.cos(yaw) * distance
        self.state.base_position[1] += math.sin(yaw) * distance
        self.state.base_velocity = [0.35, 0.0, 0.0]
        self.state.sim_time += steps * 0.35
        self.state.task_progress["steps_completed"] = steps
        self._update_collision()
        metrics = {
            "steps_completed": steps,
            "distance": distance,
            "max_speed": 0.55,
            "collision": self.state.collision,
        }
        status = "failed" if self.state.collision else "success"
        reason = "collision during step walk" if self.state.collision else "step walk completed"
        return SkillResult(status, reason, metrics, "continue", self.get_state())

    def _navigate_to_marker(self, args: dict[str, Any]) -> SkillResult:
        target_color = str(args.get("target_color", "green"))
        avoid_color = str(args.get("avoid_color", "red"))
        clearance = float(args.get("clearance", 0.65))
        target = self._find_object(target_color)
        obstacles = [obj for obj in self.state.objects if obj.color == avoid_color]
        if target is None:
            return SkillResult("failed", f"no {target_color} target in scene", {}, "replan", self.get_state())

        start = self.state.base_position[:2]
        end = target.position[:2]
        rerouted = any(self._line_near_circle(start, end, obj.position[:2], obj.radius + clearance) for obj in obstacles)
        path_length = self._distance2(start, end)
        if rerouted:
            path_length *= 1.25

        self.state.base_position[0] = target.position[0]
        self.state.base_position[1] = target.position[1]
        self.state.base_velocity = [0.0, 0.0, 0.0]
        self.state.collision = False
        self.state.sim_time += max(1.0, path_length / 0.55)
        metrics = {
            "target_distance": 0.0,
            "path_length": path_length,
            "rerouted": rerouted,
            "collision": False,
        }
        return SkillResult("success", "target reached with obstacle-aware waypoint path", metrics, "continue", self.get_state())

    def _avoid_obstacle(self, args: dict[str, Any]) -> SkillResult:
        avoid_color = str(args.get("avoid_color", "red"))
        clearance = float(args.get("clearance", 0.75))
        near = [obj for obj in self.state.objects if obj.color == avoid_color and self._distance2(self.state.base_position, obj.position) < clearance]
        if near:
            self.state.base_position[1] += clearance
        self.state.collision = False
        self.state.sim_time += 0.8
        return SkillResult("success", "obstacle clearance restored", {"collision": False}, "continue", self.get_state())

    def _default_obstacle_scene(self) -> list[SceneObject]:
        return [
            SceneObject("green_goal", "marker", [3.0, 0.0, 0.05], 0.2, "green"),
            SceneObject("red_box_1", "box", [1.25, 0.0, 0.25], 0.35, "red"),
            SceneObject("red_box_2", "box", [2.2, -0.35, 0.25], 0.3, "red"),
        ]

    def _find_object(self, color: str) -> SceneObject | None:
        for obj in self.state.objects:
            if obj.color == color:
                return obj
        return None

    def _update_collision(self) -> None:
        xy = self.state.base_position[:2]
        for obj in self.state.objects:
            if obj.kind == "box" and self._distance2(xy, obj.position[:2]) < obj.radius + 0.2:
                self.state.collision = True
                return
        self.state.collision = False

    @staticmethod
    def _distance2(a: list[float], b: list[float]) -> float:
        return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))

    @staticmethod
    def _line_near_circle(start: list[float], end: list[float], center: list[float], radius: float) -> bool:
        sx, sy = start
        ex, ey = end
        cx, cy = center
        dx = ex - sx
        dy = ey - sy
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return math.hypot(cx - sx, cy - sy) <= radius
        t = max(0.0, min(1.0, ((cx - sx) * dx + (cy - sy) * dy) / length_sq))
        nearest = [sx + t * dx, sy + t * dy]
        return math.hypot(cx - nearest[0], cy - nearest[1]) <= radius

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
