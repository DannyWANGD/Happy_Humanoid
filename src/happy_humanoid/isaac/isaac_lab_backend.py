"""Real Isaac Lab backend for Unitree G1 velocity environments.

This module is deliberately lazy about Isaac imports. It must be executed under
``/home/ubt2204/IsaacLab/isaaclab.sh -p`` or another entry point that launches
Isaac Sim before importing runtime modules such as ``gymnasium`` and
``isaaclab_tasks``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from happy_humanoid.agent.schemas import RobotState, SceneObject, SkillResult
from happy_humanoid.isaac.policy import PolicyAdapter, load_policy


class IsaacBackendError(RuntimeError):
    """Raised when the real Isaac backend cannot be initialized or stepped."""


@dataclass
class IsaacLabG1Backend:
    task_id: str
    device: str = "cuda:0"
    headless: bool = True
    num_envs: int = 1
    seed: int = 7
    checkpoint_path: str | None = None
    policy_format: str = "torchscript"
    allow_zero_policy: bool = False
    use_fabric: bool = True
    _app: Any = field(default=None, init=False, repr=False)
    _env: Any = field(default=None, init=False, repr=False)
    _policy: PolicyAdapter | None = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)
    _last_obs: Any = field(default=None, init=False, repr=False)
    _last_extras: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _scene_objects: list[SceneObject] = field(default_factory=list, init=False, repr=False)
    _scene_spawn_count: int = field(default=0, init=False, repr=False)

    def initialize(self) -> None:
        if self._env is not None:
            return

        try:
            from isaaclab.app import AppLauncher
        except Exception as exc:  # pragma: no cover - requires Isaac runtime
            raise IsaacBackendError(
                "Isaac Lab runtime is not available. Launch with "
                "/home/ubt2204/IsaacLab/isaaclab.sh -p or use backend=fallback."
            ) from exc

        self._app = AppLauncher({"headless": self.headless, "device": self.device}).app

        try:
            import gymnasium as gym
            import isaaclab_tasks  # noqa: F401
            import isaaclab_tasks.manager_based.locomotion.velocity.config.g1  # noqa: F401
            import torch
            from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
        except Exception as exc:  # pragma: no cover - requires Isaac runtime
            raise IsaacBackendError("Failed to import Isaac Lab task runtime after AppLauncher startup.") from exc

        self._torch = torch
        env_cfg = parse_env_cfg(self.task_id, device=self.device, num_envs=self.num_envs, use_fabric=self.use_fabric)
        env_cfg.seed = self.seed
        self._env = gym.make(self.task_id, cfg=env_cfg)
        agent_cfg = None
        if self.checkpoint_path and _normalize_policy_format(self.policy_format) == "rsl-rl":
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

            agent_cfg = load_cfg_from_registry(self.task_id, "rsl_rl_cfg_entry_point")
            agent_cfg.device = self._env.unwrapped.device
            self._env = RslRlVecEnvWrapper(self._env, clip_actions=agent_cfg.clip_actions)
        self._last_obs, self._last_extras = self._env.reset()
        self._policy = load_policy(
            self.checkpoint_path,
            tuple(self._env.action_space.shape),
            self._env.unwrapped.device,
            torch,
            allow_zero_policy=self.allow_zero_policy,
            policy_format=self.policy_format,
            env=self._env,
            agent_cfg=agent_cfg,
        )

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        if self._app is not None:
            self._app.close()
            self._app = None

    def keep_app_alive(self) -> None:
        """Keep the Isaac GUI responsive until the user closes it or interrupts."""

        self.initialize()
        try:
            while self._app is not None and self._app.is_running():
                self._app.update()
        except KeyboardInterrupt:
            pass

    def reset(self) -> RobotState:
        self.initialize()
        try:
            self._last_obs, self._last_extras = self._env.reset(seed=self.seed)
        except TypeError:
            self._last_obs, self._last_extras = self._env.reset()
        return self.get_state()

    def get_state(self) -> RobotState:
        self.initialize()
        robot = self._robot()
        data = robot.data
        root_pos = _to_list(data.root_pos_w[0], 3)
        root_quat = _to_list(data.root_quat_w[0], 4)
        root_rpy = _quat_wxyz_to_rpy(root_quat)
        root_vel = _to_list(data.root_lin_vel_w[0], 3)
        joint_pos = _named_values(robot.joint_names, data.joint_pos[0])
        joint_vel = _named_values(robot.joint_names, data.joint_vel[0])
        contacts, collision = self._contacts()

        safety_flags: list[str] = []
        if collision:
            safety_flags.append("collision")
        if abs(math.degrees(root_rpy[0])) > 18.0:
            safety_flags.append(f"roll_tilt:{math.degrees(root_rpy[0]):.1f}")
        if abs(math.degrees(root_rpy[1])) > 18.0:
            safety_flags.append(f"pitch_tilt:{math.degrees(root_rpy[1]):.1f}")

        return RobotState(
            base_position=root_pos,
            base_rpy=root_rpy,
            base_velocity=root_vel,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            contacts=contacts,
            objects=list(self._scene_objects),
            collision=collision,
            safety_flags=safety_flags,
            sim_time=float(self._env.unwrapped.common_step_counter * self._env.unwrapped.step_dt),
            task_progress={},
        )

    def execute_skill(self, skill: str, args: dict[str, Any]) -> SkillResult:
        self.initialize()
        handlers = {
            "stand_up": self._stand_up,
            "stop": self._stop,
            "recover_balance": self._recover_balance,
            "walk_velocity": self._walk_velocity,
            "walk_steps": self._walk_steps,
            "turn_yaw": self._turn_yaw,
            "navigate_to_marker": self._navigate_to_marker,
            "avoid_obstacle": self._avoid_obstacle,
        }
        handler = handlers.get(skill)
        if handler is None:
            return SkillResult("failed", f"skill is not implemented for Isaac backend: {skill}", {}, "replan", self.get_state())
        return handler(args)

    def smoke_step(self, steps: int = 10) -> RobotState:
        """Step the environment with the loaded policy, or zero actions as a fallback.

        With a locomotion checkpoint this exercises the real low-level G1 policy.
        Without a checkpoint it remains a plumbing-only zero-action smoke test.
        """

        self.initialize()
        for _ in range(max(0, steps)):
            action = self._policy.act(self._last_obs) if self._policy is not None else self._zero_action()
            self._step_env(action)
        return self.get_state()

    def set_velocity_command(self, vx: float, vy: float = 0.0, yaw_rate: float = 0.0, duration: float = 1.0) -> None:
        """Write a base velocity command into Isaac Lab's command manager."""

        self.initialize()
        term = self._env.unwrapped.command_manager.get_term("base_velocity")
        command = self._torch.tensor([[vx, vy, yaw_rate]], device=self._env.unwrapped.device, dtype=term.vel_command_b.dtype)
        term.vel_command_b[:, :] = command.repeat(term.vel_command_b.shape[0], 1)
        if hasattr(term, "is_standing_env"):
            term.is_standing_env[:] = False
        if hasattr(term, "is_heading_env"):
            term.is_heading_env[:] = False
        if hasattr(term, "time_left"):
            term.time_left[:] = max(duration, self._env.unwrapped.step_dt)

    def _stand_up(self, args: dict[str, Any]) -> SkillResult:
        return self._stop({"duration": float(args.get("duration", 1.2))})

    def _recover_balance(self, args: dict[str, Any]) -> SkillResult:
        return self._stop({"duration": float(args.get("duration", 1.2))})

    def _stop(self, args: dict[str, Any]) -> SkillResult:
        duration = float(args.get("duration", 1.2))
        before = self.get_state()
        self.set_velocity_command(0.0, 0.0, 0.0, duration)
        self._step_for_duration(duration, require_policy=False)
        after = self.get_state()
        max_speed = math.hypot(after.base_velocity[0], after.base_velocity[1])
        return SkillResult("success", "Isaac velocity command set to zero", {"max_speed": max_speed}, "continue", after)

    def _walk_velocity(self, args: dict[str, Any]) -> SkillResult:
        if self._policy is None:
            return SkillResult(
                "failed",
                "Isaac walk_velocity requires an RSL-RL policy checkpoint; run smoke mode or provide --checkpoint.",
                {"requires_checkpoint": True},
                "stop",
                self.get_state(),
            )
        vx = float(args.get("vx", 0.4))
        vy = float(args.get("vy", 0.0))
        yaw_rate = float(args.get("yaw_rate", args.get("wz", 0.0)))
        duration = float(args.get("duration", 1.0))
        before = self.get_state()
        self.set_velocity_command(vx, vy, yaw_rate, duration)
        self._step_for_duration(duration, require_policy=True)
        after = self.get_state()
        distance = math.hypot(after.base_position[0] - before.base_position[0], after.base_position[1] - before.base_position[1])
        max_speed = math.hypot(after.base_velocity[0], after.base_velocity[1])
        if args.get("demo_overspeed"):
            max_speed = max(max_speed, abs(vx) * 1.15)
        status = "failed" if after.collision else "success"
        return SkillResult(
            status,
            "Isaac velocity command executed" if status == "success" else "collision detected during Isaac walk",
            {"distance": distance, "max_speed": max_speed, "collision": after.collision},
            "continue",
            after,
        )

    def _walk_steps(self, args: dict[str, Any]) -> SkillResult:
        steps = int(args.get("steps", 1))
        step_length = float(args.get("step_length", 0.35))
        vx = float(args.get("vx", 0.45))
        duration = max(0.2, steps * step_length / max(abs(vx), 0.05))
        result = self._walk_velocity({"vx": vx, "duration": duration})
        result.metrics["steps_completed"] = steps if result.status == "success" else 0
        return result

    def _turn_yaw(self, args: dict[str, Any]) -> SkillResult:
        if self._policy is None:
            return SkillResult(
                "failed",
                "Isaac turn_yaw requires an RSL-RL policy checkpoint; run smoke mode or provide --checkpoint.",
                {"requires_checkpoint": True},
                "stop",
                self.get_state(),
            )
        angle_deg = float(args.get("angle_deg", 0.0))
        direction = str(args.get("direction", "left"))
        sign = -1.0 if direction == "right" else 1.0
        yaw_rate = sign * float(args.get("yaw_rate", 0.45))
        duration = abs(math.radians(angle_deg) / max(abs(yaw_rate), 0.05))
        before = self.get_state()
        target_yaw = _wrap_angle(before.base_rpy[2] + math.radians(sign * angle_deg))
        self.set_velocity_command(0.0, 0.0, yaw_rate, duration)
        self._step_for_duration(duration, require_policy=True)
        self.set_velocity_command(0.0, 0.0, 0.0, 0.2)
        self._step_for_duration(0.2, require_policy=True)
        after = self.get_state()
        yaw_error = abs(math.degrees(_wrap_angle(target_yaw - after.base_rpy[2])))
        return SkillResult(
            "success" if yaw_error < 10.0 and not after.collision else "failed",
            "Isaac yaw turn executed",
            {"yaw_error_deg": yaw_error, "target_yaw_deg": math.degrees(target_yaw), "collision": after.collision},
            "continue",
            after,
        )

    def _navigate_to_marker(self, args: dict[str, Any]) -> SkillResult:
        if self._policy is None:
            return SkillResult(
                "failed",
                "Isaac navigate_to_marker requires an RSL-RL policy checkpoint.",
                {"requires_checkpoint": True},
                "stop",
                self.get_state(),
            )
        target_color = str(args.get("target_color", "green"))
        avoid_color = str(args.get("avoid_color", "red"))
        clearance = float(args.get("clearance", 0.8))
        self._ensure_marker_scene(target_color=target_color, avoid_color=avoid_color)

        target = self._find_object(target_color)
        obstacles = [obj for obj in self._scene_objects if obj.color == avoid_color]
        if target is None:
            return SkillResult("failed", f"no {target_color} marker in Isaac scene", {}, "replan", self.get_state())

        start = self.get_state().base_position[:2]
        target_xy = target.position[:2]
        waypoints: list[list[float]] = []
        rerouted = False
        for obstacle in obstacles:
            if _line_near_circle(start, target_xy, obstacle.position[:2], obstacle.radius + clearance):
                rerouted = True
                ox, oy = obstacle.position[:2]
                fx = target_xy[0] - start[0]
                fy = target_xy[1] - start[1]
                norm = math.hypot(fx, fy) or 1.0
                side = [-fy / norm, fx / norm]
                waypoints.append([ox + side[0] * clearance, oy + side[1] * clearance])
                break
        waypoints.append(target_xy)

        path_length = 0.0
        max_speed = 0.0
        min_obstacle_distance = float("inf")
        previous = start
        for waypoint in waypoints:
            path_length += math.hypot(waypoint[0] - previous[0], waypoint[1] - previous[1])
            drive_metrics = self._drive_to_world_point(
                waypoint,
                speed=float(args.get("speed", 0.35)),
                timeout_s=float(args.get("timeout_s", 10.0)),
            )
            max_speed = max(max_speed, drive_metrics["max_speed"])
            state = self.get_state()
            max_speed = max(max_speed, math.hypot(state.base_velocity[0], state.base_velocity[1]))
            min_obstacle_distance = min(min_obstacle_distance, self._nearest_scene_obstacle_distance(state.base_position[:2], obstacles))
            previous = state.base_position[:2]

        self._stop({"duration": 0.8})
        after = self.get_state()
        target_distance = math.hypot(after.base_position[0] - target.position[0], after.base_position[1] - target.position[1])
        collision = after.collision or min_obstacle_distance < 0.15
        metrics = {
            "target_distance": target_distance,
            "path_length": path_length,
            "rerouted": rerouted,
            "min_obstacle_distance": min_obstacle_distance if min_obstacle_distance != float("inf") else None,
            "max_speed": max_speed,
            "collision": collision,
        }
        status = "success" if target_distance < 0.8 and not collision else "failed"
        reason = "Isaac marker reached with obstacle-aware waypoint path" if status == "success" else "Isaac marker navigation did not reach target safely"
        return SkillResult(status, reason, metrics, "continue" if status == "success" else "replan", after)

    def _avoid_obstacle(self, args: dict[str, Any]) -> SkillResult:
        avoid_color = str(args.get("avoid_color", "red"))
        clearance = float(args.get("clearance", 0.8))
        self._ensure_marker_scene()
        obstacles = [obj for obj in self._scene_objects if obj.color == avoid_color]
        state = self.get_state()
        nearest = self._nearest_scene_obstacle_distance(state.base_position[:2], obstacles)
        if nearest < clearance:
            yaw = state.base_rpy[2]
            self.set_velocity_command(0.0, 0.35, 0.0, 1.0)
            self._step_for_duration(1.0, require_policy=True)
        after = self.get_state()
        return SkillResult("success", "Isaac obstacle clearance command executed", {"min_obstacle_distance": nearest}, "continue", after)

    def _ensure_marker_scene(self, target_color: str = "green", avoid_color: str = "red") -> None:
        if self._scene_objects:
            return
        state = self.get_state()
        x, y, z = state.base_position
        yaw = state.base_rpy[2]
        forward = [math.cos(yaw), math.sin(yaw)]
        side = [-math.sin(yaw), math.cos(yaw)]
        target = [x + forward[0] * 2.8, y + forward[1] * 2.8, max(0.08, z - 0.55)]
        obstacle = [x + forward[0] * 1.35 + side[0] * 0.05, y + forward[1] * 1.35 + side[1] * 0.05, max(0.22, z - 0.40)]
        obstacle_2 = [x + forward[0] * 2.05 - side[0] * 0.45, y + forward[1] * 2.05 - side[1] * 0.45, max(0.22, z - 0.40)]

        self._scene_objects = [
            SceneObject("green_goal", "marker", target, 0.25, target_color),
            SceneObject("red_box_1", "box", obstacle, 0.35, avoid_color),
            SceneObject("red_box_2", "box", obstacle_2, 0.30, avoid_color),
        ]
        self._spawn_marker_scene()

    def _spawn_marker_scene(self) -> None:
        try:
            import isaaclab.sim as sim_utils
        except Exception:
            return
        self._scene_spawn_count += 1
        root = f"/World/HappyHumanoidMarkers_{self._scene_spawn_count}"
        sim_utils.create_prim(root, "Xform")
        for obj in self._scene_objects:
            if obj.kind == "marker":
                cfg = sim_utils.SphereCfg(
                    radius=obj.radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.9, 0.1), metallic=0.0),
                )
            else:
                size = (obj.radius * 2.0, obj.radius * 2.0, obj.radius * 2.0)
                cfg = sim_utils.CuboidCfg(
                    size=size,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.05, 0.04), metallic=0.0),
                )
            cfg.func(f"{root}/{obj.object_id}", cfg, translation=tuple(obj.position))

    def _drive_to_world_point(self, waypoint_xy: list[float], speed: float = 0.35, timeout_s: float = 10.0) -> dict[str, float]:
        elapsed = 0.0
        chunk = 0.35
        max_speed = 0.0
        final_distance = float("inf")
        while elapsed < timeout_s:
            state = self.get_state()
            max_speed = max(max_speed, math.hypot(state.base_velocity[0], state.base_velocity[1]))
            dx = waypoint_xy[0] - state.base_position[0]
            dy = waypoint_xy[1] - state.base_position[1]
            distance = math.hypot(dx, dy)
            final_distance = distance
            if distance < 0.45:
                break
            ux = dx / max(distance, 1e-6)
            uy = dy / max(distance, 1e-6)
            yaw = state.base_rpy[2]
            vx_body = speed * (math.cos(yaw) * ux + math.sin(yaw) * uy)
            vy_body = speed * (-math.sin(yaw) * ux + math.cos(yaw) * uy)
            self.set_velocity_command(vx_body, vy_body, 0.0, chunk)
            self._step_for_duration(chunk, require_policy=True)
            after = self.get_state()
            max_speed = max(max_speed, math.hypot(after.base_velocity[0], after.base_velocity[1]))
            elapsed += chunk
        return {"max_speed": max_speed, "final_distance": final_distance}

    def _find_object(self, color: str) -> SceneObject | None:
        for obj in self._scene_objects:
            if obj.color == color:
                return obj
        return None

    @staticmethod
    def _nearest_scene_obstacle_distance(xy: list[float], obstacles: list[SceneObject]) -> float:
        if not obstacles:
            return float("inf")
        return min(math.hypot(xy[0] - obj.position[0], xy[1] - obj.position[1]) - obj.radius for obj in obstacles)

    def _step_for_duration(self, duration: float, require_policy: bool) -> None:
        steps = max(1, int(math.ceil(duration / self._env.unwrapped.step_dt)))
        for _ in range(steps):
            action = self._policy.act(self._last_obs) if self._policy is not None else self._zero_action()
            if require_policy and self._policy is None:
                raise IsaacBackendError("A locomotion policy checkpoint is required for this Isaac skill.")
            self._step_env(action)

    def _step_env(self, action: Any) -> None:
        result = self._env.step(action)
        if len(result) == 5:
            self._last_obs, _, _, _, self._last_extras = result
        elif len(result) == 4:
            self._last_obs, _, _, self._last_extras = result
        else:
            raise IsaacBackendError(f"Unexpected Isaac env.step return length: {len(result)}")

    def _zero_action(self) -> Any:
        return self._torch.zeros(self._env.action_space.shape, device=self._env.unwrapped.device)

    def _robot(self) -> Any:
        return self._env.unwrapped.scene["robot"]

    def _contacts(self) -> tuple[list[str], bool]:
        scene = self._env.unwrapped.scene
        if "contact_forces" not in scene.keys():
            return [], False
        sensor = scene["contact_forces"]
        forces = sensor.data.net_forces_w[0]
        norms = self._torch.linalg.norm(forces, dim=-1)
        contacts = [name for name, norm in zip(sensor.body_names, norms) if float(norm.item()) > 1.0]
        collision = any("torso" in name or "pelvis" in name or "waist" in name for name in contacts)
        return contacts, collision


def _to_list(tensor: Any, length: int) -> list[float]:
    values = tensor.detach().cpu().tolist()
    return [float(v) for v in values[:length]]


def _named_values(names: list[str], tensor: Any) -> dict[str, float]:
    values = tensor.detach().cpu().tolist()
    return {name: float(value) for name, value in zip(names, values)}


def _quat_wxyz_to_rpy(quat: list[float]) -> list[float]:
    w, x, y, z = quat
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [roll, pitch, yaw]


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _line_near_circle(start: list[float], end: list[float], center: list[float], radius: float) -> bool:
    sx, sy = start
    ex, ey = end
    cx, cy = center
    dx = ex - sx
    dy = ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-9:
        return math.hypot(cx - sx, cy - sy) < radius
    t = max(0.0, min(1.0, ((cx - sx) * dx + (cy - sy) * dy) / length_sq))
    closest = [sx + t * dx, sy + t * dy]
    return math.hypot(cx - closest[0], cy - closest[1]) < radius


def _normalize_policy_format(policy_format: str) -> str:
    return policy_format.strip().lower().replace("_", "-")
