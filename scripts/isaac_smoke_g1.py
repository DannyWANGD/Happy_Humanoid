"""Reset and step a real Isaac Lab G1 environment.

This smoke test intentionally uses a zero-action policy unless a checkpoint is
provided. It validates Isaac startup, gym.make, reset, command writing, step,
and state extraction; it does not claim to produce stable walking.
"""

from __future__ import annotations

import argparse
import json

from happy_humanoid.isaac.isaac_lab_backend import IsaacLabG1Backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test an Isaac Lab G1 task.")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-G1-v0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--checkpoint")
    parser.add_argument("--policy-format", default="torchscript", choices=["torchscript", "rsl-rl"])
    parser.add_argument("--vx", type=float, default=0.0, help="Base forward velocity command in m/s.")
    parser.add_argument("--vy", type=float, default=0.0, help="Base lateral velocity command in m/s.")
    parser.add_argument("--yaw-rate", type=float, default=0.0, help="Base yaw-rate command in rad/s.")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-open", action="store_true", help="Keep the Isaac GUI open after the scripted steps finish.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    backend = IsaacLabG1Backend(
        task_id=args.task,
        device=args.device,
        headless=not args.gui,
        num_envs=args.num_envs,
        checkpoint_path=args.checkpoint,
        policy_format=args.policy_format,
        allow_zero_policy=args.checkpoint is None,
    )
    try:
        backend.reset()
        backend.set_velocity_command(args.vx, args.vy, args.yaw_rate, max(args.steps * 0.02, 0.2))
        state = backend.smoke_step(args.steps)
        backend.set_velocity_command(0.0, 0.0, 0.0, 0.2)
        summary = {
            "task": args.task,
            "steps": args.steps,
            "command": {"vx": args.vx, "vy": args.vy, "yaw_rate": args.yaw_rate},
            "uses_checkpoint_policy": args.checkpoint is not None,
            "base_position": state.base_position,
            "base_rpy": state.base_rpy,
            "base_velocity": state.base_velocity,
            "contacts": state.contacts,
            "collision": state.collision,
            "safety_flags": state.safety_flags,
            "sim_time": state.sim_time,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.gui and args.hold_open:
            print("Isaac GUI is being held open. Close the window or press Ctrl+C in this terminal to exit.", flush=True)
            backend.keep_app_alive()
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
