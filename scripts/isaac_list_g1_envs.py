"""List Isaac Lab task ids that mention Unitree/G1.

Run through scripts/isaac_env.sh so AppLauncher starts before task imports.
"""

from __future__ import annotations

from isaaclab.app import AppLauncher


REQUIRED_TASKS = (
    "Isaac-Velocity-Flat-G1-v0",
    "Isaac-Velocity-Rough-G1-v0",
)


def main() -> int:
    app = AppLauncher({"headless": True}).app
    status = 1
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        import isaaclab_tasks.manager_based.locomotion.velocity.config.g1  # noqa: F401

        env_ids = sorted(
            spec.id
            for spec in gym.envs.registry.values()
            if "G1" in spec.id or "Unitree" in spec.id
        )
        for env_id in env_ids:
            print(env_id, flush=True)
        missing = [task for task in REQUIRED_TASKS if task not in gym.envs.registry]
        if missing:
            print(f"Missing required G1 task ids: {missing}", flush=True)
            status = 1
        else:
            print("Required G1 velocity task ids are registered.", flush=True)
            status = 0
    finally:
        app.close()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
