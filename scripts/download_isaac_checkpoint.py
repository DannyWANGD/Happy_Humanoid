"""Download official Isaac Lab pretrained checkpoints when available.

Run with scripts/isaac_env.sh so Isaac/Omniverse client settings are available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download an official Isaac Lab checkpoint.")
    parser.add_argument("--workflow", default="rsl_rl", choices=["rsl_rl", "rl_games", "sb3", "skrl"])
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Task id to try. Can be repeated.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = args.task or [
        "Isaac-Velocity-Flat-G1-v0",
        "Isaac-Velocity-Rough-G1-v0",
        "Isaac-Velocity-Flat-G1-Play-v0",
        "Isaac-Velocity-Rough-G1-Play-v0",
    ]

    app = AppLauncher({"headless": True}).app
    results: list[dict[str, object]] = []
    try:
        import isaaclab_tasks  # noqa: F401
        import isaaclab_tasks.manager_based.locomotion.velocity.config.g1  # noqa: F401
        from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

        for task in tasks:
            train_task = task.replace("-Play", "")
            path = get_published_pretrained_checkpoint(args.workflow, train_task)
            ok = bool(path and Path(path).exists())
            results.append({"task": task, "train_task": train_task, "path": path, "exists": ok})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            if ok:
                return 0
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
