"""CLI entry point for Happy Humanoid demos."""

from __future__ import annotations

import argparse
import json
from typing import Iterable

from happy_humanoid.agent.planner import AgentPlanner
from happy_humanoid.isaac.env_registry import make_env
from happy_humanoid.tasks.runner import TaskRunner
from happy_humanoid.tasks.task_library import get_task, scenario_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run closed-loop Happy Humanoid demos.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--goal", help="Natural language task goal.")
    group.add_argument("--task", help="Named task id, e.g. basic_turn_90.")
    group.add_argument("--scenario", choices=["basic", "advanced", "obstacle"], help="Run a predefined scenario.")
    parser.add_argument("--backend", default="fallback", choices=["fallback", "isaac"], help="Simulation backend.")
    parser.add_argument("--env", default="flat", choices=["flat", "rough", "pick_place", "obstacle"], help="Environment spec.")
    parser.add_argument("--device", default="cuda:0", help="Isaac simulation device, e.g. cuda:0 or cpu.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of Isaac vectorized environments.")
    parser.add_argument("--checkpoint", help="TorchScript/RSL-RL policy checkpoint for real Isaac locomotion.")
    parser.add_argument(
        "--policy-format",
        default="torchscript",
        choices=["torchscript", "rsl-rl"],
        help="Policy checkpoint format for real Isaac locomotion.",
    )
    parser.add_argument("--gui", action="store_true", help="Launch Isaac with GUI instead of headless mode.")
    parser.add_argument("--hold-open", action="store_true", help="Keep the Isaac GUI open after each task finishes.")
    parser.add_argument("--smoke", action="store_true", help="Allow zero-action Isaac smoke mode without a policy.")
    parser.add_argument("--smoke-steps", type=int, default=10, help="Number of zero-action steps for Isaac smoke mode.")
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--use-llm", action="store_true", help="Try optional OpenAI-compatible LLM planning first.")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def run_goals(goals: Iterable[tuple[str, str]], args: argparse.Namespace) -> list[dict]:
    results: list[dict] = []
    for task_id, goal in goals:
        env_name = "obstacle" if task_id.startswith("obstacle") or args.scenario == "obstacle" else args.env
        env = make_env(
            env_name,
            backend=args.backend,
            seed=args.seed,
            device=args.device,
            headless=not args.gui,
            num_envs=args.num_envs,
            checkpoint_path=args.checkpoint,
            policy_format=args.policy_format,
            allow_zero_policy=args.smoke,
        )
        if args.backend == "isaac" and args.smoke:
            state = env.smoke_step(args.smoke_steps)
            data = {
                "goal": goal,
                "success": True,
                "attempts": 0,
                "task_id": task_id,
                "summary": {
                    "base_position": state.base_position,
                    "base_rpy": state.base_rpy,
                    "base_velocity": state.base_velocity,
                    "contacts": state.contacts,
                    "collision": state.collision,
                    "sim_time": state.sim_time,
                },
            }
            results.append(data)
            print(f"[PASS] {task_id}: Isaac smoke reset/step/state extraction")
            print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
            env.close()
            continue
        planner = AgentPlanner(use_llm=args.use_llm)
        runner = TaskRunner(env, planner=planner, max_replans=args.max_replans, log_dir=args.log_dir)
        scene = "obstacle" if env_name == "obstacle" else None
        try:
            outcome = runner.run(goal, scene=scene)
            data = outcome.to_dict()
            data["task_id"] = task_id
            results.append(data)
            status = "PASS" if outcome.success else "FAIL"
            print(f"[{status}] {task_id}: {goal}")
            print(json.dumps(outcome.summary, ensure_ascii=False, indent=2))
        finally:
            if args.backend == "isaac" and args.gui and args.hold_open:
                print("Isaac GUI is being held open. Close the window or press Ctrl+C in this terminal to continue.", flush=True)
                env.keep_app_alive()
            env.close()
    return results


def main() -> int:
    args = parse_args()
    if args.scenario:
        goals = list(scenario_tasks(args.scenario).items())
    elif args.task:
        goals = [(args.task, get_task(args.task))]
    else:
        goals = [("custom_goal", args.goal or "平稳起立")]

    results = run_goals(goals, args)
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0 if all(item["success"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
