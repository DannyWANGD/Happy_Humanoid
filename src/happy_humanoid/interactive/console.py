"""Interactive IsaacTwin console for natural-language G1 tasks."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from happy_humanoid.agent.planner import AgentPlanner
from happy_humanoid.isaac.env_registry import make_env
from happy_humanoid.tasks.runner import TaskRunner
from happy_humanoid.utils.replay import read_replay


EXAMPLES = [
    "平稳起立",
    "向前走10步停下",
    "让机器人向左转90度并停下",
    "先慢速向前走，如果速度超过1m/s就立即减速，然后停止",
    "先蹲下，再起立",
    "走到绿色标点，过程中注意避开红色的箱子",
]


@dataclass
class ConsoleConfig:
    backend: str
    env_name: str
    gui: bool
    checkpoint: str | None
    policy_format: str
    device: str
    num_envs: int
    max_replans: int
    log_dir: str
    use_llm: bool
    seed: int


class IsaacTwinConsole:
    def __init__(self, config: ConsoleConfig) -> None:
        self.config = config
        self._env = None
        self._env_key: tuple[Any, ...] | None = None
        self._last_log: Path | None = None

    def run(self) -> int:
        self._print_banner()
        self._print_examples()
        try:
            while True:
                try:
                    text = input("\n请输入任务或命令 > ").strip()
                except EOFError:
                    print()
                    return 0
                if not text:
                    continue
                if text.startswith(":"):
                    if self._handle_command(text):
                        return 0
                    continue
                self._run_goal(text)
        finally:
            self._close_env()

    def _run_goal(self, goal: str) -> None:
        backend, env_name, scene, temporary = self._route_goal(goal)
        if temporary:
            print(f"[ROUTE] 当前任务优先使用 {backend}/{env_name} 兜底演示，保证闭环稳定。")
            env = self._make_env(backend, env_name)
        else:
            env = self._get_env(backend, env_name)

        planner = AgentPlanner(use_llm=self.config.use_llm)
        runner = TaskRunner(
            env,
            planner=planner,
            max_replans=self.config.max_replans,
            log_dir=self.config.log_dir,
            event_callback=self._render_event,
        )
        try:
            outcome = runner.run(goal, scene=scene)
            self._last_log = runner.logger.path
            status = "SUCCESS" if outcome.success else "FAILED"
            print(f"\n[FINAL] {status} log={runner.logger.path}")
        except Exception as exc:
            print(f"\n[ERROR] {type(exc).__name__}: {exc}")
        finally:
            if temporary:
                env.close()

    def _route_goal(self, goal: str) -> tuple[str, str, str | None, bool]:
        text = goal.replace(" ", "").lower()
        obstacle = any(token in text for token in ["绿色", "红色", "障碍", "箱子", "marker", "obstacle"])
        squat = "蹲" in text and "起" in text
        if self.config.backend == "isaac" and squat:
            return "fallback", self.config.env_name, None, True
        if self.config.backend == "isaac" and obstacle:
            env_name = self.config.env_name if self.config.env_name != "obstacle" else "flat"
            return "isaac", env_name, None, False
        env_name = "obstacle" if obstacle else self.config.env_name
        scene = "obstacle" if obstacle else None
        return self.config.backend, env_name, scene, False

    def _handle_command(self, text: str) -> bool:
        parts = text.split()
        cmd = parts[0].lower()
        arg = parts[1].lower() if len(parts) > 1 else ""

        if cmd in {":quit", ":q", ":exit"}:
            return True
        if cmd == ":examples":
            self._print_examples()
            return False
        if cmd == ":status":
            self._print_status()
            return False
        if cmd == ":backend" and arg in {"isaac", "fallback"}:
            self._set_backend(arg)
            return False
        if cmd == ":env" and arg in {"flat", "rough", "obstacle"}:
            self._set_env(arg)
            return False
        if cmd == ":gui" and arg in {"on", "off"}:
            self._set_gui(arg == "on")
            return False
        if cmd == ":replay":
            target = parts[1] if len(parts) > 1 else "latest"
            self._replay(target)
            return False

        print("[HELP] 支持命令：:backend isaac|fallback, :env flat|rough, :gui on|off, :examples, :replay latest, :status, :quit")
        return False

    def _render_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "plan":
            plan = event.get("plan", {}).get("task_plan", {})
            print("\n[PLAN]")
            for idx, step in enumerate(plan.get("steps", []), start=1):
                print(f"{idx}. {step.get('skill')} {_format_args(step.get('args', {}))} -> {step.get('success_condition')}")
        elif event_type == "affordance":
            affordance = event.get("affordance", {})
            print(
                f"\n[AFFORDANCE] {event.get('skill')} "
                f"allowed={affordance.get('allowed')} score={affordance.get('score')} "
                f"reasons={affordance.get('reasons', [])}"
            )
        elif event_type == "exec":
            print(f"\n[EXEC] skill={event.get('skill')} status={event.get('status')} args={event.get('args', {})}")
        elif event_type == "step":
            self._render_step(event)
        elif event_type == "repair_plan":
            plan = event.get("plan", {}).get("task_plan", {})
            print(f"\n[REPAIR] attempt={event.get('attempt')} goal={plan.get('goal')}")
            for idx, step in enumerate(plan.get("steps", []), start=1):
                print(f"{idx}. {step.get('skill')} {_format_args(step.get('args', {}))} -> {step.get('success_condition')}")
        elif event_type == "summary":
            summary = event.get("summary", {})
            print("\n[SUMMARY]")
            print(
                f"success={event.get('success')} repairs={summary.get('repairs')} "
                f"peak_speed={summary.get('peak_speed', summary.get('max_speed'))} "
                f"final_speed={summary.get('final_speed')} collisions={summary.get('collisions')} "
                f"sim_time={summary.get('sim_time')} {_format_summary_extras(summary)}"
            )

    def _render_step(self, event: dict[str, Any]) -> None:
        step = event.get("step", {})
        result = event.get("result", {}).get("skill_result", {})
        critic = event.get("critic", {})
        state = event.get("state", {})
        metrics = result.get("metrics", {})
        print(f"\n[RESULT] skill={step.get('skill')} status={result.get('status')} reason={result.get('reason')}")
        print(f"[METRICS] {_format_args(metrics)}")
        print(
            f"[CRITIC] condition={step.get('success_condition')} "
            f"ok={critic.get('ok')} next={critic.get('next_action')} reason={critic.get('reason')}"
        )
        print(f"[STATE] {_format_state(state)}")

    def _replay(self, target: str) -> None:
        path = self._resolve_replay_path(target)
        if path is None:
            print("[REPLAY] 没有找到日志。请先运行一个任务。")
            return
        events = read_replay(path)
        print(f"\n[REPLAY] {path} events={len(events)}")
        for event in events:
            self._render_event(event)

    def _resolve_replay_path(self, target: str) -> Path | None:
        if target != "latest":
            path = Path(target)
            return path if path.exists() else None
        if self._last_log is not None and self._last_log.exists():
            return self._last_log
        logs = sorted(Path(self.config.log_dir).glob("**/*.jsonl"))
        return logs[-1] if logs else None

    def _get_env(self, backend: str, env_name: str):
        key = self._env_key_for(backend, env_name)
        if self._env is not None and self._env_key == key:
            return self._env
        self._close_env()
        self._env = self._make_env(backend, env_name)
        self._env_key = key
        return self._env

    def _make_env(self, backend: str, env_name: str):
        return make_env(
            env_name,
            backend=backend,
            seed=self.config.seed,
            device=self.config.device,
            headless=not self.config.gui,
            num_envs=self.config.num_envs,
            checkpoint_path=self.config.checkpoint if backend == "isaac" else None,
            policy_format=self.config.policy_format,
            allow_zero_policy=False,
        )

    def _env_key_for(self, backend: str, env_name: str) -> tuple[Any, ...]:
        return (
            backend,
            env_name,
            self.config.gui,
            self.config.checkpoint,
            self.config.policy_format,
            self.config.device,
            self.config.num_envs,
            self.config.seed,
        )

    def _set_backend(self, backend: str) -> None:
        self.config.backend = backend
        self._close_env()
        self._print_status()

    def _set_env(self, env_name: str) -> None:
        self.config.env_name = env_name
        self._close_env()
        self._print_status()

    def _set_gui(self, gui: bool) -> None:
        self.config.gui = gui
        self._close_env()
        self._print_status()

    def _close_env(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._env_key = None

    def _print_banner(self) -> None:
        print("Happy Humanoid IsaacTwin Console")
        self._print_status()

    def _print_status(self) -> None:
        policy = "G1 Flat RSL-RL" if self.config.backend == "isaac" and self.config.checkpoint else "none"
        print(
            f"Backend: {self.config.backend} | Env: {self.config.env_name} | "
            f"GUI: {'on' if self.config.gui else 'off'} | Policy: {policy}"
        )

    @staticmethod
    def _print_examples() -> None:
        print("\n[EXAMPLES]")
        for item in EXAMPLES:
            print(f"- {item}")


def _format_args(args: dict[str, Any]) -> str:
    if not args:
        return "{}"
    return " ".join(f"{key}={value}" for key, value in args.items())


def _format_state(state: dict[str, Any]) -> str:
    pos = state.get("base_position", [0.0, 0.0, 0.0])
    rpy = state.get("base_rpy", [0.0, 0.0, 0.0])
    vel = state.get("base_velocity", [0.0, 0.0, 0.0])
    speed = math.hypot(float(vel[0]), float(vel[1])) if len(vel) >= 2 else 0.0
    return (
        f"pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) "
        f"rpy=({math.degrees(rpy[0]):.1f}deg, {math.degrees(rpy[1]):.1f}deg, {math.degrees(rpy[2]):.1f}deg) "
        f"speed={speed:.2f}m/s collision={state.get('collision')} flags={state.get('safety_flags', [])}"
    )


def _format_summary_extras(summary: dict[str, Any]) -> str:
    keys = [
        "yaw_error_deg",
        "target_yaw_deg",
        "steps_completed",
        "distance",
        "target_distance",
        "path_length",
        "rerouted",
        "min_obstacle_distance",
    ]
    extras = {key: summary[key] for key in keys if key in summary}
    return _format_args(extras) if extras else ""


def _default_checkpoint() -> str:
    return str(Path(".pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt").resolve())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Happy Humanoid IsaacTwin console.")
    parser.add_argument("--backend", default="isaac", choices=["isaac", "fallback"])
    parser.add_argument("--env", default="flat", choices=["flat", "rough", "obstacle"])
    parser.add_argument("--checkpoint", default=_default_checkpoint())
    parser.add_argument("--policy-format", default="rsl-rl", choices=["torchscript", "rsl-rl"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    gui_group = parser.add_mutually_exclusive_group()
    gui_group.add_argument("--gui", dest="gui", action="store_true")
    gui_group.add_argument("--no-gui", dest="gui", action="store_false")
    parser.set_defaults(gui=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = ConsoleConfig(
        backend=args.backend,
        env_name=args.env,
        gui=args.gui,
        checkpoint=args.checkpoint,
        policy_format=args.policy_format,
        device=args.device,
        num_envs=args.num_envs,
        max_replans=args.max_replans,
        log_dir=args.log_dir,
        use_llm=args.use_llm,
        seed=args.seed,
    )
    return IsaacTwinConsole(config).run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
