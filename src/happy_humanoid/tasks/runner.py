"""Closed-loop task runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from happy_humanoid.agent.critic import Critic
from happy_humanoid.agent.planner import AgentPlanner
from happy_humanoid.agent.schemas import SkillResult, TaskPlan
from happy_humanoid.control.affordance import AffordanceScorer
from happy_humanoid.control.skill_base import SkillRegistry, build_default_registry
from happy_humanoid.isaac.state_observer import StateObserver
from happy_humanoid.utils.logger import JsonlLogger
from happy_humanoid.utils.metrics import summarize_run

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class RunOutcome:
    goal: str
    success: bool
    attempts: int
    plan: TaskPlan
    events: list[dict[str, Any]]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "success": self.success,
            "attempts": self.attempts,
            "plan": self.plan.to_dict(),
            "events": list(self.events),
            "summary": dict(self.summary),
        }


class TaskRunner:
    def __init__(
        self,
        env,
        planner: AgentPlanner | None = None,
        registry: SkillRegistry | None = None,
        critic: Critic | None = None,
        max_replans: int = 3,
        log_dir: str | Path = "logs",
        event_callback: EventCallback | None = None,
    ) -> None:
        self.env = env
        self.observer = StateObserver(env)
        self.planner = planner or AgentPlanner()
        self.registry = registry or build_default_registry()
        self.critic = critic or Critic()
        self.affordance = AffordanceScorer()
        self.max_replans = max_replans
        self.logger = JsonlLogger(log_dir)
        self.event_callback = event_callback

    def run(self, goal: str, scene: str | None = None) -> RunOutcome:
        self.env.reset(scene=scene)
        state = self.observer.observe()
        plan = self.planner.plan(goal, state)
        events: list[dict[str, Any]] = []
        attempts = 0

        self._log(events, "plan", {"plan": plan.to_dict(), "state": state.to_dict()})

        while attempts <= self.max_replans:
            failed = False
            for step in plan.steps:
                before = self.observer.observe()
                affordance = self.affordance.score(step.skill, step.args, before)
                self._log(events, "affordance", {"skill": step.skill, "affordance": affordance.to_dict()})

                if not affordance.allowed:
                    result = SkillResult(
                        "unsafe",
                        f"affordance rejected skill {step.skill}: {', '.join(affordance.reasons)}",
                        affordance.to_dict(),
                        "replan",
                        before,
                    )
                    after = before
                else:
                    self._log(events, "exec", {"skill": step.skill, "args": dict(step.args), "status": "running"})
                    result = self.registry.execute(step.skill, self.env, step.args)
                    after = self.observer.observe()

                decision = self.critic.review(step, result, before, after)
                self._log(
                    events,
                    "step",
                    {
                        "step": step.to_dict(),
                        "result": result.to_dict(),
                        "critic": decision.to_dict(),
                        "state": after.to_dict(),
                    },
                )

                if not decision.ok:
                    failed = True
                    attempts += 1
                    if attempts > self.max_replans:
                        summary = summarize_run(events, after)
                        self._log(events, "summary", {"success": False, "attempts": attempts, "summary": summary})
                        return RunOutcome(goal, False, attempts, plan, events, summary)
                    plan = self.planner.repair(goal, plan, step, result, after)
                    self._log(events, "repair_plan", {"attempt": attempts, "plan": plan.to_dict()})
                    break

            if not failed:
                summary = summarize_run(events, self.observer.observe())
                self._log(events, "summary", {"success": True, "attempts": attempts, "summary": summary})
                return RunOutcome(goal, True, attempts, plan, events, summary)

        summary = summarize_run(events, self.observer.observe())
        self._log(events, "summary", {"success": False, "attempts": attempts, "summary": summary})
        return RunOutcome(goal, False, attempts, plan, events, summary)

    def _log(self, events: list[dict[str, Any]], event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, **payload}
        events.append(event)
        self.logger.write(event)
        if self.event_callback is not None:
            self.event_callback(event)
