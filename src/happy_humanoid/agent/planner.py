"""Planner facade: optional LLM first, deterministic fallback always."""

from __future__ import annotations

import json

from .fallback_planner import FallbackPlanner
from .llm_client import LLMClient
from .prompts import build_planning_prompt
from .schemas import PlanStep, PlanValidationError, RobotState, SkillResult, TaskPlan


class AgentPlanner:
    def __init__(self, use_llm: bool = False, llm_client: LLMClient | None = None) -> None:
        self.fallback = FallbackPlanner()
        self.llm_client = llm_client or LLMClient()
        self.use_llm = use_llm

    def plan(self, goal: str, state: RobotState | None = None) -> TaskPlan:
        state = state or RobotState()
        if self.use_llm and self.llm_client.enabled:
            prompt = build_planning_prompt(goal, json.dumps(state.to_dict(), ensure_ascii=False))
            data = self.llm_client.complete_json(prompt)
            if data is not None:
                try:
                    plan = TaskPlan.from_dict(data)
                    plan.metadata.setdefault("planner", "llm")
                    return plan
                except PlanValidationError:
                    pass
        return self.fallback.plan(goal, state)

    def repair(
        self,
        goal: str,
        failed_plan: TaskPlan,
        failed_step: PlanStep,
        result: SkillResult,
        state: RobotState,
    ) -> TaskPlan:
        return self.fallback.repair(goal, failed_plan, failed_step, result, state)
