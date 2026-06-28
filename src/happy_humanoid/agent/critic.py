"""Closed-loop critic that turns execution feedback into decisions."""

from __future__ import annotations

from dataclasses import dataclass

from happy_humanoid.agent.schemas import PlanStep, RobotState, SkillResult
from happy_humanoid.tasks.evaluators import EvaluationResult, evaluate_success_condition


@dataclass
class CriticDecision:
    ok: bool
    reason: str
    evaluation: EvaluationResult
    next_action: str

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "evaluation": self.evaluation.to_dict(),
            "next_action": self.next_action,
        }


class Critic:
    def review(self, step: PlanStep, result: SkillResult, before: RobotState, after: RobotState) -> CriticDecision:
        if result.status == "unsafe":
            evaluation = EvaluationResult(False, {"unsafe": False}, result.reason)
            return CriticDecision(False, result.reason, evaluation, "replan")

        evaluation = evaluate_success_condition(step.success_condition, before, after, result.metrics)
        if result.status == "failed" or not evaluation.ok:
            reason = result.reason or evaluation.reason or f"condition failed: {step.success_condition}"
            return CriticDecision(False, reason, evaluation, "replan")

        return CriticDecision(True, "step completed", evaluation, "continue")
