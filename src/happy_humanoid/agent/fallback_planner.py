"""Deterministic planner used for reliable demos and tests."""

from __future__ import annotations

from .schemas import PlanStep, RobotState, SkillResult, TaskPlan


class FallbackPlanner:
    """Rule-based planner that mirrors the intended LLM JSON contract."""

    def plan(self, goal: str, state: RobotState | None = None) -> TaskPlan:
        text = goal.replace(" ", "").lower()
        steps: list[PlanStep]

        if self._is_obstacle_goal(text):
            steps = [
                PlanStep(
                    skill="navigate_to_marker",
                    args={"target_color": "green", "avoid_color": "red", "clearance": 0.65},
                    success_condition="target_distance < 0.5 and collision == false",
                    fallback="reroute_around_obstacle",
                )
            ]
        elif "蹲" in text and "起" in text:
            steps = [
                PlanStep("squat", {"depth": 0.25, "duration": 1.2}, "height < 0.65", "recover_balance"),
                PlanStep("stand_up", {"duration": 1.0}, "stable", "recover_balance"),
            ]
        elif "速度超过" in text or "减速" in text or "1m/s" in text:
            steps = [
                PlanStep(
                    "walk_velocity",
                    {"vx": 1.2, "duration": 2.0, "demo_overspeed": True},
                    "distance > 1.0 and max_speed <= 1.0",
                    "reduce_speed_and_retry",
                ),
                PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
            ]
        elif "10步" in text or "十步" in text:
            steps = [
                PlanStep("walk_steps", {"steps": 10, "step_length": 0.35}, "steps_completed >= 10", "stop_and_replan"),
                PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
            ]
        elif "左转" in text or "右转" in text or "90" in text:
            direction = "right" if "右" in text else "left"
            steps = [
                PlanStep(
                    "turn_yaw",
                    {"angle_deg": 90.0, "direction": direction},
                    "abs(yaw_error_deg) < 8",
                    "stop_and_replan",
                ),
                PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
            ]
        elif "起立" in text or "站" in text:
            steps = [PlanStep("stand_up", {"duration": 1.0}, "stable", "recover_balance")]
        else:
            steps = [
                PlanStep("stand_up", {"duration": 1.0}, "stable", "recover_balance"),
                PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
            ]

        return TaskPlan(goal=goal, steps=steps, metadata={"planner": "fallback"})

    def repair(
        self,
        goal: str,
        failed_plan: TaskPlan,
        failed_step: PlanStep,
        result: SkillResult,
        state: RobotState,
    ) -> TaskPlan:
        reason = f"{result.reason} {result.metrics}".lower()

        if "max_speed" in reason or "overspeed" in reason or failed_step.fallback == "reduce_speed_and_retry":
            return TaskPlan(
                goal=f"{goal} | repair: reduce speed",
                steps=[
                    PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
                    PlanStep(
                        "walk_velocity",
                        {"vx": 0.55, "duration": 3.0},
                        "distance > 1.0 and max_speed <= 1.0",
                        "stop_and_replan",
                    ),
                    PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan"),
                ],
                metadata={"planner": "fallback", "repair": "reduce_speed"},
            )

        if "tilt" in reason or "roll" in reason or "pitch" in reason:
            return TaskPlan(
                goal=f"{goal} | repair: recover balance",
                steps=[
                    PlanStep("recover_balance", {}, "stable", "stop_and_replan"),
                    failed_step,
                ],
                metadata={"planner": "fallback", "repair": "recover_balance"},
            )

        if "collision" in reason or "target_distance" in reason or failed_step.fallback == "reroute_around_obstacle":
            return TaskPlan(
                goal=f"{goal} | repair: reroute",
                steps=[
                    PlanStep(
                        "avoid_obstacle",
                        {"avoid_color": "red", "clearance": 0.75},
                        "collision == false",
                        "stop_and_replan",
                    ),
                    PlanStep(
                        "navigate_to_marker",
                        {"target_color": "green", "avoid_color": "red", "clearance": 0.75},
                        "target_distance < 0.5 and collision == false",
                        "stop_and_replan",
                    ),
                ],
                metadata={"planner": "fallback", "repair": "reroute"},
            )

        return TaskPlan(
            goal=f"{goal} | repair: stop safely",
            steps=[PlanStep("stop", {}, "max_speed <= 0.1", "stop_and_replan")],
            metadata={"planner": "fallback", "repair": "safe_stop"},
        )

    @staticmethod
    def _is_obstacle_goal(text: str) -> bool:
        return any(token in text for token in ["绿色", "红色", "障碍", "箱子", "marker", "obstacle"])
