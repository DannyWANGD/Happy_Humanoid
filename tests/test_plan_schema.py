from happy_humanoid.agent.fallback_planner import FallbackPlanner
from happy_humanoid.agent.schemas import PlanValidationError, TaskPlan


def test_task_plan_schema_roundtrip():
    plan = TaskPlan.from_dict(
        {
            "task_plan": {
                "goal": "让机器人向左转90度并停下",
                "steps": [
                    {
                        "skill": "turn_yaw",
                        "args": {"angle_deg": 90, "direction": "left"},
                        "success_condition": "abs(yaw_error_deg) < 8",
                        "fallback": "stop_and_replan",
                    }
                ],
            }
        }
    )

    assert plan.goal
    assert plan.steps[0].skill == "turn_yaw"
    assert TaskPlan.from_dict(plan.to_dict()).steps[0].args["angle_deg"] == 90


def test_task_plan_rejects_empty_steps():
    try:
        TaskPlan.from_dict({"task_plan": {"goal": "x", "steps": []}})
    except PlanValidationError:
        return
    raise AssertionError("expected PlanValidationError")


def test_fallback_planner_maps_obstacle_goal():
    plan = FallbackPlanner().plan("走到绿色标点，过程中注意避开红色的箱子")
    assert plan.steps[0].skill == "navigate_to_marker"
    assert "collision" in plan.steps[0].success_condition
