"""Prompt templates for optional LLM planning."""

SYSTEM_PROMPT = """You are a robotics planning agent for Unitree G1 in Isaac Lab.
Return only JSON with task_plan.goal and task_plan.steps.
Use high-level safe skills, never direct motor commands."""

PLAN_SCHEMA_HINT = """
Available skills:
- stand_up
- stop
- turn_yaw
- walk_velocity
- walk_steps
- squat
- recover_balance
- navigate_to_marker
- avoid_obstacle

Each step needs: skill, args, success_condition, fallback.
"""


def build_planning_prompt(goal: str, state_json: str) -> str:
    return f"{SYSTEM_PROMPT}\n{PLAN_SCHEMA_HINT}\nGoal: {goal}\nCurrent state:\n{state_json}"
