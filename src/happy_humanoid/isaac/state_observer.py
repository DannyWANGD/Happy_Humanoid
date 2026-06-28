"""State observer that exposes simulator state to the agent."""

from __future__ import annotations

from happy_humanoid.agent.schemas import RobotState


class StateObserver:
    def __init__(self, env) -> None:
        self.env = env

    def observe(self) -> RobotState:
        return self.env.get_state()

    def summarize_for_prompt(self) -> dict:
        state = self.observe()
        return {
            "base_position": state.base_position,
            "base_rpy": state.base_rpy,
            "base_velocity": state.base_velocity,
            "collision": state.collision,
            "safety_flags": state.safety_flags,
            "objects": [obj.to_dict() for obj in state.objects],
        }
