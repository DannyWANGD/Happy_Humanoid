import math

from happy_humanoid.agent.schemas import RobotState, SceneObject
from happy_humanoid.control.affordance import AffordanceScorer


def test_tilt_rejects_locomotion():
    state = RobotState(base_rpy=[math.radians(25), 0.0, 0.0])
    score = AffordanceScorer().score("walk_velocity", {"vx": 0.3}, state)
    assert not score.allowed
    assert score.score < 0.1


def test_recover_balance_allowed_when_tilted():
    state = RobotState(base_rpy=[math.radians(25), 0.0, 0.0])
    score = AffordanceScorer().score("recover_balance", {}, state)
    assert score.allowed


def test_near_obstacle_penalizes_navigation():
    state = RobotState(
        base_position=[0.0, 0.0, 0.78],
        objects=[SceneObject("box", "box", [0.35, 0.0, 0.25], 0.25, "red")],
    )
    score = AffordanceScorer().score("walk_velocity", {"vx": 0.3}, state)
    assert score.score < 0.5
