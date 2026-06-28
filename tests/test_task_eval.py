from happy_humanoid.agent.schemas import RobotState
from happy_humanoid.tasks.evaluators import evaluate_success_condition


def test_evaluates_yaw_error_metric():
    before = RobotState()
    after = RobotState()
    result = evaluate_success_condition("abs(yaw_error_deg) < 8", before, after, {"yaw_error_deg": 2.0})
    assert result.ok


def test_evaluates_speed_threshold_failure():
    before = RobotState()
    after = RobotState(base_velocity=[1.2, 0.0, 0.0])
    result = evaluate_success_condition("max_speed <= 1.0", before, after, {"max_speed": 1.2})
    assert not result.ok
    assert "max_speed" in result.reason


def test_evaluates_collision_false():
    before = RobotState()
    after = RobotState(collision=False)
    result = evaluate_success_condition("target_distance < 0.5 and collision == false", before, after, {"target_distance": 0.2})
    assert result.ok
