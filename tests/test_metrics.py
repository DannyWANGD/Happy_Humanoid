from happy_humanoid.agent.schemas import RobotState
from happy_humanoid.utils.metrics import summarize_run


def test_summary_distinguishes_peak_and_final_speed_after_repair():
    events = [
        {
            "type": "step",
            "result": {"skill_result": {"metrics": {"max_speed": 1.38}}},
            "critic": {
                "evaluation": {
                    "checks": {
                        "distance > 1.0": True,
                        "max_speed <= 1.0": False,
                    }
                }
            },
        },
        {"type": "repair_plan"},
        {
            "type": "step",
            "result": {"skill_result": {"metrics": {"max_speed": 0.55}}},
            "critic": {"evaluation": {"checks": {"max_speed <= 1.0": True}}},
        },
        {
            "type": "step",
            "result": {"skill_result": {"metrics": {"max_speed": 0.0}}},
            "critic": {"evaluation": {"checks": {"max_speed <= 0.1": True}}},
        },
    ]

    summary = summarize_run(events, RobotState(base_velocity=[0.0, 0.0, 0.0]))

    assert summary["peak_speed"] == 1.38
    assert summary["max_speed"] == 1.38
    assert summary["final_speed"] == 0.0
    assert summary["speed_violation_repaired"] is True


def test_summary_keeps_task_specific_metrics_for_presentation():
    events = [
        {
            "type": "step",
            "result": {
                "skill_result": {
                    "metrics": {
                        "yaw_error_deg": 1.23456,
                        "target_yaw_deg": 90.0,
                        "target_distance": 0.29248,
                        "rerouted": True,
                        "steps_completed": 10,
                    }
                }
            },
            "critic": {"evaluation": {"checks": {}}},
        }
    ]

    summary = summarize_run(events, RobotState())

    assert summary["yaw_error_deg"] == 1.235
    assert summary["target_yaw_deg"] == 90.0
    assert summary["target_distance"] == 0.292
    assert summary["rerouted"] is True
    assert summary["steps_completed"] == 10
