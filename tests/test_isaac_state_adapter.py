from __future__ import annotations

from types import SimpleNamespace

import pytest

from happy_humanoid.isaac.isaac_lab_backend import IsaacLabG1Backend


torch = pytest.importorskip("torch")


class FakeRobot:
    joint_names = ["left_hip", "right_hip"]

    def __init__(self) -> None:
        self.data = SimpleNamespace(
            root_pos_w=torch.tensor([[1.0, 2.0, 0.78]]),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            root_lin_vel_w=torch.tensor([[0.3, 0.0, 0.0]]),
            joint_pos=torch.tensor([[0.1, -0.2]]),
            joint_vel=torch.tensor([[0.01, -0.02]]),
        )


class FakeScene(dict):
    pass


class FakeEnv:
    def __init__(self) -> None:
        self.unwrapped = SimpleNamespace(
            scene=FakeScene(robot=FakeRobot()),
            common_step_counter=5,
            step_dt=0.02,
        )


def test_get_state_extracts_robot_data_without_contacts() -> None:
    backend = IsaacLabG1Backend("Isaac-Velocity-Flat-G1-v0")
    backend._env = FakeEnv()
    backend._torch = torch

    state = backend.get_state()

    assert state.base_position == [1.0, 2.0, 0.7799999713897705]
    assert state.base_rpy == [0.0, 0.0, 0.0]
    assert state.base_velocity == [0.30000001192092896, 0.0, 0.0]
    assert state.joint_pos["left_hip"] == pytest.approx(0.1)
    assert state.joint_vel["right_hip"] == pytest.approx(-0.02)
    assert state.contacts == []
    assert state.collision is False
    assert state.sim_time == pytest.approx(0.1)
