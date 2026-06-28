from __future__ import annotations

from types import SimpleNamespace

import pytest

from happy_humanoid.isaac.isaac_lab_backend import IsaacLabG1Backend


torch = pytest.importorskip("torch")


class FakeTerm:
    def __init__(self) -> None:
        self.vel_command_b = torch.zeros((2, 3))
        self.is_standing_env = torch.ones(2, dtype=torch.bool)
        self.is_heading_env = torch.ones(2, dtype=torch.bool)
        self.time_left = torch.zeros(2)


class FakeCommandManager:
    def __init__(self, term: FakeTerm) -> None:
        self.term = term

    def get_term(self, name: str) -> FakeTerm:
        assert name == "base_velocity"
        return self.term


class FakeEnv:
    def __init__(self, term: FakeTerm) -> None:
        self.unwrapped = SimpleNamespace(
            device="cpu",
            step_dt=0.02,
            command_manager=FakeCommandManager(term),
        )


def test_set_velocity_command_writes_base_velocity_term() -> None:
    term = FakeTerm()
    backend = IsaacLabG1Backend("Isaac-Velocity-Flat-G1-v0")
    backend._env = FakeEnv(term)
    backend._torch = torch

    backend.set_velocity_command(vx=0.4, vy=-0.1, yaw_rate=0.25, duration=1.5)

    expected = torch.tensor([[0.4, -0.1, 0.25], [0.4, -0.1, 0.25]])
    assert torch.allclose(term.vel_command_b, expected)
    assert not bool(term.is_standing_env.any())
    assert not bool(term.is_heading_env.any())
    assert torch.allclose(term.time_left, torch.full((2,), 1.5))
