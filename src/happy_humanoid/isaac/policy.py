"""Policy adapters for Isaac Lab locomotion.

The G1 velocity tasks receive joint actions in ``env.step(action)``. Velocity
commands are stored in Isaac Lab's command manager and a low-level policy maps
observations to joint actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class PolicyAdapter(Protocol):
    def act(self, observations: Any) -> Any:
        """Return an action tensor compatible with the Isaac Lab environment."""


@dataclass
class ZeroActionPolicy:
    """A smoke-test policy that keeps actions at zero.

    This is intentionally not advertised as a walking controller. It only lets
    us validate reset, command writing, stepping, and state extraction.
    """

    action_shape: tuple[int, ...]
    device: Any
    torch_module: Any

    def act(self, observations: Any) -> Any:
        return self.torch_module.zeros(self.action_shape, device=self.device)


@dataclass
class TorchScriptPolicy:
    """Loads a TorchScript policy exported from RSL-RL."""

    checkpoint_path: str
    device: Any
    torch_module: Any

    def __post_init__(self) -> None:
        path = Path(self.checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"policy checkpoint not found: {path}")
        self.model = self.torch_module.jit.load(str(path), map_location=self.device)
        self.model.eval()

    def act(self, observations: Any) -> Any:
        policy_obs = _policy_observation_tensor(observations)
        with self.torch_module.inference_mode():
            return self.model(policy_obs)


@dataclass
class CallablePolicy:
    """Wraps an Isaac Lab/RSL-RL inference policy callable."""

    policy: Any
    torch_module: Any

    def act(self, observations: Any) -> Any:
        with self.torch_module.inference_mode():
            return self.policy(observations)


def _policy_observation_tensor(observations: Any) -> Any:
    """Extract the policy tensor from Isaac Lab/TensorDict observations."""

    if isinstance(observations, dict):
        if "policy" in observations:
            return observations["policy"]
        if "obs" in observations:
            return observations["obs"]
    if hasattr(observations, "get"):
        policy = observations.get("policy", None)
        if policy is not None:
            return policy
    return observations


def load_policy(
    checkpoint_path: str | None,
    action_shape: tuple[int, ...],
    device: Any,
    torch_module: Any,
    allow_zero_policy: bool = False,
    policy_format: str = "torchscript",
    env: Any = None,
    agent_cfg: Any = None,
) -> PolicyAdapter | None:
    if checkpoint_path:
        if _normalize_policy_format(policy_format) == "rsl-rl":
            return _load_rsl_rl_policy(checkpoint_path, env, agent_cfg, device, torch_module)
        return TorchScriptPolicy(checkpoint_path, device, torch_module)
    if allow_zero_policy:
        return ZeroActionPolicy(action_shape, device, torch_module)
    return None


def _load_rsl_rl_policy(
    checkpoint_path: str,
    env: Any,
    agent_cfg: Any,
    device: Any,
    torch_module: Any,
) -> PolicyAdapter:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"policy checkpoint not found: {path}")
    if env is None or agent_cfg is None:
        raise ValueError("RSL-RL policy loading requires an Isaac Lab env and agent config.")

    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    else:
        raise ValueError(f"Unsupported RSL-RL runner class: {agent_cfg.class_name}")
    runner.load(str(path))
    return CallablePolicy(runner.get_inference_policy(device=device), torch_module)


def _normalize_policy_format(policy_format: str) -> str:
    return policy_format.strip().lower().replace("_", "-")
