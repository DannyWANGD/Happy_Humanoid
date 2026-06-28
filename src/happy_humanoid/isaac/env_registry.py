"""Environment registry for Isaac Lab task names and fallback previews."""

from __future__ import annotations

from dataclasses import dataclass

from .g1_env import G1IsaacEnv


@dataclass(frozen=True)
class EnvSpec:
    name: str
    isaac_task: str
    description: str
    terrain: str = "flat"


ENV_SPECS = {
    "flat": EnvSpec("flat", "Isaac-Velocity-Flat-G1-v0", "G1 flat velocity tracking", "flat"),
    "rough": EnvSpec("rough", "Isaac-Velocity-Rough-G1-v0", "G1 rough terrain velocity tracking", "rough"),
    "pick_place": EnvSpec("pick_place", "Isaac-PickPlace-G1-InspireFTP-Abs-v0", "G1 pick-place task", "flat"),
    "obstacle": EnvSpec("obstacle", "HappyHumanoid-G1-Obstacle-v0", "Custom obstacle navigation scene", "flat"),
}


def make_env(
    name: str = "flat",
    backend: str = "fallback",
    seed: int = 7,
    device: str = "cuda:0",
    headless: bool = True,
    num_envs: int = 1,
    checkpoint_path: str | None = None,
    policy_format: str = "torchscript",
    allow_zero_policy: bool = False,
) -> G1IsaacEnv:
    spec = ENV_SPECS.get(name, ENV_SPECS["flat"])
    return G1IsaacEnv(
        spec=spec,
        backend=backend,
        seed=seed,
        device=device,
        headless=headless,
        num_envs=num_envs,
        checkpoint_path=checkpoint_path,
        policy_format=policy_format,
        allow_zero_policy=allow_zero_policy,
    )
