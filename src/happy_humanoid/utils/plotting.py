"""Plotting hooks for future report figures."""

from __future__ import annotations


def describe_plotting_plan() -> list[str]:
    return [
        "Plot base yaw over time for turn tasks.",
        "Plot max velocity and threshold for speed-guard tasks.",
        "Plot x-y trajectory with target and obstacles for navigation tasks.",
    ]
