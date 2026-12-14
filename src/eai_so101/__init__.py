"""Embodied AI 2026 Track 1: LeRobot SO-101 simulation and manipulation package."""

from __future__ import annotations

__all__ = ["LiftEnv", "StackEnv", "SortEnv", "make_env"]


def __getattr__(name: str):
    if name in __all__:
        from eai_so101.envs import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
