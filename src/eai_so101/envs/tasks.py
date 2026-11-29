"""Track 1 benchmark environments: Lift, Stack, and Sort."""

from __future__ import annotations

from typing import Any

import numpy as np

from eai_so101.constants import (
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    LEFT_ZONE_Y_MAX,
    LEFT_ZONE_Y_MIN,
    MID_ZONE_Y_MAX,
    MID_ZONE_Y_MIN,
    RIGHT_ZONE_Y_MAX,
    RIGHT_ZONE_Y_MIN,
    TASK_SPECS,
    ZONE_X_MAX,
    ZONE_X_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv


RED_RGBA = (0.85, 0.14, 0.14, 1.0)
GREEN_RGBA = (0.16, 0.65, 0.24, 1.0)


def _sample_xy_in_box(
    rng: np.random.Generator,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    margin: float = 0.028,
) -> tuple[float, float]:
    return (
        float(rng.uniform(x_min + margin, x_max - margin)),
        float(rng.uniform(y_min + margin, y_max - margin)),
    )


def _sample_two_non_overlapping(
    rng: np.random.Generator,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    margin: float = 0.026,
    min_dist: float = 0.055,
) -> tuple[tuple[float, float], tuple[float, float]]:
    for _ in range(200):
        p1 = _sample_xy_in_box(rng, x_min, x_max, y_min, y_max, margin=margin)
        p2 = _sample_xy_in_box(rng, x_min, x_max, y_min, y_max, margin=margin)
        if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) >= min_dist:
            return p1, p2
    # Deterministic fallback well inside bounds
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    return (cx - 0.032, cy), (cx + 0.032, cy)


def _cube_in_zone(pos: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float) -> bool:
    # Entire 3 cm cube lies inside the zone bounds (with 3 mm tolerance for tape edge)
    pad = CUBE_HALF_SIZE - 0.003
    return (
        (x_min + pad <= pos[0] <= x_max - pad)
        and (y_min + pad <= pos[1] <= y_max - pad)
    )


class LiftEnv(SO101TabletopBaseEnv):
    """Task 1 (Lift): Right arm lifts a 3.0 cm red cube at least 5.0 cm above tabletop."""

    def __init__(self, **kwargs: Any) -> None:
        spec = TASK_SPECS["lift"]
        self._stable_counter = 0
        self.stable_steps_required = spec.stable_steps
        super().__init__(
            mode=spec.mode,
            prompt=spec.prompt,
            max_steps=kwargs.pop("max_steps", spec.max_steps),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        self._add_cube("red_cube", RED_RGBA)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        xy = _sample_xy_in_box(rng, ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX, margin=0.030)
        yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
        self._set_cube_pose(self.cubes["red_cube"], xy, yaw=yaw)

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        pos, _ = self.get_cube_pose("red_cube")
        bottom_z = float(pos[2] - CUBE_HALF_SIZE)
        lifted = bottom_z >= 0.050
        self._stable_counter = self._stable_counter + 1 if lifted else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "red_cube_pos": pos.copy(),
            "cube_bottom_height": bottom_z,
            "stable_count": self._stable_counter,
        }


class StackEnv(SO101TabletopBaseEnv):
    """Task 2 (Stack): Right arm stacks a 3.0 cm red cube centrally and stably on a green cube."""

    def __init__(self, **kwargs: Any) -> None:
        spec = TASK_SPECS["stack"]
        self._stable_counter = 0
        self.stable_steps_required = spec.stable_steps
        super().__init__(
            mode=spec.mode,
            prompt=spec.prompt,
            max_steps=kwargs.pop("max_steps", spec.max_steps),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        self._add_cube("red_cube", RED_RGBA)
        self._add_cube("green_cube", GREEN_RGBA)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        p_red, p_green = _sample_two_non_overlapping(
            rng,
            ZONE_X_MIN,
            ZONE_X_MAX,
            RIGHT_ZONE_Y_MIN,
            RIGHT_ZONE_Y_MAX,
            margin=0.028,
            min_dist=0.058,
        )
        self._set_cube_pose(self.cubes["red_cube"], p_red, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        self._set_cube_pose(self.cubes["green_cube"], p_green, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        p_red, _ = self.get_cube_pose("red_cube")
        p_green, _ = self.get_cube_pose("green_cube")
        xy_dist = float(np.linalg.norm(p_red[:2] - p_green[:2]))
        dz = float(p_red[2] - p_green[2])
        v_red = self.get_cube_linear_speed("red_cube")
        v_green = self.get_cube_linear_speed("green_cube")

        # Require gripper clear of the stacked red cube (not holding it in midair)
        ee_pos = self.right_kin.fk_world(self.right_robot.get_qpos())[:3, 3]
        ee_dist = float(np.linalg.norm(ee_pos - p_red))
        gripper_clear = ee_dist > 0.032 or float(self.right_robot.get_qpos()[5]) > 0.45

        stacked_now = (
            xy_dist <= 0.015
            and abs(dz - CUBE_SIZE) <= 0.008
            and p_green[2] <= CUBE_HALF_SIZE + 0.006
            and v_red < 0.025
            and v_green < 0.025
            and gripper_clear
        )
        self._stable_counter = self._stable_counter + 1 if stacked_now else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "red_cube_pos": p_red.copy(),
            "green_cube_pos": p_green.copy(),
            "xy_dist": xy_dist,
            "dz": dz,
            "ee_dist": ee_dist,
            "stable_count": self._stable_counter,
        }


class SortEnv(SO101TabletopBaseEnv):
    """Task 3 (Sort): Dual arms separate red & green cubes from middle zone to right & left zones."""

    def __init__(self, **kwargs: Any) -> None:
        spec = TASK_SPECS["sort"]
        self._stable_counter = 0
        self.stable_steps_required = spec.stable_steps
        super().__init__(
            mode=spec.mode,
            prompt=spec.prompt,
            max_steps=kwargs.pop("max_steps", spec.max_steps),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        self._add_cube("red_cube", RED_RGBA)
        self._add_cube("green_cube", GREEN_RGBA)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        p_red, p_green = _sample_two_non_overlapping(
            rng,
            ZONE_X_MIN,
            ZONE_X_MAX,
            MID_ZONE_Y_MIN,
            MID_ZONE_Y_MAX,
            margin=0.025,
            min_dist=0.052,
        )
        self._set_cube_pose(self.cubes["red_cube"], p_red, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        self._set_cube_pose(self.cubes["green_cube"], p_green, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        p_red, _ = self.get_cube_pose("red_cube")
        p_green, _ = self.get_cube_pose("green_cube")
        v_red = self.get_cube_linear_speed("red_cube")
        v_green = self.get_cube_linear_speed("green_cube")

        red_in_right = _cube_in_zone(p_red, ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX)
        green_in_left = _cube_in_zone(p_green, ZONE_X_MIN, ZONE_X_MAX, LEFT_ZONE_Y_MIN, LEFT_ZONE_Y_MAX)
        on_table = (p_red[2] <= CUBE_HALF_SIZE + 0.006) and (p_green[2] <= CUBE_HALF_SIZE + 0.006)
        stable_vel = (v_red < 0.025) and (v_green < 0.025)

        ee_l = self.left_kin.fk_world(self.left_robot.get_qpos())[:3, 3]
        ee_r = self.right_kin.fk_world(self.right_robot.get_qpos())[:3, 3]
        grippers_clear = (
            float(np.linalg.norm(ee_r - p_red)) > 0.032
            and float(np.linalg.norm(ee_l - p_green)) > 0.032
        )

        sorted_now = red_in_right and green_in_left and on_table and stable_vel and grippers_clear
        self._stable_counter = self._stable_counter + 1 if sorted_now else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "red_cube_pos": p_red.copy(),
            "green_cube_pos": p_green.copy(),
            "red_in_right": red_in_right,
            "green_in_left": green_in_left,
            "stable_count": self._stable_counter,
        }


def make_env(task: str, **kwargs: Any) -> SO101TabletopBaseEnv:
    task_l = task.lower()
    if task_l == "lift":
        return LiftEnv(**kwargs)
    if task_l == "stack":
        return StackEnv(**kwargs)
    if task_l == "sort":
        return SortEnv(**kwargs)
    if task_l in ("longsort_l1", "l1"):
        from eai_so101.envs.longsort import LongSortL1Env
        return LongSortL1Env(**kwargs)
    if task_l in ("longsort_l2", "l2"):
        from eai_so101.envs.longsort import LongSortL2Env
        return LongSortL2Env(**kwargs)
    if task_l in ("longsort_l3", "l3"):
        from eai_so101.envs.longsort import LongSortL3Env
        return LongSortL3Env(**kwargs)
    raise ValueError(
        f"Unknown task '{task}'. Choose from: lift, stack, sort, longsort_l1, longsort_l2, longsort_l3."
    )
