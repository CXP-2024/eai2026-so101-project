"""LongSort L1-L3 benchmark environments, ground-truth subgoal predicates, and drop-recovery wrapper."""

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
    ZONE_X_MAX,
    ZONE_X_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv
from eai_so101.envs.tasks import GREEN_RGBA, RED_RGBA, _cube_in_zone, _sample_two_non_overlapping
from eai_so101.vlm.schema import SubgoalStep

BLUE_RGBA = (0.15, 0.35, 0.85, 1.0)
YELLOW_RGBA = (0.92, 0.78, 0.12, 1.0)

COLOR_RGBA: dict[str, tuple[float, float, float, float]] = {
    "red": RED_RGBA,
    "green": GREEN_RGBA,
    "blue": BLUE_RGBA,
    "yellow": YELLOW_RGBA,
}

# L2 mappings: (left_colors, right_colors) — balanced 2+2 split into disjoint train vs OOD sets
TRAIN_L2_MAPPINGS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("red", "green"), ("blue", "yellow")),
    (("red", "blue"), ("green", "yellow")),
    (("green", "yellow"), ("red", "blue")),
    (("blue", "yellow"), ("red", "green")),
)
OOD_L2_MAPPINGS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("red", "yellow"), ("green", "blue")),
    (("green", "blue"), ("red", "yellow")),
)

# L3 configs: ((top_left, bottom_left), (top_right, bottom_right)) — held-out ordered pairs in OOD
TRAIN_L3_CONFIGS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("red", "green"), ("blue", "yellow")),
    (("green", "red"), ("yellow", "blue")),
    (("red", "blue"), ("yellow", "green")),
    (("blue", "red"), ("green", "yellow")),
    (("green", "yellow"), ("blue", "red")),
    (("yellow", "blue"), ("red", "green")),
)
OOD_L3_CONFIGS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("red", "yellow"), ("green", "blue")),
    (("yellow", "red"), ("blue", "green")),
    (("green", "blue"), ("red", "yellow")),
    (("blue", "green"), ("yellow", "red")),
)

ZONE_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "left": (ZONE_X_MIN, ZONE_X_MAX, LEFT_ZONE_Y_MIN, LEFT_ZONE_Y_MAX),
    "middle": (ZONE_X_MIN, ZONE_X_MAX, MID_ZONE_Y_MIN, MID_ZONE_Y_MAX),
    "right": (ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX),
}


def _sample_four_middle_grid(rng: np.random.Generator) -> list[tuple[float, float]]:
    """Sample 4 well-separated jittered 2x2 positions inside the middle zone."""
    base_slots = [
        (0.208, -0.038),
        (0.208, 0.038),
        (0.288, -0.038),
        (0.288, 0.038),
    ]
    perm = rng.permutation(4)
    pts: list[tuple[float, float]] = []
    for idx in perm:
        bx, by = base_slots[int(idx)]
        jx = float(rng.uniform(-0.008, 0.008))
        jy = float(rng.uniform(-0.008, 0.008))
        pts.append((bx + jx, by + jy))
    return pts


def _is_cube_in_zone_name(pos: np.ndarray, zone: str) -> bool:
    xmin, xmax, ymin, ymax = ZONE_BOUNDS[zone]
    return _cube_in_zone(pos, xmin, xmax, ymin, ymax)


def check_atomic_subgoal(env: SO101TabletopBaseEnv, step: SubgoalStep) -> bool:
    """Ground-truth simulator check for whether an atomic `SubgoalStep` is satisfied."""
    cube_name = step.target_cube_name
    if cube_name not in env.cubes:
        return False
    p_cube, _ = env.get_cube_pose(cube_name)
    v_cube = env.get_cube_linear_speed(cube_name)

    robot = env.right_robot if step.arm == "right" else env.left_robot
    kin = env.right_kin if step.arm == "right" else env.left_kin
    qpos = robot.get_qpos()
    ee_pos = kin.fk_world(qpos)[:3, 3]
    ee_dist = float(np.linalg.norm(ee_pos - p_cube))

    if step.skill == "pick":
        bottom_z = float(p_cube[2] - CUBE_HALF_SIZE)
        # Held lifted off table with gripper near cube and not wide open
        return bottom_z >= 0.032 and ee_dist <= 0.042 and float(qpos[5]) < 0.45

    if step.skill == "place_in_zone":
        zone = step.target_zone or step.arm
        in_zone = _is_cube_in_zone_name(p_cube, zone)
        on_table = p_cube[2] <= CUBE_HALF_SIZE + 0.008
        gripper_clear = ee_dist > 0.032 or float(qpos[5]) > 0.45
        return in_zone and on_table and v_cube < 0.035 and gripper_clear

    if step.skill == "place_on":
        base_name = step.base_cube_name
        if not base_name or base_name not in env.cubes:
            return False
        p_base, _ = env.get_cube_pose(base_name)
        v_base = env.get_cube_linear_speed(base_name)
        xy_dist = float(np.linalg.norm(p_cube[:2] - p_base[:2]))
        dz = float(p_cube[2] - p_base[2])
        in_zone = True if not step.target_zone else _is_cube_in_zone_name(p_base, step.target_zone)
        gripper_clear = ee_dist > 0.032 or float(qpos[5]) > 0.45
        return (
            in_zone
            and xy_dist <= 0.017
            and abs(dz - CUBE_SIZE) <= 0.008
            and p_base[2] <= CUBE_HALF_SIZE + 0.008
            and v_cube < 0.035
            and v_base < 0.035
            and gripper_clear
        )

    return False


class LongSortL1Env(SO101TabletopBaseEnv):
    """LongSort L1: 2 cubes (red, green) sorted according to either standard or swapped mapping."""

    def __init__(self, split: str = "train", **kwargs: Any) -> None:
        self.split = split
        self._stable_counter = 0
        self.stable_steps_required = 10
        self.target_mapping: dict[str, str] = {"red": "right", "green": "left"}
        super().__init__(
            mode="dual_arm",
            prompt="Sort the red cube into the right zone and the green cube into the left zone.",
            max_steps=kwargs.pop("max_steps", 440),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        self._add_cube("red_cube", RED_RGBA)
        self._add_cube("green_cube", GREEN_RGBA)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        swapped = bool(rng.integers(0, 2) == 1)
        if self.split == "ood":
            swapped = True
        if swapped:
            self.target_mapping = {"red": "left", "green": "right"}
            self.prompt = "Sort the red cube into the left zone and the green cube into the right zone."
        else:
            self.target_mapping = {"red": "right", "green": "left"}
            self.prompt = "Sort the red cube into the right zone and the green cube into the left zone."

        p_red, p_green = _sample_two_non_overlapping(
            rng, ZONE_X_MIN, ZONE_X_MAX, MID_ZONE_Y_MIN, MID_ZONE_Y_MAX, margin=0.025, min_dist=0.055
        )
        self._set_cube_pose(self.cubes["red_cube"], p_red, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        self._set_cube_pose(self.cubes["green_cube"], p_green, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

    def get_oracle_steps(self) -> list[SubgoalStep]:
        steps: list[SubgoalStep] = []
        idx = 0
        for color in ("red", "green"):
            zone = self.target_mapping[color]
            steps.append(SubgoalStep(idx, zone, "pick", color))
            idx += 1
            steps.append(SubgoalStep(idx, zone, "place_in_zone", color, target_zone=zone, slot="center"))
            idx += 1
        return steps

    def count_placed_cubes(self) -> int:
        count = 0
        for color, zone in self.target_mapping.items():
            p, _ = self.get_cube_pose(f"{color}_cube")
            if _is_cube_in_zone_name(p, zone) and p[2] <= CUBE_HALF_SIZE + 0.008:
                count += 1
        return count

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        ee_l = self.left_kin.fk_world(self.left_robot.get_qpos())[:3, 3]
        ee_r = self.right_kin.fk_world(self.right_robot.get_qpos())[:3, 3]

        ok_all = True
        in_zones: dict[str, bool] = {}
        for color, zone in self.target_mapping.items():
            cname = f"{color}_cube"
            p, _ = self.get_cube_pose(cname)
            v = self.get_cube_linear_speed(cname)
            in_z = _is_cube_in_zone_name(p, zone)
            in_zones[color] = in_z
            clear = float(np.linalg.norm(ee_l - p)) > 0.032 and float(np.linalg.norm(ee_r - p)) > 0.032
            if not (in_z and p[2] <= CUBE_HALF_SIZE + 0.006 and v < 0.025 and clear):
                ok_all = False

        self._stable_counter = self._stable_counter + 1 if ok_all else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "target_mapping": dict(self.target_mapping),
            "in_zones": in_zones,
            "placed_count": self.count_placed_cubes(),
            "stable_count": self._stable_counter,
        }


class LongSortL2Env(SO101TabletopBaseEnv):
    """LongSort L2: 4 cubes sorted into left and right zones under instructed train/OOD mappings."""

    def __init__(self, split: str = "train", **kwargs: Any) -> None:
        self.split = split
        self._stable_counter = 0
        self.stable_steps_required = 10
        self.left_colors: tuple[str, str] = ("red", "green")
        self.right_colors: tuple[str, str] = ("blue", "yellow")
        self.target_mapping: dict[str, str] = {
            "red": "left",
            "green": "left",
            "blue": "right",
            "yellow": "right",
        }
        super().__init__(
            mode="dual_arm",
            prompt="Sort the red and green cubes into the left zone, and the blue and yellow cubes into the right zone.",
            max_steps=kwargs.pop("max_steps", 820),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        for color, rgba in COLOR_RGBA.items():
            self._add_cube(f"{color}_cube", rgba)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        pool = OOD_L2_MAPPINGS if self.split == "ood" else (
            TRAIN_L2_MAPPINGS + OOD_L2_MAPPINGS if self.split == "all" else TRAIN_L2_MAPPINGS
        )
        left_pair, right_pair = pool[int(rng.integers(0, len(pool)))]
        self.left_colors = tuple(left_pair)  # type: ignore[assignment]
        self.right_colors = tuple(right_pair)  # type: ignore[assignment]
        self.target_mapping = {
            left_pair[0]: "left",
            left_pair[1]: "left",
            right_pair[0]: "right",
            right_pair[1]: "right",
        }
        self.prompt = (
            f"Sort the {left_pair[0]} and {left_pair[1]} cubes into the left zone, "
            f"and the {right_pair[0]} and {right_pair[1]} cubes into the right zone."
        )

        pts = _sample_four_middle_grid(rng)
        for color, pt in zip(("red", "green", "blue", "yellow"), pts):
            yaw = float(rng.uniform(-0.22, 0.22))
            self._set_cube_pose(self.cubes[f"{color}_cube"], pt, yaw=yaw)

    def get_oracle_steps(self) -> list[SubgoalStep]:
        """Return 8 canonical atomic subgoals (front then back slot per zone)."""
        steps: list[SubgoalStep] = []
        idx = 0
        for slot, color in zip(("front", "back"), self.right_colors):
            steps.append(SubgoalStep(idx, "right", "pick", color))
            idx += 1
            steps.append(SubgoalStep(idx, "right", "place_in_zone", color, target_zone="right", slot=slot))
            idx += 1
        for slot, color in zip(("front", "back"), self.left_colors):
            steps.append(SubgoalStep(idx, "left", "pick", color))
            idx += 1
            steps.append(SubgoalStep(idx, "left", "place_in_zone", color, target_zone="left", slot=slot))
            idx += 1
        return steps

    def count_placed_cubes(self) -> int:
        count = 0
        for color, zone in self.target_mapping.items():
            p, _ = self.get_cube_pose(f"{color}_cube")
            if _is_cube_in_zone_name(p, zone) and p[2] <= CUBE_HALF_SIZE + 0.008:
                count += 1
        return count

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        ee_l = self.left_kin.fk_world(self.left_robot.get_qpos())[:3, 3]
        ee_r = self.right_kin.fk_world(self.right_robot.get_qpos())[:3, 3]

        ok_all = True
        in_zones: dict[str, bool] = {}
        for color, zone in self.target_mapping.items():
            cname = f"{color}_cube"
            p, _ = self.get_cube_pose(cname)
            v = self.get_cube_linear_speed(cname)
            in_z = _is_cube_in_zone_name(p, zone)
            in_zones[color] = in_z
            clear = float(np.linalg.norm(ee_l - p)) > 0.032 and float(np.linalg.norm(ee_r - p)) > 0.032
            if not (in_z and p[2] <= CUBE_HALF_SIZE + 0.006 and v < 0.025 and clear):
                ok_all = False

        self._stable_counter = self._stable_counter + 1 if ok_all else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "target_mapping": dict(self.target_mapping),
            "in_zones": in_zones,
            "placed_count": self.count_placed_cubes(),
            "stable_count": self._stable_counter,
        }


class LongSortL3Env(SO101TabletopBaseEnv):
    """LongSort L3: 4 cubes sorted AND stacked in instructed bottom/top order in left and right zones."""

    def __init__(self, split: str = "train", **kwargs: Any) -> None:
        self.split = split
        self._stable_counter = 0
        self.stable_steps_required = 10
        self.left_stack: tuple[str, str] = ("red", "green")    # (top, bottom)
        self.right_stack: tuple[str, str] = ("blue", "yellow")  # (top, bottom)
        super().__init__(
            mode="dual_arm",
            prompt="In the left zone, stack the red cube on the green cube; in the right zone, stack the blue cube on the yellow cube.",
            max_steps=kwargs.pop("max_steps", 920),
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        for color, rgba in COLOR_RGBA.items():
            self._add_cube(f"{color}_cube", rgba)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        pool = OOD_L3_CONFIGS if self.split == "ood" else (
            TRAIN_L3_CONFIGS + OOD_L3_CONFIGS if self.split == "all" else TRAIN_L3_CONFIGS
        )
        left_pair, right_pair = pool[int(rng.integers(0, len(pool)))]
        self.left_stack = tuple(left_pair)  # type: ignore[assignment]
        self.right_stack = tuple(right_pair)  # type: ignore[assignment]
        self.prompt = (
            f"In the left zone, stack the {left_pair[0]} cube on the {left_pair[1]} cube; "
            f"in the right zone, stack the {right_pair[0]} cube on the {right_pair[1]} cube."
        )

        pts = _sample_four_middle_grid(rng)
        for color, pt in zip(("red", "green", "blue", "yellow"), pts):
            yaw = float(rng.uniform(-0.22, 0.22))
            self._set_cube_pose(self.cubes[f"{color}_cube"], pt, yaw=yaw)

    def get_oracle_steps(self) -> list[SubgoalStep]:
        """Return 8 canonical atomic subgoals: place bottom then stack top for right then left zone."""
        top_l, bot_l = self.left_stack
        top_r, bot_r = self.right_stack
        return [
            SubgoalStep(0, "right", "pick", bot_r),
            SubgoalStep(1, "right", "place_in_zone", bot_r, target_zone="right", slot="center"),
            SubgoalStep(2, "right", "pick", top_r),
            SubgoalStep(3, "right", "place_on", top_r, target_zone="right", target_object=bot_r),
            SubgoalStep(4, "left", "pick", bot_l),
            SubgoalStep(5, "left", "place_in_zone", bot_l, target_zone="left", slot="center"),
            SubgoalStep(6, "left", "pick", top_l),
            SubgoalStep(7, "left", "place_on", top_l, target_zone="left", target_object=bot_l),
        ]

    def _pair_stacked_ok(self, top_color: str, bot_color: str, zone: str) -> tuple[bool, bool]:
        p_top, _ = self.get_cube_pose(f"{top_color}_cube")
        p_bot, _ = self.get_cube_pose(f"{bot_color}_cube")
        v_top = self.get_cube_linear_speed(f"{top_color}_cube")
        v_bot = self.get_cube_linear_speed(f"{bot_color}_cube")

        bot_ok = (
            _is_cube_in_zone_name(p_bot, zone)
            and p_bot[2] <= CUBE_HALF_SIZE + 0.006
            and v_bot < 0.025
        )
        xy_dist = float(np.linalg.norm(p_top[:2] - p_bot[:2]))
        dz = float(p_top[2] - p_bot[2])

        arm_q = self.left_robot.get_qpos() if zone == "left" else self.right_robot.get_qpos()
        kin = self.left_kin if zone == "left" else self.right_kin
        ee_pos = kin.fk_world(arm_q)[:3, 3]
        gripper_clear = float(np.linalg.norm(ee_pos - p_top)) > 0.032 or float(arm_q[5]) > 0.45

        top_ok = (
            bot_ok
            and xy_dist <= 0.016
            and abs(dz - CUBE_SIZE) <= 0.008
            and v_top < 0.025
            and gripper_clear
        )
        return bot_ok, top_ok

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        l_bot_ok, l_top_ok = self._pair_stacked_ok(self.left_stack[0], self.left_stack[1], "left")
        r_bot_ok, r_top_ok = self._pair_stacked_ok(self.right_stack[0], self.right_stack[1], "right")
        ok_all = l_bot_ok and l_top_ok and r_bot_ok and r_top_ok
        self._stable_counter = self._stable_counter + 1 if ok_all else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "left_stack": self.left_stack,
            "right_stack": self.right_stack,
            "left_bot_ok": l_bot_ok,
            "left_top_ok": l_top_ok,
            "right_bot_ok": r_bot_ok,
            "right_top_ok": r_top_ok,
            "stable_count": self._stable_counter,
        }


class LongSortDropWrapper:
    """Perturbation wrapper injecting one mid-transport grasp drop per episode to test recovery."""

    def __init__(self, env: SO101TabletopBaseEnv, trigger_lift_z: float = 0.075) -> None:
        self.env = env
        self.trigger_lift_z = trigger_lift_z
        self.drop_injected = False
        self.dropped_cube: str | None = None
        self.drop_step: int | None = None
        self._release_steps_left = 0
        self._release_arm: str = "right"
        self._rng = np.random.default_rng(0)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._rng = np.random.default_rng(0 if seed is None else seed + 777)
        self.drop_injected = False
        self.dropped_cube = None
        self.drop_step = None
        self._release_steps_left = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float64).copy()
        if self._release_steps_left > 0:
            if self.env.mode == "dual_arm":
                idx = 5 if self._release_arm == "left" else 11
                act[idx] = 0.85
            else:
                act[5] = 0.85
            self._release_steps_left -= 1

        obs, reward, terminated, truncated, info = self.env.step(act)

        # Inject drop once when first cube is lifted cleanly into transport above middle/side zone
        if not self.drop_injected and not (terminated or truncated) and self.env.step_count >= 35:
            for cname, cube in self.env.cubes.items():
                p, _ = self.env.get_cube_pose(cname)
                if p[2] >= self.trigger_lift_z:
                    # Check which arm is holding it
                    ee_l = self.env.left_kin.fk_world(self.env.left_robot.get_qpos())[:3, 3]
                    ee_r = self.env.right_kin.fk_world(self.env.right_robot.get_qpos())[:3, 3]
                    dl = float(np.linalg.norm(ee_l - p))
                    dr = float(np.linalg.norm(ee_r - p))
                    self._release_arm = "left" if dl < dr else "right"
                    self._release_steps_left = 10
                    # Nudge cube onto middle-zone tabletop so it genuinely requires re-pick
                    drop_x = float(np.clip(p[0] + self._rng.uniform(-0.015, 0.015), 0.20, 0.29))
                    drop_y = float(np.clip(self._rng.uniform(-0.04, 0.04), MID_ZONE_Y_MIN + 0.03, MID_ZONE_Y_MAX - 0.03))
                    self.env._set_cube_pose(cube, (drop_x, drop_y), yaw=0.0, z=CUBE_HALF_SIZE + 0.004)
                    self.drop_injected = True
                    self.dropped_cube = cname
                    self.drop_step = self.env.step_count
                    obs = self.env.get_observation()
                    break

        info["drop_injected"] = self.drop_injected
        info["dropped_cube"] = self.dropped_cube
        info["drop_step"] = self.drop_step
        return obs, reward, terminated, truncated, info
