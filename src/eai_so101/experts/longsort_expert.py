"""Reactive per-subgoal scripted expert for LongSort L1-L3 and on-demand SubgoalStep execution."""

from __future__ import annotations

from typing import Any

import numpy as np

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_WIDE_OPEN,
    LEFT_ZONE_Y_MAX,
    LEFT_ZONE_Y_MIN,
    RIGHT_ZONE_Y_MAX,
    RIGHT_ZONE_Y_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv
from eai_so101.experts.scripted import (
    BaseScriptedExpert,
    Waypoint,
    _choose_best_cube_yaw,
    _interpolate_waypoints,
    _quat_to_yaw,
    _solve_arm_ik,
)
from eai_so101.vlm.schema import SubgoalStep


# Pre-verified reachable target XY slots inside each zone:
# Both front & back sit >=5.5 cm clear of ARM_HOME_QPOS (0.208, +/-0.181) and 8.2 cm apart.
ZONE_SLOT_XY: dict[str, dict[str, tuple[float, float]]] = {
    "right": {
        "front": (0.245, -0.140),
        "back": (0.295, -0.205),
        "center": (0.285, 0.5 * (RIGHT_ZONE_Y_MIN + RIGHT_ZONE_Y_MAX)),
    },
    "left": {
        "front": (0.245, 0.140),
        "back": (0.295, 0.205),
        "center": (0.285, 0.5 * (LEFT_ZONE_Y_MIN + LEFT_ZONE_Y_MAX)),
    },
    "middle": {
        "front": (0.214, 0.0),
        "back": (0.292, 0.0),
        "center": (0.250, 0.0),
    },
}


class LongSortScriptedExpert(BaseScriptedExpert):
    """Reactive subgoal-by-subgoal scripted expert for LongSort L1-L3.

    Unlike static full-episode planners, this expert plans ONE `SubgoalStep` at a time
    using live `env.get_cube_pose()` at subgoal entry so slight nudges in crowded 4-cube
    scenes never cascade, and tracks `current_subgoal_idx` cleanly.
    """

    def __init__(
        self,
        env: SO101TabletopBaseEnv,
        jaw_pinch_offset: float = 0.023,
        place_pinch_offset: float = 0.015,
    ) -> None:
        super().__init__(env, jaw_pinch_offset=jaw_pinch_offset, place_pinch_offset=place_pinch_offset)
        self.steps_schedule: list[SubgoalStep] = []
        self.subgoal_idx: int = 0

    def reset(self) -> None:
        self.ik_failures = 0
        self.steps_schedule = list(self.env.get_oracle_steps()) if hasattr(self.env, "get_oracle_steps") else []
        self.subgoal_idx = 0
        self._plan = []
        self._cursor = 0
        if self.steps_schedule:
            self._plan = self._build_step_plan(self.steps_schedule[0])

    def _choose_clearance_aware_yaw(
        self,
        kin,
        cube_name: str,
        pos_world: np.ndarray,
        cube_yaw: float,
        q_curr: np.ndarray,
        jaw_offset: float,
    ) -> float:
        """Pick 4-fold symmetric cube yaw maximizing clearance from neighboring tabletop cubes."""
        from eai_so101.experts.scripted import _canonical_cube_yaw

        base_yaw = _canonical_cube_yaw(cube_yaw)
        candidates = [base_yaw, base_yaw + np.pi / 2.0, base_yaw - np.pi / 2.0]

        other_pts = [
            self.env.get_cube_pose(n)[0][:2]
            for n in self.env.cubes
            if n != cube_name and self.env.get_cube_pose(n)[0][2] < 0.05
        ]

        best_cand = None
        best_score = -1e9
        for cand_idx, cand in enumerate(candidates):
            target = np.asarray(pos_world, dtype=np.float64).copy()
            target[0] += jaw_offset * np.cos(cand)
            target[1] += jaw_offset * np.sin(cand)
            _, ok, perr, oerr = kin.solve_top_down_ik(target, jaw_yaw_world=cand, q_init=q_curr, pitch_tilt_rad=0.0)
            if not (ok and perr < 0.004 and oerr < 0.06):
                continue

            # Moving jaw extends along -gf_x = -(cos(cand), sin(cand)) by ~40 mm
            moving_jaw_xy = pos_world[:2] - 0.025 * np.array([np.cos(cand), np.sin(cand)])
            fixed_jaw_xy = pos_world[:2] + 0.022 * np.array([np.cos(cand), np.sin(cand)])
            min_clear = 1.0
            for op in other_pts:
                d_min = min(
                    float(np.linalg.norm(moving_jaw_xy - op)),
                    float(np.linalg.norm(fixed_jaw_xy - op)),
                )
                min_clear = min(min_clear, d_min)

            # Prefer base_yaw (wrist_roll near 0) unless neighbor is actually closer than 3.2 cm
            if cand_idx == 0 and min_clear >= 0.032:
                return float(cand)

            score = min_clear - 0.004 * abs(cand - base_yaw)
            if score > best_score:
                best_score = score
                best_cand = cand

        if best_cand is not None:
            return float(best_cand)
        return _choose_best_cube_yaw(kin, pos_world, cube_yaw, q_curr, jaw_offset)

    def _build_step_plan(self, step: SubgoalStep) -> list[tuple[np.ndarray, str, str, str]]:
        q_l0 = self.env.left_robot.get_qpos().copy()
        q_r0 = self.env.right_robot.get_qpos().copy()
        q_start12 = np.concatenate([q_l0, q_r0])

        is_left = step.arm == "left"
        kin = self.env.left_kin if is_left else self.env.right_kin
        q_arm0 = (q_l0 if is_left else q_r0).copy()
        # Keep commanded gripper closed (0.08 rad) across pick->place transition instead of
        # resetting target to the cube-wedged physical angle (~0.22 rad), preserving pinch force!
        if step.skill in ("place_in_zone", "place_on"):
            q_arm0[5] = GRIPPER_CLOSED
            if is_left:
                q_l0[5] = GRIPPER_CLOSED
            else:
                q_r0[5] = GRIPPER_CLOSED
        q_start12 = np.concatenate([q_l0, q_r0])
        q_other = ARM_HOME_QPOS.copy()

        wps6: list[Waypoint] = []
        sub_label = step.subtask_prompt

        if step.skill == "pick":
            p_cube, q_cube = self.env.get_cube_pose(step.target_cube_name)
            yaw_cube = _quat_to_yaw(q_cube)
            yaw = self._choose_clearance_aware_yaw(
                kin,
                step.target_cube_name,
                np.array([p_cube[0], p_cube[1], 0.016]),
                yaw_cube,
                q_arm0,
                self.jaw_pinch_offset,
            )

            # Ensure gripper is open above cube before descending
            p_above = np.array([p_cube[0], p_cube[1], 0.095])
            q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q_arm0, GRIPPER_OPEN, self.jaw_pinch_offset)
            self.ik_failures += int(not ok1)
            wps6.append(Waypoint(q_above, 22, "approach", sub_label, step.arm))

            p_grasp = np.array([p_cube[0], p_cube[1], 0.016])
            q_grasp_open, ok2 = _solve_arm_ik(kin, p_grasp, yaw, q_above, GRIPPER_OPEN, self.jaw_pinch_offset)
            self.ik_failures += int(not ok2)
            wps6.append(Waypoint(q_grasp_open, 16, "descend", sub_label, step.arm))

            q_closed = q_grasp_open.copy()
            q_closed[5] = GRIPPER_CLOSED
            wps6.append(Waypoint(q_closed, 12, "close", sub_label, step.arm))
            wps6.append(Waypoint(q_closed.copy(), 6, "hold_grasp", sub_label, step.arm))

            p_lift = np.array([p_cube[0], p_cube[1], 0.120])
            q_lift, ok3 = _solve_arm_ik(kin, p_lift, yaw, q_closed, GRIPPER_CLOSED, self.jaw_pinch_offset)
            self.ik_failures += int(not ok3)
            wps6.append(Waypoint(q_lift, 20, "lift", sub_label, step.arm))

        elif step.skill == "place_in_zone":
            zone = step.target_zone or step.arm
            slot = step.slot or "center"
            target_xy = ZONE_SLOT_XY[zone][slot]
            # Preserve lifted jaw orientation so wrist_roll never twists 90 deg mid-transport
            T_ee = kin.fk_world(q_arm0)
            curr_yaw = float(np.arctan2(T_ee[1, 0], T_ee[0, 0]))
            p_above = np.array([target_xy[0], target_xy[1], 0.120])
            q_above, ok1 = _solve_arm_ik(kin, p_above, curr_yaw, q_arm0, GRIPPER_CLOSED, self.place_pinch_offset)
            self.ik_failures += int(not ok1)
            wps6.append(Waypoint(q_above, 22, "transport", sub_label, step.arm))

            p_place = np.array([target_xy[0], target_xy[1], CUBE_HALF_SIZE + 0.017])
            q_place, ok2 = _solve_arm_ik(kin, p_place, curr_yaw, q_above, GRIPPER_CLOSED, self.place_pinch_offset)
            self.ik_failures += int(not ok2)
            wps6.append(Waypoint(q_place, 18, "lower", sub_label, step.arm))

            q_release = q_place.copy()
            q_release[5] = GRIPPER_WIDE_OPEN
            wps6.append(Waypoint(q_release, 10, "release", sub_label, step.arm))
            wps6.append(Waypoint(q_release.copy(), 4, "settle", sub_label, step.arm))

            p_retreat = np.array([target_xy[0], target_xy[1], 0.115])
            q_retreat, ok3 = _solve_arm_ik(kin, p_retreat, curr_yaw, q_release, GRIPPER_WIDE_OPEN, self.place_pinch_offset)
            self.ik_failures += int(not ok3)
            wps6.append(Waypoint(q_retreat, 16, "retreat", sub_label, step.arm))
            wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 18, "return_home", sub_label, step.arm))

        elif step.skill == "place_on":
            base_name = step.base_cube_name or "green_cube"
            p_base, q_base = self.env.get_cube_pose(base_name)
            yaw_base = _quat_to_yaw(q_base)
            wps6, _ = self._plan_single_arm_place_waypoints(
                kin=kin,
                q_curr=q_arm0,
                target_xy=(float(p_base[0]), float(p_base[1])),
                place_z=CUBE_SIZE + CUBE_HALF_SIZE + 0.008,
                target_yaw=yaw_base,
                arm_name=step.arm,
                subtask_label=sub_label,
                transit_z=0.140,
                retreat_z=0.148,
                return_home=False,
            )
            # Lift straight clear before tucking to home so the 6cm tower is never clipped
            q_high_home = ARM_HOME_QPOS.copy()
            q_high_home[1] = -0.65
            q_high_home[2] = 0.70
            q_high_home[3] = 1.00
            q_high_home[5] = GRIPPER_OPEN
            wps6.append(Waypoint(q_high_home, 10, "return_home", sub_label, step.arm))
            wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 12, "return_home", sub_label, step.arm))
            wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 8, "wait_stable", sub_label, step.arm))

        else:
            raise ValueError(f"Unsupported skill: {step.skill}")

        wps12: list[Waypoint] = []
        for wp in wps6:
            q12 = np.concatenate([wp.q_target, q_other]) if is_left else np.concatenate([q_other, wp.q_target])
            wps12.append(Waypoint(q12, wp.duration_steps, wp.phase, wp.subtask, wp.arm))

        return _interpolate_waypoints(q_start12, wps12)

    def get_action_and_meta(self, obs: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, str]]:
        if not self.steps_schedule:
            self.reset()

        if self._cursor >= len(self._plan):
            if self.subgoal_idx + 1 < len(self.steps_schedule):
                self.subgoal_idx += 1
                self._plan = self._build_step_plan(self.steps_schedule[self.subgoal_idx])
                self._cursor = 0
            else:
                # Hold final settled home pose
                action, phase, subtask, arm = self._plan[-1]
                return action.copy(), {"phase": "wait_stable", "subtask": subtask, "arm": arm}

        action, phase, subtask, arm = self._plan[self._cursor]
        self._cursor += 1
        return action.copy(), {"phase": phase, "subtask": subtask, "arm": arm}
