"""Scripted top-down manipulation experts for Lift, Stack, and Sort.

Each expert plans waypoint sequences using `SO101Kinematics.solve_top_down_ik`,
interpolates smoothly in joint space at the environment control frequency, and
emits structured `(phase, subtask)` labels at every control step so collected
trajectories are directly usable for hierarchical / VLA executor training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_WIDE_OPEN,
    JOINT_LOWER,
    JOINT_UPPER,
    LEFT_ZONE_Y_MAX,
    LEFT_ZONE_Y_MIN,
    RIGHT_ZONE_Y_MAX,
    RIGHT_ZONE_Y_MIN,
    ZONE_X_MAX,
    ZONE_X_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv
from eai_so101.kinematics import SO101Kinematics


@dataclass
class Waypoint:
    """Single target joint configuration segment with phase & subtask labels."""

    q_target: np.ndarray  # shape (6,) for single_arm or (12,) for dual_arm
    duration_steps: int
    phase: str
    subtask: str
    arm: str


def _quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _canonical_cube_yaw(yaw: float) -> float:
    """Fold a cube's 4-fold symmetric yaw into [pi - pi/4, pi + pi/4].

    At wrist_roll = 0 pointing straight down, `gripper_frame_link` +X points along -X_world
    (yaw = pi). Aligning target jaw yaw near pi keeps `wrist_roll` centered near 0 (avoiding
    the +/-2.74 rad joint limit and wrist self-interference) and shifts the TCP 20 mm closer
    to the robot base, expanding reachable workspace.
    """
    half_pi = np.pi / 2.0
    folded = ((yaw + np.pi / 4.0) % half_pi) - np.pi / 4.0
    return float(folded + np.pi)


def _choose_best_cube_yaw(
    kin: SO101Kinematics,
    pos_world: np.ndarray,
    cube_yaw: float,
    q_init: np.ndarray,
    jaw_offset: float,
) -> float:
    """Pick the 4-fold symmetric cube face yaw that gives clean IK without inner-radius clipping.

    Prefers `folded + pi` (wrist_roll near 0, TCP shifted -X). When the target is very close to
    the robot base (small x), shifting -X can hit the inner shoulder radius; in that case, an
    orthogonal face (`folded +/- pi/2`, wrist_roll near +/-1.57) shifts laterally and stays well
    inside the reachable workspace.
    """
    base_yaw = _canonical_cube_yaw(cube_yaw)
    candidates = [base_yaw, base_yaw + np.pi / 2.0, base_yaw - np.pi / 2.0]
    for cand in candidates:
        target = np.asarray(pos_world, dtype=np.float64).copy()
        target[0] += jaw_offset * np.cos(cand)
        target[1] += jaw_offset * np.sin(cand)
        _, ok, perr, oerr = kin.solve_top_down_ik(target, jaw_yaw_world=cand, q_init=q_init, pitch_tilt_rad=0.0)
        if ok and perr < 0.003 and oerr < 0.05:
            return float(cand)
    return float(base_yaw)


def _solve_arm_ik(
    kin: SO101Kinematics,
    pos_world: np.ndarray,
    jaw_yaw: float | None,
    q_init: np.ndarray,
    gripper: float,
    jaw_offset_along_pos_x: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Solve 5-DoF top-down IK with optional fallback pitch tilt for far reaches.

    Note on SO-101 1-jaw pivoting gripper geometry (measured in `gripper_frame_link`):
    - Fixed jaw inner surface sits at x_gf = +0.0001 m.
    - Moving jaw inner surface opens along -x_gf (x_gf = -0.0158 m at g=0, -0.0462 m at g=0.40).
    - Thus for a 3.0 cm cube centered at `pos_world`, the TCP (`gripper_frame_link`) should be
      shifted by `+jaw_offset_along_pos_x * gf_x` (~+0.015..0.018 m) so the cube sits squarely
      between the fixed and moving jaws.
    """
    target = np.asarray(pos_world, dtype=np.float64).copy()
    if jaw_offset_along_pos_x != 0.0 and jaw_yaw is not None:
        target[0] += jaw_offset_along_pos_x * np.cos(jaw_yaw)
        target[1] += jaw_offset_along_pos_x * np.sin(jaw_yaw)

    best_q5 = q_init[:5].copy()
    best_err = np.inf
    for tilt in (0.0, 0.12, 0.24, 0.36, 0.48):
        q5, ok, perr, oerr = kin.solve_top_down_ik(
            target, jaw_yaw_world=jaw_yaw, q_init=q_init, pitch_tilt_rad=tilt
        )
        if ok:
            q6 = np.concatenate([q5, [gripper]])
            return np.clip(q6, JOINT_LOWER, JOINT_UPPER), True
        if perr < best_err:
            best_err = perr
            best_q5 = q5
    # Fallback without yaw constraint if yaw made it infeasible
    for tilt in (0.0, 0.18, 0.35, 0.50):
        q5, ok, perr, _ = kin.solve_top_down_ik(
            target, jaw_yaw_world=None, q_init=q_init, pitch_tilt_rad=tilt
        )
        if ok:
            q6 = np.concatenate([q5, [gripper]])
            return np.clip(q6, JOINT_LOWER, JOINT_UPPER), True
        if perr < best_err:
            best_err = perr
            best_q5 = q5

    q6 = np.concatenate([best_q5, [gripper]])
    return np.clip(q6, JOINT_LOWER, JOINT_UPPER), False


def _interpolate_waypoints(
    q_start: np.ndarray, waypoints: list[Waypoint]
) -> list[tuple[np.ndarray, str, str, str]]:
    """Expand a sequence of waypoints into per-control-step actions & labels."""
    plan: list[tuple[np.ndarray, str, str, str]] = []
    q_prev = q_start.copy()
    for wp in waypoints:
        steps = max(1, wp.duration_steps)
        for s in range(1, steps + 1):
            alpha = s / steps
            # Smooth minimum-jerk / cosine ease for cleaner physical stability
            u = 0.5 * (1.0 - np.cos(np.pi * alpha))
            q_cmd = (1.0 - u) * q_prev + u * wp.q_target
            plan.append((q_cmd.astype(np.float32), wp.phase, wp.subtask, wp.arm))
        q_prev = wp.q_target.copy()
    return plan


class BaseScriptedExpert:
    """Base class for scripted top-down experts."""

    def __init__(
        self,
        env: SO101TabletopBaseEnv,
        jaw_pinch_offset: float = 0.023,
        place_pinch_offset: float = 0.015,
    ) -> None:
        self.env = env
        # Open-jaw descent offset (23 mm -> 8 mm clearance from flat fixed jaw at x_gf=0).
        # Closing slides the 30 mm cube flush against the fixed jaw so its gripped center
        # deterministically lands at x_gf = -15.0 mm (matching place_pinch_offset = 15 mm).
        self.jaw_pinch_offset = jaw_pinch_offset
        self.place_pinch_offset = place_pinch_offset
        self._plan: list[tuple[np.ndarray, str, str, str]] = []
        self._cursor: int = 0
        self.ik_failures: int = 0

    def reset(self) -> None:
        self.ik_failures = 0
        self._plan = self._build_plan()
        self._cursor = 0

    def _build_plan(self) -> list[tuple[np.ndarray, str, str, str]]:
        raise NotImplementedError

    def _plan_single_arm_pick_waypoints(
        self,
        kin: SO101Kinematics,
        q_curr: np.ndarray,
        cube_pos: np.ndarray,
        cube_yaw: float,
        arm_name: str,
        subtask_label: str,
        lift_z: float = 0.115,
        grasp_z: float = 0.017,
        pre_grasp_z: float = 0.095,
    ) -> tuple[list[Waypoint], np.ndarray]:
        yaw = _choose_best_cube_yaw(
            kin, np.array([cube_pos[0], cube_pos[1], grasp_z]), cube_yaw, q_curr, self.jaw_pinch_offset
        )
        wps: list[Waypoint] = []
        q = q_curr.copy()

        # 1. Pre-grasp above cube with open gripper
        p_above = np.array([cube_pos[0], cube_pos[1], pre_grasp_z])
        q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q, GRIPPER_OPEN, self.jaw_pinch_offset)
        self.ik_failures += int(not ok1)
        wps.append(Waypoint(q_above, 22, "approach", subtask_label, arm_name))

        # 2. Descend vertically around cube
        p_grasp = np.array([cube_pos[0], cube_pos[1], grasp_z])
        q_grasp_open, ok2 = _solve_arm_ik(kin, p_grasp, yaw, q_above, GRIPPER_OPEN, self.jaw_pinch_offset)
        self.ik_failures += int(not ok2)
        wps.append(Waypoint(q_grasp_open, 16, "descend", subtask_label, arm_name))

        # 3. Close gripper & settle
        q_grasp_closed = q_grasp_open.copy()
        q_grasp_closed[5] = GRIPPER_CLOSED
        wps.append(Waypoint(q_grasp_closed, 12, "close", subtask_label, arm_name))
        wps.append(Waypoint(q_grasp_closed.copy(), 6, "hold_grasp", subtask_label, arm_name))

        # 4. Lift vertically
        p_lift = np.array([cube_pos[0], cube_pos[1], lift_z])
        q_lift, ok3 = _solve_arm_ik(kin, p_lift, yaw, q_grasp_closed, GRIPPER_CLOSED, self.jaw_pinch_offset)
        self.ik_failures += int(not ok3)
        wps.append(Waypoint(q_lift, 20, "lift", subtask_label, arm_name))

        return wps, q_lift

    def _plan_single_arm_place_waypoints(
        self,
        kin: SO101Kinematics,
        q_curr: np.ndarray,
        target_xy: tuple[float, float],
        place_z: float,
        target_yaw: float,
        arm_name: str,
        subtask_label: str,
        transit_z: float = 0.125,
        retreat_z: float = 0.125,
        return_home: bool = True,
    ) -> tuple[list[Waypoint], np.ndarray]:
        yaw = _choose_best_cube_yaw(
            kin, np.array([target_xy[0], target_xy[1], place_z]), target_yaw, q_curr, self.place_pinch_offset
        )
        wps: list[Waypoint] = []

        # 1. Transport above target
        p_above = np.array([target_xy[0], target_xy[1], transit_z])
        q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q_curr, GRIPPER_CLOSED, self.place_pinch_offset)
        self.ik_failures += int(not ok1)
        wps.append(Waypoint(q_above, 22, "transport", subtask_label, arm_name))

        # 2. Descend smoothly to release height
        p_place = np.array([target_xy[0], target_xy[1], place_z])
        q_place, ok2 = _solve_arm_ik(kin, p_place, yaw, q_above, GRIPPER_CLOSED, self.place_pinch_offset)
        self.ik_failures += int(not ok2)
        wps.append(Waypoint(q_place, 18, "lower", subtask_label, arm_name))

        # 3. Open gripper gently
        q_release = q_place.copy()
        q_release[5] = GRIPPER_WIDE_OPEN
        wps.append(Waypoint(q_release, 10, "release", subtask_label, arm_name))
        wps.append(Waypoint(q_release.copy(), 4, "settle", subtask_label, arm_name))

        # 4. Retreat straight upward
        p_retreat = np.array([target_xy[0], target_xy[1], retreat_z])
        q_retreat, ok3 = _solve_arm_ik(kin, p_retreat, yaw, q_release, GRIPPER_WIDE_OPEN, self.place_pinch_offset)
        self.ik_failures += int(not ok3)
        wps.append(Waypoint(q_retreat, 16, "retreat", subtask_label, arm_name))

        q_end = q_retreat
        if return_home:
            wps.append(Waypoint(ARM_HOME_QPOS.copy(), 18, "return_home", subtask_label, arm_name))
            q_end = ARM_HOME_QPOS.copy()

        return wps, q_end

    def get_action_and_meta(self, obs: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, str]]:
        if not self._plan:
            self.reset()
        idx = min(self._cursor, len(self._plan) - 1)
        action, phase, subtask, arm = self._plan[idx]
        self._cursor += 1
        return action.copy(), {"phase": phase, "subtask": subtask, "arm": arm}

    def get_action(self, obs: dict[str, Any] | None = None) -> np.ndarray:
        action, _ = self.get_action_and_meta(obs)
        return action


class LiftScriptedExpert(BaseScriptedExpert):
    """Scripted right-arm pick-and-lift expert."""

    def _build_plan(self) -> list[tuple[np.ndarray, str, str, str]]:
        q_start = self.env.right_robot.get_qpos().copy()
        p_red, q_red = self.env.get_cube_pose("red_cube")
        yaw_red = _quat_to_yaw(q_red)

        wps, q_lift = self._plan_single_arm_pick_waypoints(
            kin=self.env.right_kin,
            q_curr=q_start,
            cube_pos=p_red,
            cube_yaw=yaw_red,
            arm_name="right",
            subtask_label="pick and lift the red cube",
            lift_z=0.115,
            grasp_z=0.019,
            pre_grasp_z=0.095,
        )
        # Hold lifted pose to satisfy stability check
        wps.append(Waypoint(q_lift.copy(), 18, "hold_lifted", "pick and lift the red cube", "right"))
        return _interpolate_waypoints(q_start, wps)


class StackScriptedExpert(BaseScriptedExpert):
    """Scripted right-arm pick-red-and-stack-on-green expert."""

    def _build_plan(self) -> list[tuple[np.ndarray, str, str, str]]:
        q_start = self.env.right_robot.get_qpos().copy()
        p_red, q_red = self.env.get_cube_pose("red_cube")
        p_green, q_green = self.env.get_cube_pose("green_cube")
        yaw_red = _quat_to_yaw(q_red)
        yaw_green = _quat_to_yaw(q_green)

        pick_wps, q_lifted = self._plan_single_arm_pick_waypoints(
            kin=self.env.right_kin,
            q_curr=q_start,
            cube_pos=p_red,
            cube_yaw=yaw_red,
            arm_name="right",
            subtask_label="pick the red cube",
            lift_z=0.125,
            grasp_z=0.016,
            pre_grasp_z=0.095,
        )
        # With decomposed fixed jaw & solver_iterations=32, gripped cube sits at
        # x_gf = -15.0 mm, z_gf = +3.8 mm (3.8 mm below TCP).
        # Green top is z=0.030 (stacked red center = 0.045), so TCP z = 0.053 places
        # red ~4 mm above green for a clean, zero-bounce centered drop.
        place_wps, q_done = self._plan_single_arm_place_waypoints(
            kin=self.env.right_kin,
            q_curr=q_lifted,
            target_xy=(float(p_green[0]), float(p_green[1])),
            place_z=CUBE_SIZE + CUBE_HALF_SIZE + 0.008,
            target_yaw=yaw_green,
            arm_name="right",
            subtask_label="place the red cube on the green cube",
            transit_z=0.125,
            retreat_z=0.130,
            return_home=False,
        )
        place_wps.append(
            Waypoint(q_done.copy(), 20, "wait_stable", "place the red cube on the green cube", "right")
        )
        return _interpolate_waypoints(q_start, pick_wps + place_wps)


class SortScriptedExpert(BaseScriptedExpert):
    """Scripted dual-arm Sort expert: right arm -> red to right zone, left arm -> green to left zone.

    Executes sequentially (right arm then left arm) to guarantee zero inter-arm
    collision in the shared middle zone while generating clean atomic subtask labels.
    """

    def _build_plan(self) -> list[tuple[np.ndarray, str, str, str]]:
        q_l0 = self.env.left_robot.get_qpos().copy()
        q_r0 = self.env.right_robot.get_qpos().copy()
        q_start12 = np.concatenate([q_l0, q_r0])

        p_red, q_red = self.env.get_cube_pose("red_cube")
        p_green, q_green = self.env.get_cube_pose("green_cube")
        yaw_red = _quat_to_yaw(q_red)
        yaw_green = _quat_to_yaw(q_green)

        # Target near center-far of each zone so placed cubes stay well clear of ARM_HOME_QPOS (x=0.208)
        right_target_xy = (
            0.5 * (ZONE_X_MIN + ZONE_X_MAX) + 0.012,
            0.5 * (RIGHT_ZONE_Y_MIN + RIGHT_ZONE_Y_MAX),
        )
        left_target_xy = (
            0.5 * (ZONE_X_MIN + ZONE_X_MAX) + 0.012,
            0.5 * (LEFT_ZONE_Y_MIN + LEFT_ZONE_Y_MAX),
        )

        # Stage 1: Right arm picks red cube from middle zone and places in right zone
        r_pick, q_r_lift = self._plan_single_arm_pick_waypoints(
            kin=self.env.right_kin,
            q_curr=q_r0,
            cube_pos=p_red,
            cube_yaw=yaw_red,
            arm_name="right",
            subtask_label="pick the red cube",
            lift_z=0.120,
            grasp_z=0.016,
            pre_grasp_z=0.095,
        )
        r_place, q_r_home = self._plan_single_arm_place_waypoints(
            kin=self.env.right_kin,
            q_curr=q_r_lift,
            target_xy=right_target_xy,
            place_z=CUBE_HALF_SIZE + 0.017,
            target_yaw=0.0,
            arm_name="right",
            subtask_label="place the red cube in the right zone",
            transit_z=0.120,
            retreat_z=0.115,
            return_home=True,
        )

        # Stage 2: Left arm picks green cube from middle zone and places in left zone
        l_pick, q_l_lift = self._plan_single_arm_pick_waypoints(
            kin=self.env.left_kin,
            q_curr=q_l0,
            cube_pos=p_green,
            cube_yaw=yaw_green,
            arm_name="left",
            subtask_label="pick the green cube",
            lift_z=0.120,
            grasp_z=0.016,
            pre_grasp_z=0.095,
        )
        l_place, q_l_home = self._plan_single_arm_place_waypoints(
            kin=self.env.left_kin,
            q_curr=q_l_lift,
            target_xy=left_target_xy,
            place_z=CUBE_HALF_SIZE + 0.017,
            target_yaw=0.0,
            arm_name="left",
            subtask_label="place the green cube in the left zone",
            transit_z=0.120,
            retreat_z=0.115,
            return_home=True,
        )

        # Lift single-arm waypoints into 12-DoF [left, right] waypoints
        wps12: list[Waypoint] = []
        for wp in r_pick + r_place:
            wps12.append(
                Waypoint(np.concatenate([q_l0, wp.q_target]), wp.duration_steps, wp.phase, wp.subtask, wp.arm)
            )
        for wp in l_pick + l_place:
            wps12.append(
                Waypoint(np.concatenate([wp.q_target, q_r_home]), wp.duration_steps, wp.phase, wp.subtask, wp.arm)
            )
        wps12.append(
            Waypoint(
                np.concatenate([q_l_home, q_r_home]),
                20,
                "wait_stable",
                "place the green cube in the left zone",
                "left",
            )
        )
        return _interpolate_waypoints(q_start12, wps12)


def make_scripted_expert(task: str, env: SO101TabletopBaseEnv, **kwargs: Any) -> BaseScriptedExpert:
    t = task.lower()
    if t == "lift":
        return LiftScriptedExpert(env, **kwargs)
    if t == "stack":
        return StackScriptedExpert(env, **kwargs)
    if t == "sort":
        return SortScriptedExpert(env, **kwargs)
    if t in ("longsort_l1", "l1", "longsort_l2", "l2", "longsort_l3", "l3"):
        from eai_so101.experts.longsort_expert import LongSortScriptedExpert
        return LongSortScriptedExpert(env, **kwargs)
    raise ValueError(
        f"Unknown task '{task}'. Choose from: lift, stack, sort, longsort_l1, longsort_l2, longsort_l3."
    )
