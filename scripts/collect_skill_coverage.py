"""Collect full-workspace, high-distortion, extreme cross-reach & dual-arm handoff skill coverage data.

Designed specifically to close the spatial distribution gaps of standard LongSort L1-L3:
  1. `outer_distortion` (40%): Pick & place/stack in high barrel-distortion outer zones and near tape edges.
  2. `cross_reach`      (40%): Extreme arm reach including cross-midline grasps/placements
                               (right arm reaching into y > 0, left arm reaching into y < 0).
  3. `dual_handoff`     (20%): Outer zone -> arbitrary middle handoff spot -> opposite outer zone / stack.

Crucially, empty-tabletop placements sample arbitrary continuous (x, y) coordinates (not just 9 fixed
zone slots or existing objects) and store pixel-exact distorted front-camera `target_norm` (T, 2) in
each `.npz` episode so `PlaceSkill` learns continuous spatial reticle following everywhere on the table.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import sapien
import tyro

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CAM_HEIGHT,
    CAM_WIDTH,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    FRONT_CAM_DIST,
    FRONT_CAM_MTX,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_WIDE_OPEN,
)
from eai_so101.data.io import save_episode_npz
from eai_so101.envs.longsort import LongSortL2Env as LongSortEnv
from eai_so101.experts.longsort_expert import LongSortScriptedExpert
from eai_so101.experts.scripted import Waypoint, _interpolate_waypoints, _quat_to_yaw, _solve_arm_ik


CUBE_NAMES = ("red_cube", "green_cube", "blue_cube", "yellow_cube")
CUBE_COLORS = {
    "red_cube": "red",
    "green_cube": "green",
    "blue_cube": "blue",
    "yellow_cube": "yellow",
}

# Precompute optimal new camera matrix matching SO101TabletopBaseEnv._build_distortion_maps
_NEW_MTX, _ = cv2.getOptimalNewCameraMatrix(
    FRONT_CAM_MTX, FRONT_CAM_DIST, (CAM_WIDTH, CAM_HEIGHT), 1.0, (CAM_WIDTH, CAM_HEIGHT)
)
_NEW_MTX[0, 2] = CAM_WIDTH / 2.0
_NEW_MTX[1, 2] = CAM_HEIGHT / 2.0


def project_world_to_front_norm(env: LongSortEnv, p_world: np.ndarray) -> tuple[float, float]:
    """Project a 3D world point to distorted normalized (nx, ny) in [0, 1] on the front camera."""
    cam = env.front_camera
    ext = cam.get_extrinsic_matrix()
    k_undist = cam.get_intrinsic_matrix()
    p_h = np.array([p_world[0], p_world[1], p_world[2], 1.0], dtype=np.float64)
    p_cam = ext @ p_h
    u_u = k_undist @ p_cam
    u_u = u_u[:2] / max(float(u_u[2]), 1e-6)
    x_n = (u_u[0] - _NEW_MTX[0, 2]) / _NEW_MTX[0, 0]
    y_n = (u_u[1] - _NEW_MTX[1, 2]) / _NEW_MTX[1, 1]
    pts_d, _ = cv2.projectPoints(
        np.array([[[x_n, y_n, 1.0]]], dtype=np.float64),
        np.zeros(3),
        np.zeros(3),
        FRONT_CAM_MTX,
        FRONT_CAM_DIST,
    )
    nx = float(np.clip(pts_d[0, 0, 0] / CAM_WIDTH, 0.02, 0.98))
    ny = float(np.clip(pts_d[0, 0, 1] / CAM_HEIGHT, 0.02, 0.98))
    return nx, ny


def _zone_name_for_y(y: float) -> str:
    if y >= 0.085:
        return "left"
    if y <= -0.085:
        return "right"
    return "middle"


@dataclass
class CoverageStep:
    arm: Literal["left", "right"]
    skill: Literal["pick", "place_xy", "place_on"]
    target_cube_name: str
    subtask_prompt: str
    target_xy_world: tuple[float, float] | None = None
    base_cube_name: str | None = None


def _ik_reachable(kin, x: float, y: float, z: float, yaw: float = 0.0, jaw_offset: float = 0.023) -> bool:
    """Fast Pinocchio IK check for top-down grasp/place reachability."""
    for cand in (yaw, yaw + np.pi / 2.0, yaw - np.pi / 2.0):
        t_low = np.array([x + jaw_offset * np.cos(cand), y + jaw_offset * np.sin(cand), z], dtype=np.float64)
        _, ok1, perr1, oerr1 = kin.solve_top_down_ik(t_low, jaw_yaw_world=cand, q_init=ARM_HOME_QPOS, pitch_tilt_rad=0.0)
        if ok1 and perr1 < 0.005 and oerr1 < 0.08:
            return True
    return False


def _sample_free_xy(
    rng: np.random.Generator,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    occupied: list[tuple[float, float]],
    min_sep: float = 0.056,
    kin=None,
    check_z: float = 0.016,
    max_tries: int = 80,
) -> tuple[float, float] | None:
    for _ in range(max_tries):
        x = float(rng.uniform(x_range[0], x_range[1]))
        y = float(rng.uniform(y_range[0], y_range[1]))
        if any(np.hypot(x - ox, y - oy) < min_sep for ox, oy in occupied):
            continue
        if kin is not None and not _ik_reachable(kin, x, y, check_z):
            continue
        return (x, y)
    return None


def _place_cubes_custom(env: LongSortEnv, poses: dict[str, tuple[float, float, float]]) -> None:
    """Teleport all 4 cubes to custom (x, y, yaw) tabletop poses and settle physics."""
    for name, (x, y, yaw) in poses.items():
        quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
        env.cubes[name].set_pose(sapien.Pose([x, y, CUBE_HALF_SIZE + 0.001], quat))
    for _ in range(15):
        env.scene.step()
    env.scene.update_render()


def _build_coverage_step_plan(
    expert: LongSortScriptedExpert,
    env: LongSortEnv,
    step: CoverageStep,
) -> tuple[list[tuple[np.ndarray, str, str, str]], tuple[float, float], bool]:
    """Build 12-DoF waypoint plan + distorted 2D target_norm for a CoverageStep."""
    q_l0 = env.left_robot.get_qpos().copy()
    q_r0 = env.right_robot.get_qpos().copy()
    is_left = step.arm == "left"
    kin = env.left_kin if is_left else env.right_kin
    q_arm0 = (q_l0 if is_left else q_r0).copy()
    if step.skill in ("place_xy", "place_on"):
        q_arm0[5] = GRIPPER_CLOSED
        if is_left:
            q_l0[5] = GRIPPER_CLOSED
        else:
            q_r0[5] = GRIPPER_CLOSED
    q_start12 = np.concatenate([q_l0, q_r0])
    q_other = ARM_HOME_QPOS.copy()

    wps6: list[Waypoint] = []
    sub_label = step.subtask_prompt
    ok_all = True

    if step.skill == "pick":
        p_cube, q_cube = env.get_cube_pose(step.target_cube_name)
        target_norm = project_world_to_front_norm(env, p_cube)
        yaw_cube = _quat_to_yaw(q_cube)
        yaw = expert._choose_clearance_aware_yaw(
            kin,
            step.target_cube_name,
            np.array([p_cube[0], p_cube[1], 0.016]),
            yaw_cube,
            q_arm0,
            expert.jaw_pinch_offset,
        )
        p_above = np.array([p_cube[0], p_cube[1], 0.095])
        q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q_arm0, GRIPPER_OPEN, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_above, 22, "approach", sub_label, step.arm))

        p_grasp = np.array([p_cube[0], p_cube[1], 0.016])
        q_grasp_open, ok2 = _solve_arm_ik(kin, p_grasp, yaw, q_above, GRIPPER_OPEN, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_grasp_open, 16, "descend", sub_label, step.arm))

        q_closed = q_grasp_open.copy()
        q_closed[5] = GRIPPER_CLOSED
        wps6.append(Waypoint(q_closed, 12, "close", sub_label, step.arm))
        wps6.append(Waypoint(q_closed.copy(), 6, "hold_grasp", sub_label, step.arm))

        p_lift = np.array([p_cube[0], p_cube[1], 0.120])
        q_lift, ok3 = _solve_arm_ik(kin, p_lift, yaw, q_closed, GRIPPER_CLOSED, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_lift, 20, "lift", sub_label, step.arm))
        ok_all = bool(ok1 and ok2 and ok3)

    elif step.skill == "place_xy":
        assert step.target_xy_world is not None
        tx, ty = step.target_xy_world
        target_norm = project_world_to_front_norm(env, np.array([tx, ty, CUBE_HALF_SIZE], dtype=np.float64))
        t_ee = kin.fk_world(q_arm0)
        curr_yaw = float(np.arctan2(t_ee[1, 0], t_ee[0, 0]))

        p_above = np.array([tx, ty, 0.120])
        q_above, ok1 = _solve_arm_ik(kin, p_above, curr_yaw, q_arm0, GRIPPER_CLOSED, expert.place_pinch_offset)
        wps6.append(Waypoint(q_above, 22, "transport", sub_label, step.arm))

        p_place = np.array([tx, ty, CUBE_HALF_SIZE + 0.017])
        q_place, ok2 = _solve_arm_ik(kin, p_place, curr_yaw, q_above, GRIPPER_CLOSED, expert.place_pinch_offset)
        wps6.append(Waypoint(q_place, 18, "lower", sub_label, step.arm))

        q_release = q_place.copy()
        q_release[5] = GRIPPER_WIDE_OPEN
        wps6.append(Waypoint(q_release, 10, "release", sub_label, step.arm))
        wps6.append(Waypoint(q_release.copy(), 4, "settle", sub_label, step.arm))

        p_retreat = np.array([tx, ty, 0.115])
        q_retreat, ok3 = _solve_arm_ik(kin, p_retreat, curr_yaw, q_release, GRIPPER_WIDE_OPEN, expert.place_pinch_offset)
        wps6.append(Waypoint(q_retreat, 16, "retreat", sub_label, step.arm))
        wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 18, "return_home", sub_label, step.arm))
        ok_all = bool(ok1 and ok2 and ok3)

    elif step.skill == "place_on":
        assert step.base_cube_name is not None
        p_base, q_base = env.get_cube_pose(step.base_cube_name)
        target_norm = project_world_to_front_norm(
            env, np.array([p_base[0], p_base[1], CUBE_SIZE + CUBE_HALF_SIZE], dtype=np.float64)
        )
        yaw_base = _quat_to_yaw(q_base)
        prev_ik_fail = expert.ik_failures
        wps6, _ = expert._plan_single_arm_place_waypoints(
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
        q_high_home = ARM_HOME_QPOS.copy()
        q_high_home[1] = -0.65
        q_high_home[2] = 0.70
        q_high_home[3] = 1.00
        q_high_home[5] = GRIPPER_OPEN
        wps6.append(Waypoint(q_high_home, 10, "return_home", sub_label, step.arm))
        wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 12, "return_home", sub_label, step.arm))
        wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 8, "wait_stable", sub_label, step.arm))
        ok_all = bool(expert.ik_failures == prev_ik_fail)
    else:
        raise ValueError(step.skill)

    wps12 = [
        Waypoint(
            np.concatenate([wp.q_target, q_other]) if is_left else np.concatenate([q_other, wp.q_target]),
            wp.duration_steps,
            wp.phase,
            wp.subtask,
            wp.arm,
        )
        for wp in wps6
    ]
    return _interpolate_waypoints(q_start12, wps12), target_norm, ok_all


def _sample_episode_scenario(
    env: LongSortEnv,
    regime: str,
    rng: np.random.Generator,
) -> tuple[dict[str, tuple[float, float, float]], list[CoverageStep], str] | None:
    """Sample cube spawn poses and CoverageStep schedule for one episode."""
    names = list(CUBE_NAMES)
    rng.shuffle(names)
    c0, c1, c2, c3 = names
    occupied: list[tuple[float, float]] = []
    poses: dict[str, tuple[float, float, float]] = {}

    def _add_cube(name: str, xy: tuple[float, float]) -> None:
        occupied.append(xy)
        poses[name] = (xy[0], xy[1], float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

    if regime == "outer_distortion":
        # 2 cubes in high-distortion outer zones (left & right), 2 cubes anywhere on table
        xy_l = _sample_free_xy(rng, (0.168, 0.332), (0.098, 0.255), occupied, kin=env.left_kin)
        if xy_l is None:
            return None
        _add_cube(c0, xy_l)
        xy_r = _sample_free_xy(rng, (0.168, 0.332), (-0.255, -0.098), occupied, kin=env.right_kin)
        if xy_r is None:
            return None
        _add_cube(c1, xy_r)
        # Base / distractor cubes in outer or edge zones
        xy_l2 = _sample_free_xy(rng, (0.172, 0.328), (0.090, 0.245), occupied, kin=env.left_kin)
        xy_r2 = _sample_free_xy(rng, (0.172, 0.328), (-0.245, -0.090), occupied, kin=env.right_kin)
        if xy_l2 is None or xy_r2 is None:
            return None
        _add_cube(c2, xy_l2)
        _add_cube(c3, xy_r2)

        steps: list[CoverageStep] = []
        # Cycle 1: Left arm picks outer-left c0 -> random empty spot (70%) or stack on c2 (30%)
        col0, col2 = CUBE_COLORS[c0], CUBE_COLORS[c2]
        steps.append(CoverageStep("left", "pick", c0, f"left arm: pick the {col0} cube"))
        if rng.random() < 0.30:
            steps.append(
                CoverageStep("left", "place_on", c0, f"left arm: place the {col0} cube on the {col2} cube", base_cube_name=c2)
            )
            occ_after_1 = [xy_r, xy_l2, xy_r2]
        else:
            tgt1 = _sample_free_xy(rng, (0.168, 0.330), (0.005, 0.250), occupied, min_sep=0.058, kin=env.left_kin)
            if tgt1 is None:
                return None
            z1 = _zone_name_for_y(tgt1[1])
            steps.append(
                CoverageStep("left", "place_xy", c0, f"left arm: place the {col0} cube in the {z1} zone", target_xy_world=tgt1)
            )
            occ_after_1 = [tgt1, xy_r, xy_l2, xy_r2]

        # Cycle 2: Right arm picks outer-right c1 -> random empty spot (70%) or stack on c3 (30%)
        col1, col3 = CUBE_COLORS[c1], CUBE_COLORS[c3]
        steps.append(CoverageStep("right", "pick", c1, f"right arm: pick the {col1} cube"))
        if rng.random() < 0.30:
            steps.append(
                CoverageStep("right", "place_on", c1, f"right arm: place the {col1} cube on the {col3} cube", base_cube_name=c3)
            )
        else:
            tgt2 = _sample_free_xy(rng, (0.168, 0.330), (-0.250, -0.005), occ_after_1, min_sep=0.058, kin=env.right_kin)
            if tgt2 is None:
                return None
            z2 = _zone_name_for_y(tgt2[1])
            steps.append(
                CoverageStep("right", "place_xy", c1, f"right arm: place the {col1} cube in the {z2} zone", target_xy_world=tgt2)
            )

        if rng.random() < 0.5:
            # Randomize arm order
            steps = steps[2:] + steps[:2]
        prompt = "Full-workspace outer high-distortion pick and place."
        return poses, steps, prompt

    if regime == "cross_reach":
        # Explicitly sample cross-midline grasps & extreme boundary reaches for both arms!
        # c0: picked by RIGHT arm in left-leaning / cross-boundary region y in [-0.01, +0.095] (70%) or extreme corner (30%)
        if rng.random() < 0.72:
            xy0 = _sample_free_xy(rng, (0.175, 0.315), (0.000, 0.095), occupied, kin=env.right_kin)
        else:
            xy0 = _sample_free_xy(rng, (0.285, 0.336), (-0.255, 0.055), occupied, kin=env.right_kin)
        if xy0 is None:
            return None
        _add_cube(c0, xy0)

        # c1: picked by LEFT arm in right-leaning / cross-boundary region y in [-0.095, 0.00] (70%) or extreme corner (30%)
        if rng.random() < 0.72:
            xy1 = _sample_free_xy(rng, (0.175, 0.315), (-0.095, 0.000), occupied, kin=env.left_kin)
        else:
            xy1 = _sample_free_xy(rng, (0.285, 0.336), (-0.055, 0.255), occupied, kin=env.left_kin)
        if xy1 is None:
            return None
        _add_cube(c1, xy1)

        # Distractors anywhere across the table
        for cn in (c2, c3):
            xyd = _sample_free_xy(rng, (0.170, 0.330), (-0.245, 0.245), occupied)
            if xyd is None:
                return None
            _add_cube(cn, xyd)

        # Place c0 (right arm) at an arbitrary continuous empty spot across right/mid/cross [-0.245, +0.075]
        tgt0 = _sample_free_xy(rng, (0.170, 0.325), (-0.245, 0.075), occupied, min_sep=0.058, kin=env.right_kin)
        if tgt0 is None:
            return None
        occ_mid = [tgt0, xy1, poses[c2][:2], poses[c3][:2]]

        # Place c1 (left arm) at an arbitrary continuous empty spot across left/mid/cross [-0.075, +0.245]
        tgt1 = _sample_free_xy(rng, (0.170, 0.325), (-0.075, 0.245), occ_mid, min_sep=0.058, kin=env.left_kin)
        if tgt1 is None:
            return None

        col0, col1 = CUBE_COLORS[c0], CUBE_COLORS[c1]
        z0, z1 = _zone_name_for_y(tgt0[1]), _zone_name_for_y(tgt1[1])
        steps = [
            CoverageStep("right", "pick", c0, f"right arm: pick the {col0} cube"),
            CoverageStep("right", "place_xy", c0, f"right arm: place the {col0} cube in the {z0} zone", target_xy_world=tgt0),
            CoverageStep("left", "pick", c1, f"left arm: pick the {col1} cube"),
            CoverageStep("left", "place_xy", c1, f"left arm: place the {col1} cube in the {z1} zone", target_xy_world=tgt1),
        ]
        if rng.random() < 0.5:
            steps = steps[2:] + steps[:2]
        prompt = "Extreme cross-boundary reach pick and continuous placement."
        return poses, steps, prompt

    if regime == "dual_handoff":
        # Outer zone -> random empty middle handoff spot -> opposite outer zone (empty or stack)
        left_to_right = bool(rng.random() < 0.5)
        arm1: Literal["left", "right"] = "left" if left_to_right else "right"
        arm2: Literal["left", "right"] = "right" if left_to_right else "left"
        kin1 = env.left_kin if left_to_right else env.right_kin
        kin2 = env.right_kin if left_to_right else env.left_kin
        y_src = (0.105, 0.248) if left_to_right else (-0.248, -0.105)
        y_dst = (-0.248, -0.100) if left_to_right else (0.100, 0.248)

        xy0 = _sample_free_xy(rng, (0.172, 0.328), y_src, occupied, kin=kin1)
        if xy0 is None:
            return None
        _add_cube(c0, xy0)

        # Reserve a potential base cube in destination outer zone
        xy_base = _sample_free_xy(rng, (0.178, 0.318), y_dst, occupied, kin=kin2)
        if xy_base is None:
            return None
        _add_cube(c1, xy_base)

        # Two distractors anywhere
        for cn in (c2, c3):
            xyd = _sample_free_xy(rng, (0.170, 0.330), (-0.245, 0.245), occupied)
            if xyd is None:
                return None
            _add_cube(cn, xyd)

        # Random empty middle handoff point reachable by BOTH arms
        handoff_xy = None
        for _ in range(80):
            cand = _sample_free_xy(rng, (0.180, 0.315), (-0.045, 0.045), occupied, min_sep=0.058, kin=kin1, max_tries=1)
            if cand is not None and _ik_reachable(kin2, cand[0], cand[1], 0.016):
                handoff_xy = cand
                break
        if handoff_xy is None:
            return None

        col0, col1 = CUBE_COLORS[c0], CUBE_COLORS[c1]
        steps = [
            CoverageStep(arm1, "pick", c0, f"{arm1} arm: pick the {col0} cube"),
            CoverageStep(arm1, "place_xy", c0, f"{arm1} arm: place the {col0} cube in the middle zone", target_xy_world=handoff_xy),
            CoverageStep(arm2, "pick", c0, f"{arm2} arm: pick the {col0} cube"),
        ]
        if rng.random() < 0.30:
            steps.append(
                CoverageStep(arm2, "place_on", c0, f"{arm2} arm: place the {col0} cube on the {col1} cube", base_cube_name=c1)
            )
        else:
            occ_dst = [handoff_xy, xy_base, poses[c2][:2], poses[c3][:2]]
            tgt_dst = _sample_free_xy(rng, (0.172, 0.328), y_dst, occ_dst, min_sep=0.058, kin=kin2)
            if tgt_dst is None:
                return None
            z_dst = _zone_name_for_y(tgt_dst[1])
            steps.append(
                CoverageStep(arm2, "place_xy", c0, f"{arm2} arm: place the {col0} cube in the {z_dst} zone", target_xy_world=tgt_dst)
            )
        prompt = f"Dual-arm handoff of {col0} cube from {arm1} to {arm2} zone."
        return poses, steps, prompt

    raise ValueError(f"Unknown regime: {regime}")


def _verify_step_outcome(env: LongSortEnv, step: CoverageStep) -> bool:
    p_cube, _ = env.get_cube_pose(step.target_cube_name)
    if step.skill == "pick":
        return bool(p_cube[2] > 0.065)
    if step.skill == "place_xy":
        assert step.target_xy_world is not None
        err_xy = float(np.hypot(p_cube[0] - step.target_xy_world[0], p_cube[1] - step.target_xy_world[1]))
        return bool(err_xy < 0.032 and p_cube[2] < 0.028)
    if step.skill == "place_on":
        assert step.base_cube_name is not None
        p_base, _ = env.get_cube_pose(step.base_cube_name)
        err_xy = float(np.hypot(p_cube[0] - p_base[0], p_cube[1] - p_base[1]))
        return bool(err_xy < 0.026 and p_cube[2] > 0.038)
    return False


def _collect_worker_quota(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Persistent worker: initializes SAPIEN/Vulkan once and collects until its per-regime quotas are met."""
    worker_id, quotas, seed_base, jaw_pinch_offset, save_images, rt_spp, jpeg_quality, out_dir_str = args
    out_dir = Path(out_dir_str)
    env = LongSortEnv(split="train", render_obs=save_images, rt_spp=rt_spp)
    expert = LongSortScriptedExpert(env, jaw_pinch_offset=jaw_pinch_offset)

    results: list[dict[str, Any]] = []
    seed = int(seed_base)
    t0 = time.time()

    for regime, target_n in quotas.items():
        saved_n = 0
        tries = 0
        max_tries = max(target_n * 8, 20)
        while saved_n < target_n and tries < max_tries:
            tries += 1
            cur_seed = seed
            seed += 1
            rng = np.random.default_rng(cur_seed)
            env.reset(seed=cur_seed)
            scenario = _sample_episode_scenario(env, regime, rng)
            if scenario is None:
                results.append({"seed": cur_seed, "regime": regime, "success": False, "reason": "sample_fail"})
                continue

            poses, steps, prompt = scenario
            _place_cubes_custom(env, poses)
            obs = env.get_observation()

            left_states, right_states, actions = [], [], []
            phases, subtasks, arms = [], [], []
            target_norms = []
            cube_names = sorted(env.cubes.keys())
            cube_pos_seq = []
            front_imgs, lw_imgs, rw_imgs = [], [], []

            ep_ok = True
            fail_reason = ""
            for step in steps:
                plan, target_norm, ik_ok = _build_coverage_step_plan(expert, env, step)
                if not ik_ok:
                    ep_ok = False
                    fail_reason = f"ik_fail:{step.skill}"
                    break
                for action, phase, sub_str, arm_str in plan:
                    left_states.append(obs["state"]["left_arm"])
                    right_states.append(obs["state"]["right_arm"])
                    actions.append(action)
                    phases.append(phase)
                    subtasks.append(sub_str)
                    arms.append(arm_str)
                    target_norms.append(target_norm)
                    cube_pos_seq.append([env.get_cube_pose(cn)[0] for cn in cube_names])
                    if save_images:
                        front_imgs.append(obs["images"]["front"])
                        lw_imgs.append(obs["images"]["left_wrist"])
                        rw_imgs.append(obs["images"]["right_wrist"])
                    obs, _, _, _, _ = env.step(action)

                if not _verify_step_outcome(env, step):
                    ep_ok = False
                    fail_reason = f"verify_fail:{step.skill}"
                    break

            if not ep_ok:
                results.append({"seed": cur_seed, "regime": regime, "success": False, "reason": fail_reason})
                continue

            tmp_file = out_dir / f".tmp_w{worker_id}_seed{cur_seed}.npz"
            payload: dict[str, Any] = {
                "left_arm": np.asarray(left_states, dtype=np.float32),
                "right_arm": np.asarray(right_states, dtype=np.float32),
                "action": np.asarray(actions, dtype=np.float32),
                "phase": np.asarray(phases),
                "subtask": np.asarray(subtasks),
                "arm": np.asarray(arms),
                "target_norm": np.asarray(target_norms, dtype=np.float32),
                "cube_names": np.asarray(cube_names),
                "cube_positions": np.asarray(cube_pos_seq, dtype=np.float32),
                "prompt": np.asarray(prompt),
                "regime": np.asarray(regime),
                "seed": np.asarray(cur_seed, dtype=np.int64),
            }
            if save_images:
                payload["image_front"] = np.asarray(front_imgs, dtype=np.uint8)
                payload["image_left_wrist"] = np.asarray(lw_imgs, dtype=np.uint8)
                payload["image_right_wrist"] = np.asarray(rw_imgs, dtype=np.uint8)

            save_episode_npz(tmp_file, payload, jpeg_quality=jpeg_quality)
            saved_n += 1
            results.append(
                {
                    "seed": cur_seed,
                    "regime": regime,
                    "success": True,
                    "tmp_file": str(tmp_file),
                    "num_steps": len(actions),
                    "prompt": prompt,
                    "unique_subtasks": list(dict.fromkeys(subtasks)),
                }
            )
            if saved_n % 4 == 0 or saved_n == target_n:
                print(
                    f"[w{worker_id}] {regime}: {saved_n}/{target_n} (tries={tries}, elapsed={time.time()-t0:.1f}s)",
                    flush=True,
                )
    env.close()
    return results


def main(
    n_outer: int = 144,
    n_cross: int = 144,
    n_handoff: int = 72,
    seed_start: int = 50000,
    jaw_pinch_offset: float = 0.023,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 6,
    out_dir: str = "data/sim_trajectories_coverage/skill_coverage",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = {
        "outer_distortion": n_outer,
        "cross_reach": n_cross,
        "dual_handoff": n_handoff,
    }
    t0 = time.time()
    n_w = max(1, num_workers)

    # Split each regime quota evenly across persistent workers
    worker_quotas: list[dict[str, int]] = [{k: 0 for k in targets} for _ in range(n_w)]
    for reg, tgt in targets.items():
        base_q, rem = divmod(tgt, n_w)
        for w in range(n_w):
            worker_quotas[w][reg] = base_q + (1 if w < rem else 0)

    worker_args = [
        (w, worker_quotas[w], seed_start + w * 10000, jaw_pinch_offset, save_images, rt_spp, jpeg_quality, str(out_path))
        for w in range(n_w)
        if sum(worker_quotas[w].values()) > 0
    ]

    raw_results: list[dict[str, Any]] = []
    if len(worker_args) == 1:
        raw_results.extend(_collect_worker_quota(worker_args[0]))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            for res in pool.map(_collect_worker_quota, worker_args):
                raw_results.extend(res)

    attempts = {k: 0 for k in targets}
    for r in raw_results:
        attempts[r["regime"]] += 1

    raw_results.sort(key=lambda r: r["seed"])
    saved_by_reg = {k: 0 for k in targets}
    manifest_episodes = []
    ep_idx = 0

    for r in raw_results:
        if not r["success"]:
            continue
        reg = r["regime"]
        tmp_path = Path(r["tmp_file"])
        if saved_by_reg[reg] >= targets[reg]:
            tmp_path.unlink(missing_ok=True)
            continue
        ep_file = out_path / f"episode_{ep_idx:04d}.npz"
        tmp_path.replace(ep_file)
        saved_by_reg[reg] += 1
        manifest_episodes.append(
            {
                "episode_idx": ep_idx,
                "seed": r["seed"],
                "regime": reg,
                "num_steps": r["num_steps"],
                "prompt": r["prompt"],
                "file": ep_file.name,
                "unique_subtasks": r["unique_subtasks"],
            }
        )
        ep_idx += 1

    elapsed = time.time() - t0
    summary = {
        "task": "skill_coverage",
        "mode": "dual_arm",
        "control_freq": 20,
        "targets": targets,
        "saved_by_regime": saved_by_reg,
        "attempts_by_regime": attempts,
        "saved_total": ep_idx,
        "save_images": save_images,
        "jpeg_quality": jpeg_quality if save_images else 0,
        "rt_spp": rt_spp,
        "elapsed_sec": round(elapsed, 2),
        "episodes": manifest_episodes,
    }
    with open(out_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[SKILL_COVERAGE] saved {ep_idx} episodes ({saved_by_reg}) in {elapsed:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
