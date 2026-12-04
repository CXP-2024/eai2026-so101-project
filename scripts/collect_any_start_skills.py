"""Collect state-agnostic (arbitrary-start-pose) skill trajectories for v3 PickSkill & PlaceSkill.

Fixes the root cause of mandatory `RetractSkill`: previous datasets started 100% of `pick` segments
from `ARM_HOME_QPOS`. This collector generates 3 regimes where skills start from arbitrary arm poses:
  1. `missed_grasp_recovery` (40%): Arm starts near a cube (2-7 cm offset, z in [0.035, 0.115],
     gripper 50% closed / 50% open) simulating a missed grasp, then directly opens, clears, shifts
     over the target reticle, grasps, and lifts — with zero home retraction.
  2. `random_aerial_start`   (40%): Arm starts from a completely random reachable 3D pose over the
     full workspace (including outer high-distortion & cross-midline regions) and chains 2 pick+place
     cycles without returning to home between cycles.
  3. `midair_place_recovery` (20%): After lifting a cube, arm moves to a perturbed mid-air pose
     before invoking `place_xy` / `place_on`, making `PlaceSkill` equally start-pose agnostic.

Every frame stores pixel-exact distorted front-camera `target_norm` (T, 2) for continuous reticle
supervision across the full tabletop.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sapien
import tyro

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_WIDE_OPEN,
)
from eai_so101.data.io import save_episode_npz
from eai_so101.envs.longsort import LongSortL2Env as LongSortEnv
from eai_so101.experts.longsort_expert import LongSortScriptedExpert
from eai_so101.experts.scripted import Waypoint, _interpolate_waypoints, _quat_to_yaw, _solve_arm_ik
from scripts.collect_skill_coverage import (
    CUBE_COLORS,
    CUBE_NAMES,
    _ik_reachable,
    _place_cubes_custom,
    _sample_free_xy,
    _zone_name_for_y,
    project_world_to_front_norm,
)


@dataclass
class AnyStartStep:
    arm: Literal["left", "right"]
    skill: Literal["pick", "place_xy", "place_on"]
    target_cube_name: str
    subtask_prompt: str
    target_xy_world: tuple[float, float] | None = None
    base_cube_name: str | None = None
    return_home_after: bool = False


def _set_arm_pose_instant(env: LongSortEnv, arm: str, q6: np.ndarray) -> None:
    """Teleport the specified arm to q6 (and set matching drive targets) with zero velocity."""
    robot = env.left_robot if arm == "left" else env.right_robot
    robot.set_qpos(q6.astype(np.float32))
    robot.set_qvel(np.zeros(6, dtype=np.float32))
    for j, val in zip(robot.get_active_joints(), q6):
        j.set_drive_target(float(val))
    for _ in range(8):
        env.scene.step()
    env.scene.update_render()


def _sample_random_arm_q6(
    kin,
    rng: np.random.Generator,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    gripper_val: float,
    max_tries: int = 40,
) -> np.ndarray | None:
    for _ in range(max_tries):
        x = float(rng.uniform(x_range[0], x_range[1]))
        y = float(rng.uniform(y_range[0], y_range[1]))
        z = float(rng.uniform(z_range[0], z_range[1]))
        yaw = float(rng.uniform(-0.7, 0.7))
        q6, ok = _solve_arm_ik(kin, np.array([x, y, z]), yaw, ARM_HOME_QPOS, gripper_val, 0.023)
        if ok:
            return q6
    return None


def _build_anystart_plan(
    expert: LongSortScriptedExpert,
    env: LongSortEnv,
    step: AnyStartStep,
) -> tuple[list[tuple[np.ndarray, str, str, str]], tuple[float, float], bool]:
    """Build 12-DoF plan starting from the robot's ACTUAL current pose (no home assumption)."""
    q_l0 = env.left_robot.get_qpos().copy()
    q_r0 = env.right_robot.get_qpos().copy()
    is_left = step.arm == "left"
    kin = env.left_kin if is_left else env.right_kin
    q_arm0 = (q_l0 if is_left else q_r0).copy()
    q_other = (q_r0 if is_left else q_l0).copy()  # keep non-active arm steady!

    if step.skill in ("place_xy", "place_on"):
        q_arm0[5] = GRIPPER_CLOSED
        if is_left:
            q_l0[5] = GRIPPER_CLOSED
        else:
            q_r0[5] = GRIPPER_CLOSED
    q_start12 = np.concatenate([q_l0, q_r0])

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

        # Check current EE height: if currently low (z < 0.080), lift vertically first with open gripper
        # so we never sweep horizontally across tabletop cubes!
        t_ee0 = kin.fk_world(q_arm0)
        ee_z0 = float(t_ee0[2, 3])
        q_prev = q_arm0.copy()
        if ee_z0 < 0.080:
            curr_yaw = float(np.arctan2(t_ee0[1, 0], t_ee0[0, 0]))
            p_clear = np.array([float(t_ee0[0, 3]), float(t_ee0[1, 3]), 0.100])
            q_clear, ok_c = _solve_arm_ik(kin, p_clear, curr_yaw, q_prev, GRIPPER_OPEN, 0.0)
            if ok_c:
                wps6.append(Waypoint(q_clear, 12, "clear_lift", sub_label, step.arm))
                q_prev = q_clear

        p_above = np.array([p_cube[0], p_cube[1], 0.095])
        q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q_prev, GRIPPER_OPEN, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_above, 20, "approach", sub_label, step.arm))

        p_grasp = np.array([p_cube[0], p_cube[1], 0.016])
        q_grasp_open, ok2 = _solve_arm_ik(kin, p_grasp, yaw, q_above, GRIPPER_OPEN, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_grasp_open, 16, "descend", sub_label, step.arm))

        q_closed = q_grasp_open.copy()
        q_closed[5] = GRIPPER_CLOSED
        wps6.append(Waypoint(q_closed, 12, "close", sub_label, step.arm))
        wps6.append(Waypoint(q_closed.copy(), 6, "hold_grasp", sub_label, step.arm))

        p_lift = np.array([p_cube[0], p_cube[1], 0.120])
        q_lift, ok3 = _solve_arm_ik(kin, p_lift, yaw, q_closed, GRIPPER_CLOSED, expert.jaw_pinch_offset)
        wps6.append(Waypoint(q_lift, 18, "lift", sub_label, step.arm))
        ok_all = bool(ok1 and ok2 and ok3)

    elif step.skill == "place_xy":
        assert step.target_xy_world is not None
        tx, ty = step.target_xy_world
        target_norm = project_world_to_front_norm(env, np.array([tx, ty, CUBE_HALF_SIZE], dtype=np.float64))
        t_ee = kin.fk_world(q_arm0)
        curr_yaw = float(np.arctan2(t_ee[1, 0], t_ee[0, 0]))

        p_above = np.array([tx, ty, 0.120])
        q_above, ok1 = _solve_arm_ik(kin, p_above, curr_yaw, q_arm0, GRIPPER_CLOSED, expert.place_pinch_offset)
        wps6.append(Waypoint(q_above, 20, "transport", sub_label, step.arm))

        p_place = np.array([tx, ty, CUBE_HALF_SIZE + 0.017])
        q_place, ok2 = _solve_arm_ik(kin, p_place, curr_yaw, q_above, GRIPPER_CLOSED, expert.place_pinch_offset)
        wps6.append(Waypoint(q_place, 16, "lower", sub_label, step.arm))

        q_release = q_place.copy()
        q_release[5] = GRIPPER_WIDE_OPEN
        wps6.append(Waypoint(q_release, 10, "release", sub_label, step.arm))
        wps6.append(Waypoint(q_release.copy(), 4, "settle", sub_label, step.arm))

        p_retreat = np.array([tx, ty, 0.115])
        q_retreat, ok3 = _solve_arm_ik(kin, p_retreat, curr_yaw, q_release, GRIPPER_WIDE_OPEN, expert.place_pinch_offset)
        wps6.append(Waypoint(q_retreat, 15, "retreat", sub_label, step.arm))
        if step.return_home_after:
            wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 16, "return_home", sub_label, step.arm))
        ok_all = bool(ok1 and ok2 and ok3)

    elif step.skill == "place_on":
        assert step.base_cube_name is not None
        p_base, q_base = env.get_cube_pose(step.base_cube_name)
        target_norm = project_world_to_front_norm(
            env, np.array([p_base[0], p_base[1], CUBE_SIZE + CUBE_HALF_SIZE], dtype=np.float64)
        )
        yaw_base = _quat_to_yaw(q_base)
        prev_ik = expert.ik_failures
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
        if step.return_home_after:
            q_high_home = ARM_HOME_QPOS.copy()
            q_high_home[1] = -0.65
            q_high_home[2] = 0.70
            q_high_home[3] = 1.00
            q_high_home[5] = GRIPPER_OPEN
            wps6.append(Waypoint(q_high_home, 10, "return_home", sub_label, step.arm))
            wps6.append(Waypoint(ARM_HOME_QPOS.copy(), 12, "return_home", sub_label, step.arm))
        ok_all = bool(expert.ik_failures == prev_ik)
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


def _verify_anystart_step(env: LongSortEnv, step: AnyStartStep) -> bool:
    p_cube, _ = env.get_cube_pose(step.target_cube_name)
    if step.skill == "pick":
        return bool(p_cube[2] > 0.065)
    if step.skill == "place_xy":
        assert step.target_xy_world is not None
        err = float(np.hypot(p_cube[0] - step.target_xy_world[0], p_cube[1] - step.target_xy_world[1]))
        return bool(err < 0.032 and p_cube[2] < 0.028)
    if step.skill == "place_on":
        assert step.base_cube_name is not None
        p_base, _ = env.get_cube_pose(step.base_cube_name)
        err = float(np.hypot(p_cube[0] - p_base[0], p_cube[1] - p_base[1]))
        return bool(err < 0.026 and p_cube[2] > 0.038)
    return False


def _collect_worker_v3(args: tuple[Any, ...]) -> list[dict[str, Any]]:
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

            # Pick an active arm for this episode
            arm: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
            kin = env.left_kin if arm == "left" else env.right_kin
            y_arm = (-0.065, 0.245) if arm == "left" else (-0.245, 0.065)

            names = list(CUBE_NAMES)
            rng.shuffle(names)
            c0, c1, c2, c3 = names
            occupied: list[tuple[float, float]] = []
            poses: dict[str, tuple[float, float, float]] = {}

            def _add(name: str, xy: tuple[float, float]) -> None:
                occupied.append(xy)
                poses[name] = (xy[0], xy[1], float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

            # Spawn c0 & c1 in active arm's full reachable workspace (including cross-midline & outer)
            xy0 = _sample_free_xy(rng, (0.170, 0.328), y_arm, occupied, kin=kin)
            if xy0 is None:
                continue
            _add(c0, xy0)
            xy1 = _sample_free_xy(rng, (0.170, 0.328), y_arm, occupied, kin=kin)
            if xy1 is None:
                continue
            _add(c1, xy1)
            for cn in (c2, c3):
                xyd = _sample_free_xy(rng, (0.170, 0.328), (-0.245, 0.245), occupied)
                if xyd is None:
                    break
                _add(cn, xyd)
            if len(poses) < 4:
                continue

            _place_cubes_custom(env, poses)

            # Determine initial arbitrary arm pose & step schedule per regime
            col0, col1 = CUBE_COLORS[c0], CUBE_COLORS[c1]
            tgt0 = _sample_free_xy(rng, (0.170, 0.325), y_arm, occupied, min_sep=0.058, kin=kin)
            if tgt0 is None:
                continue
            z0 = _zone_name_for_y(tgt0[1])

            if regime == "missed_grasp_recovery":
                # Start arm near c0 (2-7 cm offset, z in [0.038, 0.115], gripper 50% closed / 50% open!)
                g_init = GRIPPER_CLOSED if rng.random() < 0.5 else GRIPPER_OPEN
                q_init = None
                for _ in range(30):
                    dx = float(rng.uniform(-0.070, 0.070))
                    dy = float(rng.uniform(-0.070, 0.070))
                    if np.hypot(dx, dy) < 0.022:
                        continue
                    px = float(np.clip(xy0[0] + dx, 0.155, 0.335))
                    py = float(np.clip(xy0[1] + dy, -0.25, 0.25))
                    pz = float(rng.uniform(0.038, 0.115))
                    q_cand, ok_i = _solve_arm_ik(kin, np.array([px, py, pz]), 0.0, ARM_HOME_QPOS, g_init, 0.023)
                    if ok_i:
                        q_init = q_cand
                        break
                if q_init is None:
                    continue
                _set_arm_pose_instant(env, arm, q_init)

                # Chain 2 cycles: cycle 1 recovers c0 -> place (no home!), cycle 2 picks c1 directly from mid-air -> place!
                occ2 = [tgt0, xy1, poses[c2][:2], poses[c3][:2]]
                tgt1 = _sample_free_xy(rng, (0.170, 0.325), y_arm, occ2, min_sep=0.058, kin=kin)
                if tgt1 is None:
                    continue
                z1 = _zone_name_for_y(tgt1[1])
                steps = [
                    AnyStartStep(arm, "pick", c0, f"{arm} arm: pick the {col0} cube"),
                    AnyStartStep(arm, "place_xy", c0, f"{arm} arm: place the {col0} cube in the {z0} zone", target_xy_world=tgt0, return_home_after=False),
                    AnyStartStep(arm, "pick", c1, f"{arm} arm: pick the {col1} cube"),
                    AnyStartStep(arm, "place_xy", c1, f"{arm} arm: place the {col1} cube in the {z1} zone", target_xy_world=tgt1, return_home_after=True),
                ]
                prompt = f"Direct missed-grasp recovery and chained pick-place with {arm} arm."

            elif regime == "random_aerial_start":
                # Completely random reachable aerial start pose anywhere in arm's workspace!
                g_init = float(rng.uniform(0.05, 0.95))
                q_init = _sample_random_arm_q6(kin, rng, (0.160, 0.330), y_arm, (0.065, 0.145), g_init)
                if q_init is None:
                    continue
                _set_arm_pose_instant(env, arm, q_init)

                occ2 = [tgt0, xy1, poses[c2][:2], poses[c3][:2]]
                tgt1 = _sample_free_xy(rng, (0.170, 0.325), y_arm, occ2, min_sep=0.058, kin=kin)
                if tgt1 is None:
                    continue
                z1 = _zone_name_for_y(tgt1[1])
                use_stack = bool(rng.random() < 0.25)
                steps = [
                    AnyStartStep(arm, "pick", c0, f"{arm} arm: pick the {col0} cube"),
                    AnyStartStep(arm, "place_xy", c0, f"{arm} arm: place the {col0} cube in the {z0} zone", target_xy_world=tgt0, return_home_after=False),
                    AnyStartStep(arm, "pick", c1, f"{arm} arm: pick the {col1} cube"),
                    (
                        AnyStartStep(arm, "place_on", c1, f"{arm} arm: place the {col1} cube on the {col0} cube", base_cube_name=c0, return_home_after=True)
                        if use_stack
                        else AnyStartStep(arm, "place_xy", c1, f"{arm} arm: place the {col1} cube in the {z1} zone", target_xy_world=tgt1, return_home_after=True)
                    ),
                ]
                prompt = f"Random aerial start chained pick-place with {arm} arm."

            elif regime == "midair_place_recovery":
                # Pick c0 normally (from random aerial start), then unrecorded mid-air shift to random pose, then record place_xy / place_on!
                g_init = float(rng.uniform(0.05, 0.95))
                q_init = _sample_random_arm_q6(kin, rng, (0.160, 0.330), y_arm, (0.065, 0.140), g_init)
                if q_init is None:
                    continue
                _set_arm_pose_instant(env, arm, q_init)
                steps = [
                    AnyStartStep(arm, "pick", c0, f"{arm} arm: pick the {col0} cube"),
                    (
                        AnyStartStep(arm, "place_on", c0, f"{arm} arm: place the {col0} cube on the {col1} cube", base_cube_name=c1, return_home_after=True)
                        if rng.random() < 0.35
                        else AnyStartStep(arm, "place_xy", c0, f"{arm} arm: place the {col0} cube in the {z0} zone", target_xy_world=tgt0, return_home_after=True)
                    ),
                ]
                prompt = f"Mid-air perturbed start place recovery with {arm} arm."
            else:
                raise ValueError(regime)

            obs = env.get_observation()
            left_states, right_states, actions = [], [], []
            phases, subtasks, arms_list, target_norms = [], [], [], []
            cube_names = sorted(env.cubes.keys())
            cube_pos_seq = []
            front_imgs, lw_imgs, rw_imgs = [], [], []

            ep_ok = True
            for s_idx, step in enumerate(steps):
                # For midair_place_recovery, between pick (idx 0) and place (idx 1), move held cube to a random mid-air pose (unrecorded)
                if regime == "midair_place_recovery" and s_idx == 1:
                    q_curr = (env.left_robot if arm == "left" else env.right_robot).get_qpos().copy()
                    t_ee = kin.fk_world(q_curr)
                    cyaw = float(np.arctan2(t_ee[1, 0], t_ee[0, 0]))
                    q_pert = None
                    for _ in range(25):
                        px = float(rng.uniform(0.175, 0.315))
                        py = float(rng.uniform(y_arm[0], y_arm[1]))
                        pz = float(rng.uniform(0.095, 0.145))
                        qc, ok_p = _solve_arm_ik(kin, np.array([px, py, pz]), cyaw, q_curr, GRIPPER_CLOSED, expert.place_pinch_offset)
                        if ok_p:
                            q_pert = qc
                            break
                    if q_pert is not None:
                        q_l0 = env.left_robot.get_qpos().copy()
                        q_r0 = env.right_robot.get_qpos().copy()
                        if arm == "left":
                            q_l0[5] = GRIPPER_CLOSED
                            q_tgt12 = np.concatenate([q_pert, q_r0])
                        else:
                            q_r0[5] = GRIPPER_CLOSED
                            q_tgt12 = np.concatenate([q_l0, q_pert])
                        shift_plan = _interpolate_waypoints(
                            np.concatenate([q_l0, q_r0]),
                            [Waypoint(q_tgt12, 18, "perturb", "perturb", arm)],
                        )
                        for a_p, _, _, _ in shift_plan:
                            obs, _, _, _, _ = env.step(a_p)
                        # Make sure cube wasn't dropped during shift
                        if env.get_cube_pose(c0)[0][2] < 0.055:
                            ep_ok = False
                            break

                plan, target_norm, ik_ok = _build_anystart_plan(expert, env, step)
                if not ik_ok:
                    ep_ok = False
                    break
                for action, phase, sub_str, arm_str in plan:
                    left_states.append(obs["state"]["left_arm"])
                    right_states.append(obs["state"]["right_arm"])
                    actions.append(action)
                    phases.append(phase)
                    subtasks.append(sub_str)
                    arms_list.append(arm_str)
                    target_norms.append(target_norm)
                    cube_pos_seq.append([env.get_cube_pose(cn)[0] for cn in cube_names])
                    if save_images:
                        front_imgs.append(obs["images"]["front"])
                        lw_imgs.append(obs["images"]["left_wrist"])
                        rw_imgs.append(obs["images"]["right_wrist"])
                    obs, _, _, _, _ = env.step(action)

                if not _verify_anystart_step(env, step):
                    ep_ok = False
                    break

            if not ep_ok:
                results.append({"seed": cur_seed, "regime": regime, "success": False})
                continue

            tmp_file = out_dir / f".tmp_w{worker_id}_seed{cur_seed}.npz"
            payload: dict[str, Any] = {
                "left_arm": np.asarray(left_states, dtype=np.float32),
                "right_arm": np.asarray(right_states, dtype=np.float32),
                "action": np.asarray(actions, dtype=np.float32),
                "phase": np.asarray(phases),
                "subtask": np.asarray(subtasks),
                "arm": np.asarray(arms_list),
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
    n_missed: int = 96,
    n_aerial: int = 96,
    n_midair_place: int = 48,
    seed_start: int = 80000,
    jaw_pinch_offset: float = 0.023,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 8,
    out_dir: str = "data/sim_trajectories_v3/any_start_skills",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = {
        "missed_grasp_recovery": n_missed,
        "random_aerial_start": n_aerial,
        "midair_place_recovery": n_midair_place,
    }
    t0 = time.time()
    n_w = max(1, num_workers)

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
        raw_results.extend(_collect_worker_v3(worker_args[0]))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            for res in pool.map(_collect_worker_v3, worker_args):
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
        "task": "any_start_skills",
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
    print(f"[ANY_START_V3] saved {ep_idx} episodes ({saved_by_reg}) in {elapsed:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
