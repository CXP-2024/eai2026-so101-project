"""Collect task-agnostic full-SO(2) yaw-generalizable PickSkill demonstrations (yaw in [-pi/4, +pi/4]).

Closes the cube orientation gap of standard LongSort training data (which only sampled yaw in
[-0.22, +0.22] rad = +/-12.6 deg) so ONE unified PickSkill (v5) reliably aligns its wrist roll
and grasps cubes at any planar orientation (the full 90-degree symmetry period of a square cube)
across cluttered middle, cross-midline, and outer tabletop regions from home or aerial starts:
  1. `full_yaw_clutter`       (96 eps): 4 cluttered cubes across full middle zone, full [-pi/4, pi/4] yaw.
  2. `full_yaw_outer_edge`    (48 eps): Rotated cubes in outer zones & near tape boundaries.
  3. `full_yaw_cross_midline` (36 eps): Cross-midline rotated grasps (right arm y>0, left arm y<0).

Zero task-specific cues or prompts: pure single-step atomic `pick` demonstrations storing
pixel-exact distorted front-camera `target_norm` projected from the 3D cube centroid.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sapien
import tyro

from eai_so101.constants import (
    CUBE_HALF_SIZE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
)
from eai_so101.data.io import save_episode_npz
from eai_so101.envs.longsort import LongSortL2Env as LongSortEnv
from eai_so101.experts.longsort_expert import LongSortScriptedExpert
from eai_so101.experts.scripted import Waypoint, _interpolate_waypoints, _quat_to_yaw, _solve_arm_ik
from scripts.collect_any_start_skills import _sample_random_arm_q6, _set_arm_pose_instant
from scripts.collect_skill_coverage import (
    CUBE_COLORS,
    CUBE_NAMES,
    _sample_free_xy,
    project_world_to_front_norm,
)


def _sample_full_yaw(rng: np.random.Generator) -> float:
    """Sample cube yaw across full [-pi/4, +pi/4], emphasizing larger angles (>=12.6 deg)."""
    if rng.random() < 0.80:
        mag = float(rng.uniform(0.22, np.pi / 4.0))
        return mag if rng.random() < 0.5 else -mag
    return float(rng.uniform(-0.22, 0.22))


def _plan_yaw_aligned_pick(
    expert: LongSortScriptedExpert,
    env: LongSortEnv,
    arm: Literal["left", "right"],
    cube_name: str,
    sub_label: str,
) -> tuple[list[tuple[np.ndarray, str, str, str]], tuple[float, float], bool]:
    """Plan a clearance- & yaw-aligned top-down pick from the arm's current pose."""
    q_l0 = env.left_robot.get_qpos().copy()
    q_r0 = env.right_robot.get_qpos().copy()
    is_left = arm == "left"
    kin = env.left_kin if is_left else env.right_kin
    q_arm0 = (q_l0 if is_left else q_r0).copy()
    q_other = (q_r0 if is_left else q_l0).copy()
    q_start12 = np.concatenate([q_l0, q_r0])

    p_cube, q_cube = env.get_cube_pose(cube_name)
    target_norm = project_world_to_front_norm(env, p_cube)
    yaw_cube = _quat_to_yaw(q_cube)
    yaw = expert._choose_clearance_aware_yaw(
        kin,
        cube_name,
        np.array([p_cube[0], p_cube[1], 0.016], dtype=np.float64),
        yaw_cube,
        q_arm0,
        expert.jaw_pinch_offset,
    )

    wps6: list[Waypoint] = []
    p_above = np.array([p_cube[0], p_cube[1], 0.098], dtype=np.float64)
    q_above, ok1 = _solve_arm_ik(kin, p_above, yaw, q_arm0, GRIPPER_OPEN, expert.jaw_pinch_offset)
    wps6.append(Waypoint(q_above, 22, "approach", sub_label, arm))

    p_grasp = np.array([p_cube[0], p_cube[1], 0.016], dtype=np.float64)
    q_grasp_open, ok2 = _solve_arm_ik(kin, p_grasp, yaw, q_above, GRIPPER_OPEN, expert.jaw_pinch_offset)
    wps6.append(Waypoint(q_grasp_open, 16, "descend", sub_label, arm))

    q_closed = q_grasp_open.copy()
    q_closed[5] = GRIPPER_CLOSED
    wps6.append(Waypoint(q_closed, 12, "close", sub_label, arm))
    wps6.append(Waypoint(q_closed.copy(), 6, "hold_grasp", sub_label, arm))

    p_lift = np.array([p_cube[0], p_cube[1], 0.122], dtype=np.float64)
    q_lift, ok3 = _solve_arm_ik(kin, p_lift, yaw, q_closed, GRIPPER_CLOSED, expert.jaw_pinch_offset)
    wps6.append(Waypoint(q_lift, 20, "lift", sub_label, arm))

    if not (ok1 and ok2 and ok3):
        return [], target_norm, False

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
    return _interpolate_waypoints(q_start12, wps12), target_norm, True


def _collect_worker_fy(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    worker_id, quotas, seed_base, save_images, rt_spp, jpeg_quality, out_dir_str = args
    out_dir = Path(out_dir_str)
    env = LongSortEnv(split="train", render_obs=save_images, rt_spp=rt_spp)
    expert = LongSortScriptedExpert(env)

    results: list[dict[str, Any]] = []
    seed = int(seed_base)
    t0 = time.time()

    for regime, target_n in quotas.items():
        saved_n = 0
        tries = 0
        max_tries = max(target_n * 8, 24)
        while saved_n < target_n and tries < max_tries:
            tries += 1
            cur_seed = seed
            seed += 1
            rng = np.random.default_rng(cur_seed)
            env.reset(seed=cur_seed)

            arm: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
            kin = env.left_kin if arm == "left" else env.right_kin
            y_arm_air = (-0.045, 0.220) if arm == "left" else (-0.220, 0.045)

            names = list(CUBE_NAMES)
            rng.shuffle(names)
            tgt_name = names[0]

            # 40% random aerial start pose (preserves state-agnostic recovery), 60% home start
            if rng.random() < 0.40:
                q_init = _sample_random_arm_q6(
                    kin, rng, (0.165, 0.310), y_arm_air, (0.095, 0.145), float(rng.uniform(0.1, 0.9))
                )
                if q_init is not None:
                    _set_arm_pose_instant(env, arm, q_init)

            if regime == "full_yaw_clutter":
                xy_t = _sample_free_xy(rng, (0.184, 0.306), (-0.056, 0.056), [], min_sep=0.054)
                distractor_yrange = (-0.056, 0.056)
                distractor_xrange = (0.184, 0.306)
            elif regime == "full_yaw_outer_edge":
                y_out = (0.060, 0.225) if arm == "left" else (-0.225, -0.060)
                xy_t = _sample_free_xy(rng, (0.180, 0.308), y_out, [], min_sep=0.054)
                distractor_yrange = (-0.225, 0.225)
                distractor_xrange = (0.180, 0.308)
            elif regime == "full_yaw_cross_midline":
                y_cross = (-0.056, -0.012) if arm == "left" else (0.012, 0.056)
                xy_t = _sample_free_xy(rng, (0.186, 0.304), y_cross, [], min_sep=0.054)
                distractor_yrange = (-0.056, 0.056)
                distractor_xrange = (0.184, 0.306)
            else:
                raise ValueError(regime)

            if xy_t is None:
                continue

            occ = [xy_t]
            poses: dict[str, tuple[float, float, float]] = {tgt_name: (xy_t[0], xy_t[1], _sample_full_yaw(rng))}
            for dn in names[1:]:
                xyd = _sample_free_xy(rng, distractor_xrange, distractor_yrange, occ, min_sep=0.054)
                if xyd is None:
                    xyd = _sample_free_xy(rng, (0.180, 0.310), (-0.220, 0.220), occ, min_sep=0.058)
                if xyd is None:
                    break
                occ.append(xyd)
                poses[dn] = (xyd[0], xyd[1], _sample_full_yaw(rng))
            if len(poses) < 4:
                continue

            for cname, (cx, cy, cyaw) in poses.items():
                quat = np.array([np.cos(cyaw / 2.0), 0.0, 0.0, np.sin(cyaw / 2.0)], dtype=np.float64)
                env.cubes[cname].set_pose(sapien.Pose([cx, cy, CUBE_HALF_SIZE + 0.001], quat))
            for _ in range(14):
                env.scene.step()
            env.scene.update_render()

            obs = env.get_observation()
            sub_label = f"{arm} arm: pick the {CUBE_COLORS[tgt_name]} cube"
            plan, target_norm, ik_ok = _plan_yaw_aligned_pick(expert, env, arm, tgt_name, sub_label)
            if not ik_ok or not plan:
                continue

            left_states, right_states, actions = [], [], []
            phases, subtasks, arms_list, target_norms = [], [], [], []
            front_imgs, lw_imgs, rw_imgs = [], [], []
            for action, phase, sub_str, arm_str in plan:
                left_states.append(obs["state"]["left_arm"])
                right_states.append(obs["state"]["right_arm"])
                actions.append(action)
                phases.append(phase)
                subtasks.append(sub_str)
                arms_list.append(arm_str)
                target_norms.append(target_norm)
                if save_images:
                    front_imgs.append(obs["images"]["front"])
                    lw_imgs.append(obs["images"]["left_wrist"])
                    rw_imgs.append(obs["images"]["right_wrist"])
                obs, _, _, _, _ = env.step(action)

            end_z = float(env.get_cube_pose(tgt_name)[0][2])
            if end_z < 0.068:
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
                "prompt": np.asarray(f"Full-yaw tabletop pick ({regime})"),
                "regime": np.asarray(regime),
                "seed": np.asarray(cur_seed, dtype=np.int64),
            }
            if save_images:
                payload["image_front"] = np.asarray(front_imgs, dtype=np.uint8)
                payload["image_left_wrist"] = np.asarray(lw_imgs, dtype=np.uint8)
                payload["image_right_wrist"] = np.asarray(rw_imgs, dtype=np.uint8)

            save_episode_npz(tmp_file, payload, jpeg_quality=jpeg_quality)
            saved_n += 1
            results.append({"seed": cur_seed, "regime": regime, "success": True, "tmp_file": str(tmp_file), "num_steps": len(actions)})
            if saved_n % 6 == 0 or saved_n == target_n:
                print(f"[w{worker_id}] {regime}: {saved_n}/{target_n} (tries={tries}, elapsed={time.time()-t0:.1f}s)", flush=True)

    env.close()
    return results


def main(
    n_clutter: int = 96,
    n_outer: int = 48,
    n_cross: int = 36,
    seed_start: int = 120000,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 8,
    out_dir: str = "data/sim_trajectories_v5/full_yaw_pick",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = {
        "full_yaw_clutter": n_clutter,
        "full_yaw_outer_edge": n_outer,
        "full_yaw_cross_midline": n_cross,
    }
    t0 = time.time()
    n_w = max(1, num_workers)
    worker_quotas: list[dict[str, int]] = [{k: 0 for k in targets} for _ in range(n_w)]
    for reg, tgt in targets.items():
        base_q, rem = divmod(tgt, n_w)
        for w in range(n_w):
            worker_quotas[w][reg] = base_q + (1 if w < rem else 0)

    worker_args = [
        (w, worker_quotas[w], seed_start + w * 10000, save_images, rt_spp, jpeg_quality, str(out_path))
        for w in range(n_w)
        if sum(worker_quotas[w].values()) > 0
    ]

    raw_results: list[dict[str, Any]] = []
    if len(worker_args) == 1:
        raw_results.extend(_collect_worker_fy(worker_args[0]))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            for res in pool.map(_collect_worker_fy, worker_args):
                raw_results.extend(res)

    raw_results.sort(key=lambda r: r["seed"])
    saved_by_reg = {k: 0 for k in targets}
    manifest_eps = []
    ep_idx = 0
    for r in raw_results:
        if not r["success"]:
            continue
        reg = r["regime"]
        tmp_p = Path(r["tmp_file"])
        if saved_by_reg[reg] >= targets[reg]:
            tmp_p.unlink(missing_ok=True)
            continue
        ep_file = out_path / f"episode_{ep_idx:04d}.npz"
        tmp_p.replace(ep_file)
        saved_by_reg[reg] += 1
        manifest_eps.append({"episode_idx": ep_idx, "seed": r["seed"], "regime": reg, "num_steps": r["num_steps"], "file": ep_file.name})
        ep_idx += 1

    summary = {"task": "full_yaw_pick", "saved_total": ep_idx, "saved_by_regime": saved_by_reg, "elapsed_sec": round(time.time() - t0, 1), "episodes": manifest_eps}
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FULL_YAW_V5] saved {ep_idx} episodes ({saved_by_reg}) in {summary['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
