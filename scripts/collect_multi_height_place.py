"""Collect generalized multi-height precision stacking & placement trajectories (`PlaceSkill v4`).

Closes the stacking data dilution gap (previously <9% of place data, fixed to 2 zone centers) so ONE
unified `PlaceSkill` (v4) stacks and places accurately across ANY reachable tabletop `(x, y)` and height:
  1. `anywhere_stack_2`            (60%): Stack a held cube squarely on a base cube placed at randomized
                                          `(x, y)` across left, right, and middle zones (`z_place=4.6cm`).
  2. `stack_on_2_tower`            (20%): Stack onto a 2-cube tower (`z_place=7.6cm`).
  3. `pedestal_multi_height_place` (20%): Place onto varied-height pedestals (`h in {1.5, 3.0, 4.5cm}`).

Every frame stores pixel-exact distorted front-camera `target_norm` projected from the base target center.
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
    ARM_HOME_QPOS,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
)
from eai_so101.data.io import save_episode_npz
from eai_so101.envs.longsort import LongSortL2Env as LongSortEnv
from eai_so101.experts.scripted import Waypoint, _interpolate_waypoints, _solve_arm_ik
from scripts.collect_multi_height_pick import _add_pedestal, _plan_height_pick
from scripts.collect_skill_coverage import (
    CUBE_COLORS,
    CUBE_NAMES,
    _sample_free_xy,
    project_world_to_front_norm,
)


def _zone_from_y(y: float) -> str:
    if y > 0.065:
        return "left"
    if y < -0.065:
        return "right"
    return "middle"


def _plan_height_place(
    env: LongSortEnv,
    arm: Literal["left", "right"],
    place_xyz: np.ndarray,
    target_proj_xyz: np.ndarray,
    sub_label: str,
    jaw_offset: float = 0.023,
) -> tuple[list[tuple[np.ndarray, str, str, str]], tuple[float, float], bool]:
    """Plan a smooth top-down precision place/stack trajectory at arbitrary `(x, y, z)`."""
    q_l0 = env.left_robot.get_qpos().copy()
    q_r0 = env.right_robot.get_qpos().copy()
    is_left = arm == "left"
    kin = env.left_kin if is_left else env.right_kin
    q_arm0 = (q_l0 if is_left else q_r0).copy()
    q_other = (q_r0 if is_left else q_l0).copy()
    q_start12 = np.concatenate([q_l0, q_r0])

    target_norm = project_world_to_front_norm(env, target_proj_xyz)
    pz = float(place_xyz[2])
    above_z = min(0.168, max(0.115, pz + 0.065))

    best_yaw = None
    for cand in (0.0, np.pi / 2.0, -np.pi / 2.0):
        _, ok_p = _solve_arm_ik(kin, place_xyz, cand, q_arm0, GRIPPER_CLOSED, jaw_offset)
        _, ok_a = _solve_arm_ik(kin, np.array([place_xyz[0], place_xyz[1], above_z]), cand, q_arm0, GRIPPER_CLOSED, jaw_offset)
        if ok_p and ok_a:
            best_yaw = cand
            break
    if best_yaw is None:
        return [], target_norm, False

    q_above, ok1 = _solve_arm_ik(kin, np.array([place_xyz[0], place_xyz[1], above_z]), best_yaw, q_arm0, GRIPPER_CLOSED, jaw_offset)
    q_down, ok2 = _solve_arm_ik(kin, place_xyz, best_yaw, q_above, GRIPPER_CLOSED, jaw_offset)
    q_open = q_down.copy()
    q_open[5] = GRIPPER_OPEN
    q_retreat, ok3 = _solve_arm_ik(kin, np.array([place_xyz[0], place_xyz[1], above_z]), best_yaw, q_open, GRIPPER_OPEN, jaw_offset)
    if not (ok1 and ok2 and ok3):
        return [], target_norm, False

    wps6 = [
        Waypoint(q_above, 22, "move_above", sub_label, arm),
        Waypoint(q_down, 18, "descend_place", sub_label, arm),
        Waypoint(q_down.copy(), 4, "settle_place", sub_label, arm),
        Waypoint(q_open, 10, "open", sub_label, arm),
        Waypoint(q_retreat, 16, "retreat_up", sub_label, arm),
        Waypoint(ARM_HOME_QPOS.astype(np.float64).copy(), 18, "return_home", sub_label, arm),
    ]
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


def _collect_worker_mhp(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    worker_id, quotas, seed_base, save_images, rt_spp, jpeg_quality, out_dir_str = args
    out_dir = Path(out_dir_str)
    env = LongSortEnv(split="train", render_obs=save_images, rt_spp=rt_spp)

    peds_by_h = {
        0.015: _add_pedestal(env.scene, "ped15", 0.015),
        0.030: _add_pedestal(env.scene, "ped30", 0.030),
        0.045: _add_pedestal(env.scene, "ped45", 0.045),
    }

    def _hide_peds() -> None:
        for p in peds_by_h.values():
            p.set_pose(sapien.Pose([0.0, 0.0, -5.0]))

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
            _hide_peds()

            arm: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
            y_base_range = (0.065, 0.215) if arm == "left" else (-0.215, -0.065)
            if rng.random() < 0.20:
                y_base_range = (-0.055, 0.055)
            y_pick_range = (-0.045, 0.045) if abs(sum(y_base_range)) > 0.05 else ((0.08, 0.18) if arm == "left" else (-0.18, -0.08))

            names = list(CUBE_NAMES)
            rng.shuffle(names)
            c_held, c_base, c_extra1, c_extra2 = names

            # Sample base target position & held cube pick position
            xy_base = _sample_free_xy(rng, (0.185, 0.295), y_base_range, [], min_sep=0.06)
            if xy_base is None:
                continue
            xy_pick = _sample_free_xy(rng, (0.195, 0.285), y_pick_range, [xy_base], min_sep=0.075)
            if xy_pick is None:
                continue

            occ = [xy_base, xy_pick]
            env.cubes[c_held].set_pose(sapien.Pose([xy_pick[0], xy_pick[1], CUBE_HALF_SIZE + 0.0005]))

            z_target_surface = 0.0
            target_proj_xyz = None
            sub_label = ""
            zone_name = _zone_from_y(xy_base[1])

            if regime == "anywhere_stack_2":
                env.cubes[c_base].set_pose(sapien.Pose([xy_base[0], xy_base[1], CUBE_HALF_SIZE + 0.0005]))
                for cn in (c_extra1, c_extra2):
                    xyd = _sample_free_xy(rng, (0.175, 0.315), (-0.22, 0.22), occ, min_sep=0.068)
                    if xyd is not None:
                        occ.append(xyd)
                        env.cubes[cn].set_pose(sapien.Pose([xyd[0], xyd[1], CUBE_HALF_SIZE + 0.0005]))
                for _ in range(12):
                    env.scene.step()
                p_b = env.cubes[c_base].get_pose().p
                z_target_surface = float(p_b[2]) + CUBE_HALF_SIZE
                target_proj_xyz = np.array([float(p_b[0]), float(p_b[1]), float(p_b[2])], dtype=np.float64)
                sub_label = f"{arm} arm: place the {CUBE_COLORS[c_held]} cube on the {CUBE_COLORS[c_base]} cube in the {zone_name} zone"

            elif regime == "stack_on_2_tower":
                env.cubes[c_base].set_pose(sapien.Pose([xy_base[0], xy_base[1], CUBE_HALF_SIZE + 0.0005]))
                env.cubes[c_extra1].set_pose(sapien.Pose([xy_base[0], xy_base[1], CUBE_HALF_SIZE + CUBE_SIZE + 0.0005]))
                xyd = _sample_free_xy(rng, (0.175, 0.315), (-0.22, 0.22), occ, min_sep=0.068)
                if xyd is not None:
                    env.cubes[c_extra2].set_pose(sapien.Pose([xyd[0], xyd[1], CUBE_HALF_SIZE + 0.0005]))
                for _ in range(15):
                    env.scene.step()
                p_top = env.cubes[c_extra1].get_pose().p
                z_target_surface = float(p_top[2]) + CUBE_HALF_SIZE
                target_proj_xyz = np.array([float(p_top[0]), float(p_top[1]), float(p_top[2])], dtype=np.float64)
                sub_label = f"{arm} arm: place the {CUBE_COLORS[c_held]} cube on the {CUBE_COLORS[c_extra1]} cube in the {zone_name} zone"

            elif regime == "pedestal_multi_height_place":
                ph = float(rng.choice([0.015, 0.030, 0.045]))
                ped = peds_by_h[ph]
                ped.set_pose(sapien.Pose([xy_base[0], xy_base[1], ph / 2.0]))
                for cn in (c_base, c_extra1, c_extra2):
                    xyd = _sample_free_xy(rng, (0.175, 0.315), (-0.22, 0.22), occ, min_sep=0.068)
                    if xyd is not None:
                        occ.append(xyd)
                        env.cubes[cn].set_pose(sapien.Pose([xyd[0], xyd[1], CUBE_HALF_SIZE + 0.0005]))
                for _ in range(12):
                    env.scene.step()
                z_target_surface = ph
                target_proj_xyz = np.array([xy_base[0], xy_base[1], ph], dtype=np.float64)
                sub_label = f"{arm} arm: place the {CUBE_COLORS[c_held]} cube in the {zone_name} zone"
            else:
                raise ValueError(regime)

            # First physically pick up c_held (unrecorded) so the cube is realistically grasped in the jaws
            p_pick = env.cubes[c_held].get_pose().p
            pick_plan, _, pick_ok = _plan_height_pick(
                env, arm, np.array([float(p_pick[0]), float(p_pick[1]), float(p_pick[2])], dtype=np.float64), "pre_pick"
            )
            if not pick_ok or not pick_plan:
                continue
            for act, _, _, _ in pick_plan:
                env.step(act)
            if float(env.cubes[c_held].get_pose().p[2]) < 0.060:
                continue

            # Now record ONLY the precision place/stack segment!
            env.scene.update_render()
            obs = env.get_observation()
            place_xyz = np.array([target_proj_xyz[0], target_proj_xyz[1], z_target_surface + CUBE_HALF_SIZE + 0.004], dtype=np.float64)
            plan, target_norm, ik_ok = _plan_height_place(env, arm, place_xyz, target_proj_xyz, sub_label)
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

            # Verify strict precision alignment after release & retreat!
            p_end = env.cubes[c_held].get_pose().p
            xy_err = float(np.hypot(float(p_end[0]) - target_proj_xyz[0], float(p_end[1]) - target_proj_xyz[1]))
            z_err = abs(float(p_end[2]) - (z_target_surface + CUBE_HALF_SIZE))
            if xy_err > 0.015 or z_err > 0.008:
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
                "prompt": np.asarray(f"Multi-height precision place ({regime})"),
            }
            if save_images:
                payload["image_front"] = np.asarray(front_imgs, dtype=np.uint8)
                payload["image_left_wrist"] = np.asarray(lw_imgs, dtype=np.uint8)
                payload["image_right_wrist"] = np.asarray(rw_imgs, dtype=np.uint8)
            save_episode_npz(tmp_file, payload, jpeg_quality=jpeg_quality)

            saved_n += 1
            results.append(
                {
                    "tmp_file": str(tmp_file),
                    "regime": regime,
                    "arm": arm,
                    "seed": cur_seed,
                    "num_steps": len(actions),
                    "xy_err_mm": round(xy_err * 1000.0, 2),
                }
            )
            if saved_n % 4 == 0 or saved_n == target_n:
                print(
                    f"[w{worker_id}] {regime}: {saved_n}/{target_n} (tries={tries}, xy_err={xy_err*1000:.1f}mm, {time.time()-t0:.0f}s)",
                    flush=True,
                )

    env.close()
    return results


def main(
    out_dir: str = "data/sim_trajectories_v4/multi_height_place",
    num_episodes: int = 160,
    num_workers: int = 16,
    seed_start: int = 92000,
    rt_spp: int = 4,
    jpeg_quality: int = 90,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_stack2 = int(round(num_episodes * 0.60))
    n_tower = int(round(num_episodes * 0.20))
    n_ped = num_episodes - n_stack2 - n_tower
    totals = {
        "anywhere_stack_2": n_stack2,
        "stack_on_2_tower": n_tower,
        "pedestal_multi_height_place": n_ped,
    }
    print(f"[MultiHeightPlace] Collecting {num_episodes} eps -> {out_path} | quotas={totals}", flush=True)

    worker_args = []
    for w in range(num_workers):
        q = {}
        for k, tot in totals.items():
            base = tot // num_workers
            rem = tot % num_workers
            cnt = base + (1 if w < rem else 0)
            if cnt > 0:
                q[k] = cnt
        if q:
            worker_args.append((w, q, seed_start + w * 2000, True, rt_spp, jpeg_quality, str(out_path)))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(worker_args)) as pool:
        nested = pool.map(_collect_worker_mhp, worker_args)
    all_res = [r for sub in nested for r in sub]

    # Rename cleanly to episode_00000.npz ..
    manifest = []
    for idx, r in enumerate(all_res):
        dst = out_path / f"episode_{idx:05d}.npz"
        Path(r["tmp_file"]).rename(dst)
        r["file"] = dst.name
        r.pop("tmp_file", None)
        manifest.append(r)

    (out_path / "manifest.json").write_text(
        json.dumps({"total": len(manifest), "elapsed_s": round(time.time() - t0, 1), "episodes": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"[MultiHeightPlace] DONE: {len(manifest)}/{num_episodes} eps in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
