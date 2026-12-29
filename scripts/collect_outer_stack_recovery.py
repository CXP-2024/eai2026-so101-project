"""Collect outer-zone adjacent-cube re-grasp & stacking recovery demonstrations.

Targets the exact L3-OOD failure bottleneck:
  1. `adjacent_outer_recovery` (65%): Base cube sits in left/right outer zone; top cube sits
     tightly adjacent (3.6-7.2 cm away, simulating a missed stack). Arm starts from home or
     random aerial/near-cube pose, grasps the adjacent top cube cleanly without disturbing the
     base cube, and stacks it squarely on top of the base cube.
  2. `mid_to_outer_stack` (35%): Base cube sits in outer zone; top cube sits in middle zone.
     Arm picks top cube and stacks it onto base cube in the outer zone.

CRITICAL: Every `pick` AND `place_on` segment records `target_norm` projected at `z = CUBE_HALF_SIZE`
(1.5 cm, matching 2D HSV centroid at inference and `longsort_l3_train` / `*_z15` datasets).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tyro

from eai_so101.constants import ARM_HOME_QPOS, CUBE_HALF_SIZE, GRIPPER_CLOSED, GRIPPER_OPEN
from eai_so101.data.io import save_episode_npz
from eai_so101.envs.longsort import LongSortL2Env as LongSortEnv
from eai_so101.experts.longsort_expert import LongSortScriptedExpert
from eai_so101.experts.scripted import _solve_arm_ik
from scripts.collect_any_start_skills import (
    AnyStartStep,
    _build_anystart_plan,
    _sample_random_arm_q6,
    _set_arm_pose_instant,
    _verify_anystart_step,
)
from scripts.collect_skill_coverage import (
    CUBE_COLORS,
    CUBE_NAMES,
    _place_cubes_custom,
    _sample_free_xy,
    project_world_to_front_norm,
)


def _collect_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    worker_id, target_n, seed_base, jaw_pinch_offset, rt_spp, jpeg_quality, out_dir_str = args
    out_dir = Path(out_dir_str)
    env = LongSortEnv(split="train", render_obs=True, rt_spp=rt_spp)
    expert = LongSortScriptedExpert(env, jaw_pinch_offset=jaw_pinch_offset)

    results: list[dict[str, Any]] = []
    saved_n = 0
    tries = 0
    max_tries = max(target_n * 10, 30)
    seed = int(seed_base)

    while saved_n < target_n and tries < max_tries:
        tries += 1
        cur_seed = seed
        seed += 1
        rng = np.random.default_rng(cur_seed)
        env.reset(seed=cur_seed)

        arm: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
        kin = env.left_kin if arm == "left" else env.right_kin
        y_outer = (0.105, 0.195) if arm == "left" else (-0.195, -0.105)
        y_arm = (-0.065, 0.225) if arm == "left" else (-0.225, 0.065)

        names = list(CUBE_NAMES)
        rng.shuffle(names)
        c_base, c_top, c_d1, c_d2 = names
        col_base, col_top = CUBE_COLORS[c_base], CUBE_COLORS[c_top]

        occupied: list[tuple[float, float]] = []
        poses: dict[str, tuple[float, float, float]] = {}

        def _add(name: str, xy: tuple[float, float]) -> None:
            occupied.append(xy)
            poses[name] = (xy[0], xy[1], float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))

        # 1. Base cube in outer zone
        xy_base = _sample_free_xy(rng, (0.195, 0.305), y_outer, occupied, kin=kin)
        if xy_base is None:
            continue
        _add(c_base, xy_base)

        # 2. Top cube: 65% tightly adjacent in outer zone, 35% in middle zone
        regime = "adjacent_outer_recovery" if rng.random() < 0.65 else "mid_to_outer_stack"
        xy_top = None
        if regime == "adjacent_outer_recovery":
            for _ in range(40):
                dist = float(rng.uniform(0.036, 0.072))
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                tx = xy_base[0] + dist * np.cos(ang)
                ty = xy_base[1] + dist * np.sin(ang)
                if not (0.175 <= tx <= 0.320 and y_arm[0] <= ty <= y_arm[1]):
                    continue
                if arm == "left" and ty < 0.065:
                    continue
                if arm == "right" and ty > -0.065:
                    continue
                _, ok_ik = _solve_arm_ik(kin, np.array([tx, ty, CUBE_HALF_SIZE]), 0.0, ARM_HOME_QPOS, GRIPPER_OPEN, 0.023)
                if ok_ik:
                    xy_top = (tx, ty)
                    break
        else:
            xy_top = _sample_free_xy(rng, (0.185, 0.310), (-0.055, 0.055), occupied, min_sep=0.055, kin=kin)

        if xy_top is None:
            continue
        _add(c_top, xy_top)

        # 3. Distractor cubes away from the active pair
        for cn in (c_d1, c_d2):
            xyd = _sample_free_xy(rng, (0.180, 0.315), (-0.215, 0.215), occupied, min_sep=0.065)
            if xyd is None:
                break
            _add(cn, xyd)
        if len(poses) < 4:
            continue

        _place_cubes_custom(env, poses)

        # Optional random aerial / near-cube start pose (50% of adjacent_outer_recovery episodes)
        if regime == "adjacent_outer_recovery" and rng.random() < 0.50:
            g_init = GRIPPER_CLOSED if rng.random() < 0.5 else GRIPPER_OPEN
            q_init = _sample_random_arm_q6(kin, rng, (0.175, 0.320), y_outer, (0.055, 0.135), g_init)
            if q_init is not None:
                _set_arm_pose_instant(env, arm, q_init)

        steps = [
            AnyStartStep(arm, "pick", c_top, f"{arm} arm: pick the {col_top} cube"),
            AnyStartStep(
                arm,
                "place_on",
                c_top,
                f"{arm} arm: place the {col_top} cube on the {col_base} cube",
                base_cube_name=c_base,
                return_home_after=True,
            ),
        ]
        prompt = f"Outer-zone stack recovery ({regime}): pick {col_top} and stack on {col_base} with {arm} arm."

        obs = env.get_observation()
        left_states, right_states, actions = [], [], []
        phases, subtasks, arms_list, target_norms = [], [], [], []
        cube_names = sorted(env.cubes.keys())
        cube_pos_seq = []
        front_imgs, lw_imgs, rw_imgs = [], [], []

        ep_ok = True
        for step in steps:
            plan, _, ik_ok = _build_anystart_plan(expert, env, step)
            if not ik_ok:
                ep_ok = False
                break
            # Unified z=1.5cm target_norm (matches longsort_l3_train, *_z15, and inference HSV centroid!)
            if step.skill == "pick":
                p_tgt, _ = env.get_cube_pose(step.target_cube_name)
                tnorm = project_world_to_front_norm(env, np.array([p_tgt[0], p_tgt[1], CUBE_HALF_SIZE], dtype=np.float64))
            else:
                assert step.base_cube_name is not None
                p_base, _ = env.get_cube_pose(step.base_cube_name)
                tnorm = project_world_to_front_norm(env, np.array([p_base[0], p_base[1], CUBE_HALF_SIZE], dtype=np.float64))

            for action, phase, sub_str, arm_str in plan:
                left_states.append(obs["state"]["left_arm"])
                right_states.append(obs["state"]["right_arm"])
                actions.append(action)
                phases.append(phase)
                subtasks.append(sub_str)
                arms_list.append(arm_str)
                target_norms.append(tnorm)
                cube_pos_seq.append([env.get_cube_pose(cn)[0] for cn in cube_names])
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
            "image_front": np.asarray(front_imgs, dtype=np.uint8),
            "image_left_wrist": np.asarray(lw_imgs, dtype=np.uint8),
            "image_right_wrist": np.asarray(rw_imgs, dtype=np.uint8),
        }
        save_episode_npz(tmp_file, payload, jpeg_quality=jpeg_quality)
        saved_n += 1
        results.append({"seed": cur_seed, "regime": regime, "success": True, "tmp_file": str(tmp_file), "num_steps": len(actions)})

    env.close()
    print(f"[outer_stack_recovery w{worker_id}] saved {saved_n}/{target_n} in {tries} tries", flush=True)
    return results


def main(
    out_dir: str = "data/sim_trajectories_v6_clean/outer_stack_recovery",
    num_episodes: int = 160,
    num_workers: int = 4,
    seed_start: int = 90000,
    rt_spp: int = 4,
    jpeg_quality: int = 90,
    jaw_pinch_offset: float = 0.023,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    per_worker = [num_episodes // num_workers + (1 if i < num_episodes % num_workers else 0) for i in range(num_workers)]
    worker_args = [
        (w, per_worker[w], seed_start + w * 10000, jaw_pinch_offset, rt_spp, jpeg_quality, str(out_path))
        for w in range(num_workers)
    ]

    if num_workers == 1:
        all_res = _collect_worker(worker_args[0])
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            chunks = pool.map(_collect_worker, worker_args)
        all_res = [r for ch in chunks for r in ch]

    ok_res = [r for r in all_res if r.get("success")]
    saved = 0
    for idx, r in enumerate(ok_res):
        src = Path(r["tmp_file"])
        if src.exists():
            dst = out_path / f"episode_{idx:04d}.npz"
            shutil.move(str(src), str(dst))
            saved += 1

    # Clean up any leftover tmp files
    for p in out_path.glob(".tmp_*.npz"):
        p.unlink(missing_ok=True)

    meta = {
        "requested": num_episodes,
        "saved": saved,
        "total_tries": len(all_res),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[outer_stack_recovery] DONE: saved={saved}/{num_episodes} tries={len(all_res)} in {meta['elapsed_sec']}s", flush=True)
    if saved < int(0.70 * num_episodes):
        raise RuntimeError(f"Insufficient episodes saved: {saved}/{num_episodes}")


if __name__ == "__main__":
    tyro.cli(main)
