"""Collect height-generalizable PickSkill trajectories spanning z_grasp in [1.6 cm, 7.6 cm].

Closes the single-height limitation (z=1.6 cm tabletop cubes only) so ONE unified PickSkill (v4)
can grasp objects at any reasonable tabletop height from arbitrary starting poses:
  1. `stacked_top_pick`       (40%): Picking the top cube off 2-cube (z=4.6cm) and 3-cube (z=7.6cm) stacks.
  2. `cup_handle_pick`        (35%): Grasping hollow opaque cup top handles (z in [4.2cm, 6.2cm],
                                     including exact M2 Shell Game gray cups at z=5.3cm).
  3. `pedestal_var_height`    (25%): Picking cubes resting on continuously varied pedestals
                                     (h in [0.8cm, 5.2cm] -> continuous z_grasp in [2.4cm, 6.8cm]).

Every frame stores pixel-exact distorted front-camera `target_norm` projected from the 3D grasp point.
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
from scripts.collect_any_start_skills import _sample_random_arm_q6, _set_arm_pose_instant
from scripts.collect_skill_coverage import (
    CUBE_COLORS,
    CUBE_NAMES,
    _sample_free_xy,
    project_world_to_front_norm,
)


def _add_cup_actor(scene: sapien.Scene, name: str, wall_h: float = 0.038, body_rgba=(0.46, 0.49, 0.54, 1.0)) -> sapien.Entity:
    body_mat = sapien.render.RenderMaterial()
    body_mat.base_color = np.array(body_rgba, dtype=np.float32)
    body_mat.roughness = 0.6
    handle_mat = sapien.render.RenderMaterial()
    handle_mat.base_color = np.array([0.24, 0.26, 0.30, 1.0], dtype=np.float32)
    handle_mat.roughness = 0.55
    phys = scene.create_physical_material(static_friction=1.5, dynamic_friction=1.3, restitution=0.02)

    b = scene.create_actor_builder()
    wall_t, inner_half, roof_t, knob_h = 0.004, 0.022, 0.004, 0.022
    outer_half = inner_half + wall_t
    for pos, hs in [
        ([outer_half - wall_t / 2, 0.0, wall_h / 2], [wall_t / 2, outer_half, wall_h / 2]),
        ([-(outer_half - wall_t / 2), 0.0, wall_h / 2], [wall_t / 2, outer_half, wall_h / 2]),
        ([0.0, outer_half - wall_t / 2, wall_h / 2], [outer_half, wall_t / 2, wall_h / 2]),
        ([0.0, -(outer_half - wall_t / 2), wall_h / 2], [outer_half, wall_t / 2, wall_h / 2]),
    ]:
        b.add_box_visual(pose=sapien.Pose(pos), half_size=hs, material=body_mat)
        b.add_box_collision(pose=sapien.Pose(pos), half_size=hs, material=phys, density=500.0)
    roof_z = wall_h + roof_t / 2
    b.add_box_visual(pose=sapien.Pose([0.0, 0.0, roof_z]), half_size=[outer_half, outer_half, roof_t / 2], material=body_mat)
    b.add_box_collision(pose=sapien.Pose([0.0, 0.0, roof_z]), half_size=[outer_half, outer_half, roof_t / 2], material=phys, density=500.0)
    knob_z = wall_h + roof_t + knob_h / 2
    b.add_box_visual(pose=sapien.Pose([0.0, 0.0, knob_z]), half_size=[0.013, 0.013, knob_h / 2], material=handle_mat)
    b.add_box_collision(pose=sapien.Pose([0.0, 0.0, knob_z]), half_size=[0.013, 0.013, knob_h / 2], material=phys, density=500.0)
    actor = b.build(name=name)
    actor.set_pose(sapien.Pose([0.0, 0.0, -5.0]))
    return actor


def _add_pedestal(scene: sapien.Scene, name: str, height: float) -> sapien.Entity:
    mat = sapien.render.RenderMaterial()
    mat.base_color = np.array([0.62, 0.62, 0.60, 1.0], dtype=np.float32)
    mat.roughness = 0.7
    phys = scene.create_physical_material(static_friction=1.5, dynamic_friction=1.3, restitution=0.02)
    b = scene.create_actor_builder()
    hs = [0.024, 0.024, height / 2.0]
    b.add_box_visual(half_size=hs, material=mat)
    b.add_box_collision(half_size=hs, material=phys)
    act = b.build_static(name=name)
    act.set_pose(sapien.Pose([0.0, 0.0, -5.0]))
    return act


def _plan_height_pick(
    env: LongSortEnv,
    arm: Literal["left", "right"],
    grasp_xyz: np.ndarray,
    sub_label: str,
    jaw_offset: float = 0.023,
) -> tuple[list[tuple[np.ndarray, str, str, str]], tuple[float, float], bool]:
    """Plan a smooth top-down pick at arbitrary grasp height `grasp_xyz[2]` from current arm pose."""
    q_l0 = env.left_robot.get_qpos().copy()
    q_r0 = env.right_robot.get_qpos().copy()
    is_left = arm == "left"
    kin = env.left_kin if is_left else env.right_kin
    q_arm0 = (q_l0 if is_left else q_r0).copy()
    q_other = (q_r0 if is_left else q_l0).copy()
    q_start12 = np.concatenate([q_l0, q_r0])

    target_norm = project_world_to_front_norm(env, grasp_xyz)
    gz = float(grasp_xyz[2])
    approach_z = min(0.155, max(0.105, gz + 0.068))
    lift_z = min(0.165, max(0.125, gz + 0.075))

    wps6: list[Waypoint] = []
    # Find feasible yaw among 0, +pi/2, -pi/2
    best_yaw = None
    for cand in (0.0, np.pi / 2.0, -np.pi / 2.0):
        _, ok_g = _solve_arm_ik(kin, grasp_xyz, cand, q_arm0, GRIPPER_OPEN, jaw_offset)
        _, ok_a = _solve_arm_ik(kin, np.array([grasp_xyz[0], grasp_xyz[1], approach_z]), cand, q_arm0, GRIPPER_OPEN, jaw_offset)
        if ok_g and ok_a:
            best_yaw = cand
            break
    if best_yaw is None:
        return [], target_norm, False

    q_above, ok1 = _solve_arm_ik(kin, np.array([grasp_xyz[0], grasp_xyz[1], approach_z]), best_yaw, q_arm0, GRIPPER_OPEN, jaw_offset)
    wps6.append(Waypoint(q_above, 22, "approach", sub_label, arm))

    q_grasp_open, ok2 = _solve_arm_ik(kin, grasp_xyz, best_yaw, q_above, GRIPPER_OPEN, jaw_offset)
    wps6.append(Waypoint(q_grasp_open, 16, "descend", sub_label, arm))

    q_closed = q_grasp_open.copy()
    q_closed[5] = GRIPPER_CLOSED
    wps6.append(Waypoint(q_closed, 12, "close", sub_label, arm))
    wps6.append(Waypoint(q_closed.copy(), 6, "hold_grasp", sub_label, arm))

    q_lift, ok3 = _solve_arm_ik(kin, np.array([grasp_xyz[0], grasp_xyz[1], lift_z]), best_yaw, q_closed, GRIPPER_CLOSED, jaw_offset)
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


def _collect_worker_mh(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    worker_id, quotas, seed_base, save_images, rt_spp, jpeg_quality, out_dir_str = args
    out_dir = Path(out_dir_str)
    env = LongSortEnv(split="train", render_obs=save_images, rt_spp=rt_spp)

    # Pre-create reusable hollow cups (3 heights: 0.030, 0.038 [M2 exact], 0.044) & 3 pedestals (0.015, 0.030, 0.045)
    cups_by_h = {
        0.030: [_add_cup_actor(env.scene, f"cup30_{i}", wall_h=0.030) for i in range(3)],
        0.038: [_add_cup_actor(env.scene, f"cup38_{i}", wall_h=0.038) for i in range(3)],
        0.044: [_add_cup_actor(env.scene, f"cup44_{i}", wall_h=0.044) for i in range(3)],
    }
    peds_by_h = {
        0.015: _add_pedestal(env.scene, "ped15", 0.015),
        0.030: _add_pedestal(env.scene, "ped30", 0.030),
        0.045: _add_pedestal(env.scene, "ped45", 0.045),
    }

    def _hide_extras() -> None:
        for clist in cups_by_h.values():
            for c in clist:
                c.set_pose(sapien.Pose([0.0, 0.0, -5.0]))
                b = c.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                if b is not None:
                    b.set_linear_velocity([0, 0, 0])
                    b.set_angular_velocity([0, 0, 0])
        for p in peds_by_h.values():
            p.set_pose(sapien.Pose([0.0, 0.0, -5.0]))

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
            _hide_extras()

            arm: Literal["left", "right"] = "left" if rng.random() < 0.5 else "right"
            kin = env.left_kin if arm == "left" else env.right_kin
            y_arm = (-0.055, 0.235) if arm == "left" else (-0.235, 0.055)

            names = list(CUBE_NAMES)
            rng.shuffle(names)
            c0, c1, c2, c3 = names

            # Random start pose 50% aerial, 50% home
            if rng.random() < 0.5:
                q_init = _sample_random_arm_q6(kin, rng, (0.165, 0.315), y_arm, (0.095, 0.145), float(rng.uniform(0.1, 0.9)))
                if q_init is not None:
                    _set_arm_pose_instant(env, arm, q_init)

            target_actor = None
            init_z = 0.0
            grasp_xyz = None
            sub_label = ""

            if regime == "stacked_top_pick":
                # 2-cube (65%) or 3-cube (35%) stack
                n_stack = 3 if rng.random() < 0.35 else 2
                xy = _sample_free_xy(rng, (0.180, 0.305), y_arm, [], min_sep=0.06)
                if xy is None:
                    continue
                for k in range(n_stack):
                    env.cubes[names[k]].set_pose(sapien.Pose([xy[0], xy[1], CUBE_HALF_SIZE + k * CUBE_SIZE + 0.0005]))
                # Place remaining cubes elsewhere as distractors
                occ = [xy]
                for k in range(n_stack, 4):
                    xyd = _sample_free_xy(rng, (0.175, 0.320), (-0.23, 0.23), occ, min_sep=0.065)
                    if xyd is not None:
                        occ.append(xyd)
                        env.cubes[names[k]].set_pose(sapien.Pose([xyd[0], xyd[1], CUBE_HALF_SIZE + 0.0005]))
                for _ in range(15):
                    env.scene.step()
                top_name = names[n_stack - 1]
                target_actor = env.cubes[top_name]
                p_top = target_actor.get_pose().p
                init_z = float(p_top[2])
                grasp_xyz = np.array([float(p_top[0]), float(p_top[1]), init_z], dtype=np.float64)
                sub_label = f"{arm} arm: pick the {CUBE_COLORS[top_name]} cube"

            elif regime == "cup_handle_pick":
                # Hide cubes inside 3 cups (with 60% exact M2 height 0.038, 20% 0.030, 20% 0.044)
                r_h = rng.random()
                wh = 0.038 if r_h < 0.60 else (0.030 if r_h < 0.80 else 0.044)
                cups = cups_by_h[wh]
                # 50% exact M2 3-slot layout, 50% randomized positions
                if rng.random() < 0.50:
                    slots = [(0.245, -0.155), (0.245, 0.000), (0.245, 0.155)]
                    tgt_idx = 2 if (arm == "left" and rng.random() < 0.6) else (0 if (arm == "right" and rng.random() < 0.6) else 1)
                else:
                    s_tgt = _sample_free_xy(rng, (0.185, 0.300), y_arm, [], min_sep=0.075)
                    if s_tgt is None:
                        continue
                    occ = [s_tgt]
                    slots = [s_tgt]
                    for _ in range(2):
                        sd = _sample_free_xy(rng, (0.185, 0.305), (-0.22, 0.22), occ, min_sep=0.085)
                        if sd is None:
                            break
                        occ.append(sd)
                        slots.append(sd)
                    if len(slots) < 3:
                        continue
                    tgt_idx = 0

                for i in range(3):
                    sx, sy = slots[i]
                    cups[i].set_pose(sapien.Pose([sx, sy, 0.001]))
                    env.cubes[names[i]].set_pose(sapien.Pose([sx, sy, CUBE_HALF_SIZE + 0.0005]))
                env.cubes[names[3]].set_pose(sapien.Pose([0.0, 0.0, -5.0]))
                for _ in range(12):
                    env.scene.step()

                target_actor = cups[tgt_idx]
                p_cup = target_actor.get_pose().p
                init_z = float(p_cup[2])
                handle_z = wh + 0.004 + 0.011  # center of top handle knob
                grasp_xyz = np.array([float(p_cup[0]), float(p_cup[1]), handle_z], dtype=np.float64)
                sub_label = f"{arm} arm: pick the gray cup"

            elif regime == "pedestal_var_height":
                ph = float(rng.choice([0.015, 0.030, 0.045]))
                ped = peds_by_h[ph]
                xy = _sample_free_xy(rng, (0.180, 0.305), y_arm, [], min_sep=0.06)
                if xy is None:
                    continue
                ped.set_pose(sapien.Pose([xy[0], xy[1], ph / 2.0]))
                env.cubes[c0].set_pose(sapien.Pose([xy[0], xy[1], ph + CUBE_HALF_SIZE + 0.0005]))
                occ = [xy]
                for cn in (c1, c2, c3):
                    xyd = _sample_free_xy(rng, (0.175, 0.320), (-0.23, 0.23), occ, min_sep=0.065)
                    if xyd is not None:
                        occ.append(xyd)
                        env.cubes[cn].set_pose(sapien.Pose([xyd[0], xyd[1], CUBE_HALF_SIZE + 0.0005]))
                for _ in range(15):
                    env.scene.step()
                target_actor = env.cubes[c0]
                p_c = target_actor.get_pose().p
                init_z = float(p_c[2])
                grasp_xyz = np.array([float(p_c[0]), float(p_c[1]), init_z], dtype=np.float64)
                sub_label = f"{arm} arm: pick the {CUBE_COLORS[c0]} cube"
            else:
                raise ValueError(regime)

            env.scene.update_render()
            obs = env.get_observation()
            plan, target_norm, ik_ok = _plan_height_pick(env, arm, grasp_xyz, sub_label)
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

            end_z = float(target_actor.get_pose().p[2])
            if (end_z - init_z) < 0.042:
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
                "prompt": np.asarray(f"Multi-height grasp ({regime})"),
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
            if saved_n % 4 == 0 or saved_n == target_n:
                print(f"[w{worker_id}] {regime}: {saved_n}/{target_n} (tries={tries}, elapsed={time.time()-t0:.1f}s)", flush=True)

    env.close()
    return results


def main(
    n_stack: int = 64,
    n_cup: int = 56,
    n_pedestal: int = 40,
    seed_start: int = 95000,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 8,
    out_dir: str = "data/sim_trajectories_v4/multi_height_pick",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    targets = {
        "stacked_top_pick": n_stack,
        "cup_handle_pick": n_cup,
        "pedestal_var_height": n_pedestal,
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
        raw_results.extend(_collect_worker_mh(worker_args[0]))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            for res in pool.map(_collect_worker_mh, worker_args):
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

    summary = {"task": "multi_height_pick", "saved_total": ep_idx, "saved_by_regime": saved_by_reg, "elapsed_sec": round(time.time() - t0, 1), "episodes": manifest_eps}
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[MULTI_HEIGHT_V4] saved {ep_idx} episodes ({saved_by_reg}) in {summary['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
