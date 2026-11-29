"""Collect subtask-labelled trajectories from scripted experts across Track 1 and LongSort tasks.

Features:
- Supports `lift`, `stack`, `sort`, and `longsort_l1`/`longsort_l2`/`longsort_l3` (with train/ood split).
- Fast pickle-free JPEG-packed `.npz` saving (`--jpeg-quality 92`, ~10-20x smaller & ~50x faster write).
- Optional multi-worker parallel collection (`--num-workers`) using `spawn` multiprocessing.
- Stores non-privileged observations + actions + subtask labels, plus optional `cube_positions` ground truth
  for offline VLM verifier evaluation (never fed to deployable policies).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from eai_so101.data.io import save_episode_npz
from eai_so101.envs.tasks import make_env
from eai_so101.experts.scripted import make_scripted_expert


def _collect_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        worker_id,
        task,
        seeds,
        jaw_pinch_offset,
        save_images,
        rt_spp,
        jpeg_quality,
        split,
        out_dir_str,
    ) = args
    out_dir = Path(out_dir_str)
    env_kwargs: dict[str, Any] = {"render_obs": save_images, "rt_spp": rt_spp}
    if split is not None and task.startswith("longsort"):
        env_kwargs["split"] = split
    env = make_env(task, **env_kwargs)

    results: list[dict[str, Any]] = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        expert = make_scripted_expert(task, env, jaw_pinch_offset=jaw_pinch_offset)
        expert.reset()

        left_states = []
        right_states = []
        actions = []
        phases = []
        subtasks = []
        arms = []
        cube_names = sorted(env.cubes.keys())
        cube_pos_seq = []
        front_imgs = []
        wrist_imgs = []
        left_wrist_imgs = []
        right_wrist_imgs = []

        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        while not (terminated or truncated):
            action, meta = expert.get_action_and_meta(obs)
            left_states.append(obs["state"]["left_arm"])
            right_states.append(obs["state"]["right_arm"])
            actions.append(action)
            phases.append(meta["phase"])
            subtasks.append(meta["subtask"])
            arms.append(meta["arm"])
            cube_pos_seq.append([env.get_cube_pose(cn)[0] for cn in cube_names])

            if save_images:
                front_imgs.append(obs["images"]["front"])
                if env.mode == "single_arm":
                    wrist_imgs.append(obs["images"]["wrist"])
                else:
                    left_wrist_imgs.append(obs["images"]["left_wrist"])
                    right_wrist_imgs.append(obs["images"]["right_wrist"])

            obs, _, terminated, truncated, info = env.step(action)

        success = bool(info.get("success", False))
        if not success:
            results.append({"seed": int(seed), "success": False})
            continue

        tmp_file = out_dir / f".tmp_w{worker_id}_seed{seed}.npz"
        payload: dict[str, Any] = {
            "left_arm": np.asarray(left_states, dtype=np.float32),
            "right_arm": np.asarray(right_states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.float32),
            "phase": np.asarray(phases),
            "subtask": np.asarray(subtasks),
            "arm": np.asarray(arms),
            "cube_names": np.asarray(cube_names),
            "cube_positions": np.asarray(cube_pos_seq, dtype=np.float32),
            "prompt": np.asarray(env.prompt),
            "seed": np.asarray(seed, dtype=np.int64),
        }
        if save_images:
            payload["image_front"] = np.asarray(front_imgs, dtype=np.uint8)
            if env.mode == "single_arm":
                payload["image_wrist"] = np.asarray(wrist_imgs, dtype=np.uint8)
            else:
                payload["image_left_wrist"] = np.asarray(left_wrist_imgs, dtype=np.uint8)
                payload["image_right_wrist"] = np.asarray(right_wrist_imgs, dtype=np.uint8)

        save_episode_npz(tmp_file, payload, jpeg_quality=jpeg_quality)
        results.append(
            {
                "seed": int(seed),
                "success": True,
                "tmp_file": str(tmp_file),
                "num_steps": len(actions),
                "prompt": env.prompt,
                "unique_subtasks": list(dict.fromkeys(subtasks)),
            }
        )
    return results


def collect_task(
    task: str,
    target_successes: int = 20,
    max_attempts: int = 40,
    seed_start: int = 1000,
    jaw_pinch_offset: float = 0.023,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 1,
    split: str | None = None,
    out_root: Path = Path("data/sim_trajectories"),
) -> dict:
    task_dir = out_root / (f"{task}_{split}" if split and task.startswith("longsort") else task)
    task_dir.mkdir(parents=True, exist_ok=True)

    for old in task_dir.glob(".tmp_w*_seed*.npz"):
        old.unlink(missing_ok=True)

    t0 = time.time()
    all_seeds = [seed_start + i for i in range(max_attempts)]
    raw_results: list[dict[str, Any]] = []

    if num_workers <= 1:
        cursor = 0
        succ_so_far = 0
        while succ_so_far < target_successes and cursor < len(all_seeds):
            need = target_successes - succ_so_far
            take = min(max(need, 1), len(all_seeds) - cursor)
            batch = all_seeds[cursor : cursor + take]
            cursor += take
            res = _collect_worker(
                (0, task, batch, jaw_pinch_offset, save_images, rt_spp, jpeg_quality, split, str(task_dir))
            )
            raw_results.extend(res)
            succ_so_far += sum(1 for r in res if r["success"])
    else:
        ctx = mp.get_context("spawn")
        cursor = 0
        succ_so_far = 0
        with ctx.Pool(processes=num_workers) as pool:
            while succ_so_far < target_successes and cursor < len(all_seeds):
                need = target_successes - succ_so_far
                take = min(max(need, num_workers), int(np.ceil(need * 1.15)) + num_workers, len(all_seeds) - cursor)
                batch = all_seeds[cursor : cursor + take]
                cursor += take
                shards = [batch[w::num_workers] for w in range(num_workers)]
                worker_args = [
                    (w, task, shard, jaw_pinch_offset, save_images, rt_spp, jpeg_quality, split, str(task_dir))
                    for w, shard in enumerate(shards)
                    if shard
                ]
                for res in pool.map(_collect_worker, worker_args):
                    raw_results.extend(res)
                    succ_so_far += sum(1 for r in res if r["success"])

    raw_results.sort(key=lambda r: r["seed"])
    attempts = len(raw_results)
    saved = 0
    manifest_episodes = []

    for r in raw_results:
        if not r["success"]:
            continue
        tmp_path = Path(r["tmp_file"])
        if saved >= target_successes:
            tmp_path.unlink(missing_ok=True)
            continue
        ep_idx = saved
        ep_file = task_dir / f"episode_{ep_idx:04d}.npz"
        tmp_path.replace(ep_file)
        saved += 1
        manifest_episodes.append(
            {
                "episode_idx": ep_idx,
                "seed": r["seed"],
                "num_steps": r["num_steps"],
                "prompt": r["prompt"],
                "file": ep_file.name,
                "unique_subtasks": r["unique_subtasks"],
            }
        )

    probe_kwargs: dict[str, Any] = {"render_obs": False}
    if split is not None and task.startswith("longsort"):
        probe_kwargs["split"] = split
    probe_env = make_env(task, **probe_kwargs)
    elapsed = time.time() - t0
    summary = {
        "task": task,
        "split": split,
        "mode": probe_env.mode,
        "prompt": probe_env.prompt,
        "control_freq": probe_env.control_freq,
        "attempts": attempts,
        "saved_successes": saved,
        "collection_success_rate": saved / max(attempts, 1),
        "save_images": save_images,
        "jpeg_quality": jpeg_quality if save_images else 0,
        "rt_spp": rt_spp,
        "elapsed_sec": round(elapsed, 2),
        "episodes": manifest_episodes,
    }
    with open(task_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[{task.upper():11s}] collected {saved}/{attempts} "
        f"({summary['collection_success_rate']*100:.1f}%) in {elapsed:.1f}s -> {task_dir}",
        flush=True,
    )
    return summary


def main(
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    target_successes: int = 20,
    max_attempts: int = 40,
    seed_start: int = 1000,
    jaw_pinch_offset: float = 0.023,
    save_images: bool = True,
    rt_spp: int = 4,
    jpeg_quality: int = 92,
    num_workers: int = 1,
    split: str | None = None,
    out_root: str = "data/sim_trajectories",
) -> None:
    for task in tasks:
        collect_task(
            task=task,
            target_successes=target_successes,
            max_attempts=max_attempts,
            seed_start=seed_start,
            jaw_pinch_offset=jaw_pinch_offset,
            save_images=save_images,
            rt_spp=rt_spp,
            jpeg_quality=jpeg_quality,
            num_workers=num_workers,
            split=split,
            out_root=Path(out_root),
        )


if __name__ == "__main__":
    tyro.cli(main)
