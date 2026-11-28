"""Collect subtask-labelled trajectories from the scripted experts on Lift, Stack, and Sort.

Saves each successful episode as a compressed `.npz` file (observations, proprioception,
target joint actions, phase labels, subtask labels) plus a `manifest.json` index so
downstream training scripts (ACT / SmolVLA / Diffusion Policy) can directly ingest or
convert them to LeRobot dataset format.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tyro

from eai_so101.envs.tasks import make_env
from eai_so101.experts.scripted import make_scripted_expert


def collect_task(
    task: str,
    target_successes: int = 20,
    max_attempts: int = 40,
    seed_start: int = 1000,
    jaw_pinch_offset: float = 0.008,
    save_images: bool = True,
    rt_spp: int = 4,
    out_root: Path = Path("data/sim_trajectories"),
) -> dict:
    task_dir = out_root / task
    task_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(task, render_obs=save_images, rt_spp=rt_spp)
    manifest_episodes = []
    attempts = 0
    saved = 0
    t0 = time.time()

    while saved < target_successes and attempts < max_attempts:
        seed = seed_start + attempts
        attempts += 1

        obs, info = env.reset(seed=seed)
        expert = make_scripted_expert(task, env, jaw_pinch_offset=jaw_pinch_offset)
        expert.reset()

        left_states = []
        right_states = []
        actions = []
        phases = []
        subtasks = []
        arms = []
        front_imgs = []
        wrist_imgs = []
        left_wrist_imgs = []
        right_wrist_imgs = []

        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, meta = expert.get_action_and_meta(obs)
            left_states.append(obs["state"]["left_arm"])
            right_states.append(obs["state"]["right_arm"])
            actions.append(action)
            phases.append(meta["phase"])
            subtasks.append(meta["subtask"])
            arms.append(meta["arm"])
            if save_images:
                front_imgs.append(obs["images"]["front"])
                if env.mode == "single_arm":
                    wrist_imgs.append(obs["images"]["wrist"])
                else:
                    left_wrist_imgs.append(obs["images"]["left_wrist"])
                    right_wrist_imgs.append(obs["images"]["right_wrist"])

            obs, reward, terminated, truncated, info = env.step(action)

        success = bool(info.get("success", False))
        if not success:
            continue

        ep_idx = saved
        ep_file = task_dir / f"episode_{ep_idx:04d}.npz"
        payload: dict[str, np.ndarray] = {
            "left_arm": np.asarray(left_states, dtype=np.float32),
            "right_arm": np.asarray(right_states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.float32),
            "phase": np.asarray(phases),
            "subtask": np.asarray(subtasks),
            "arm": np.asarray(arms),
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

        np.savez_compressed(ep_file, **payload)
        saved += 1
        manifest_episodes.append(
            {
                "episode_idx": ep_idx,
                "seed": seed,
                "num_steps": len(actions),
                "file": ep_file.name,
                "unique_subtasks": list(dict.fromkeys(subtasks)),
            }
        )

    elapsed = time.time() - t0
    summary = {
        "task": task,
        "mode": env.mode,
        "prompt": env.prompt,
        "control_freq": env.control_freq,
        "attempts": attempts,
        "saved_successes": saved,
        "collection_success_rate": saved / max(attempts, 1),
        "save_images": save_images,
        "elapsed_sec": round(elapsed, 2),
        "episodes": manifest_episodes,
    }
    with open(task_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[{task.upper():5s}] collected {saved}/{attempts} "
        f"({summary['collection_success_rate']*100:.1f}%) in {elapsed:.1f}s -> {task_dir}"
    )
    return summary


def main(
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    target_successes: int = 20,
    max_attempts: int = 40,
    seed_start: int = 1000,
    jaw_pinch_offset: float = 0.023,
    save_images: bool = True,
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
            out_root=Path(out_root),
        )


if __name__ == "__main__":
    tyro.cli(main)
