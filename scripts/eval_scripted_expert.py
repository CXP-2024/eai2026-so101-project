"""Evaluate scripted experts across seeded episodes on Lift, Stack, and Sort.

Outputs:
- Console summary table (success rate, mean steps, IK failure rate)
- JSON metrics file (`outputs/eval/scripted_expert_results.json`)
- Optional rollout filmstrips / GIFs for visual verification and report figures
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro

from eai_so101.envs.tasks import make_env
from eai_so101.experts.scripted import make_scripted_expert


def run_task_eval(
    task: str,
    num_episodes: int = 20,
    seed_start: int = 0,
    jaw_pinch_offset: float = 0.023,
    save_video_seeds: Sequence[int] = (0,),
    out_dir: Path = Path("outputs/eval"),
    rt_spp: int = 4,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fast physics-only env for bulk seeded evaluation
    env_fast = make_env(task, render_obs=False)
    env_vis = None

    records = []
    t0 = time.time()

    for i in range(num_episodes):
        seed = seed_start + i
        record_vis = seed in save_video_seeds
        if record_vis:
            if env_vis is None:
                env_vis = make_env(task, render_obs=True, rt_spp=rt_spp)
            env = env_vis
        else:
            env = env_fast

        obs, info = env.reset(seed=seed)
        expert = make_scripted_expert(task, env, jaw_pinch_offset=jaw_pinch_offset)
        expert.reset()

        frames = []
        subtasks_seen: list[str] = []
        terminated = False
        truncated = False
        steps = 0

        if record_vis:
            frames.append(obs["images"]["front"])

        while not (terminated or truncated):
            action, meta = expert.get_action_and_meta(obs)
            if not subtasks_seen or subtasks_seen[-1] != meta["subtask"]:
                subtasks_seen.append(meta["subtask"])
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if record_vis and (steps % 4 == 0 or terminated or truncated):
                frames.append(obs["images"]["front"])

        rec = {
            "seed": seed,
            "success": bool(info.get("success", False)),
            "steps": steps,
            "ik_failures": expert.ik_failures,
            "subtasks": subtasks_seen,
        }
        # Add task-specific diagnostics
        for k in ("cube_bottom_height", "xy_dist", "dz", "red_in_right", "green_in_left"):
            if k in info:
                v = info[k]
                rec[k] = float(v) if isinstance(v, (int, float, np.floating)) else bool(v)
        records.append(rec)

        if record_vis and frames:
            gif_path = out_dir / f"{task}_seed{seed}_{'ok' if rec['success'] else 'fail'}.gif"
            imageio.mimsave(gif_path, frames, fps=10, loop=0)

            # Save a 5-frame keyframe filmstrip for easy inspection
            idxs = np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)
            fig, axes = plt.subplots(1, len(idxs), figsize=(3.0 * len(idxs), 2.4), dpi=160)
            if len(idxs) == 1:
                axes = [axes]
            for ax, fi in zip(axes, idxs):
                ax.imshow(frames[fi])
                ax.set_title(f"frame {fi}", fontsize=9)
                ax.axis("off")
            plt.tight_layout(pad=0.2)
            fig.savefig(out_dir / f"{task}_seed{seed}_strip.png", bbox_inches="tight", dpi=160)
            plt.close(fig)

    elapsed = time.time() - t0
    successes = [r["success"] for r in records]
    succ_steps = [r["steps"] for r in records if r["success"]]
    summary = {
        "task": task,
        "num_episodes": num_episodes,
        "seed_range": [seed_start, seed_start + num_episodes - 1],
        "success_count": int(sum(successes)),
        "success_rate": float(np.mean(successes)),
        "mean_steps_all": float(np.mean([r["steps"] for r in records])),
        "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "total_ik_failures": int(sum(r["ik_failures"] for r in records)),
        "jaw_pinch_offset": jaw_pinch_offset,
        "elapsed_sec": round(elapsed, 2),
        "episodes": records,
    }
    return summary


def main(
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    num_episodes: int = 20,
    seed_start: int = 0,
    jaw_pinch_offset: float = 0.023,
    out_dir: str = "outputs/eval",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for task in tasks:
        res = run_task_eval(
            task=task,
            num_episodes=num_episodes,
            seed_start=seed_start,
            jaw_pinch_offset=jaw_pinch_offset,
            save_video_seeds=(seed_start,),
            out_dir=out_path,
        )
        all_results[task] = res
        print(
            f"[{task.upper():5s}] success = {res['success_count']:2d}/{res['num_episodes']:2d} "
            f"({res['success_rate']*100:5.1f}%) | mean_steps={res['mean_steps_all']:5.1f} "
            f"| ik_fails={res['total_ik_failures']} | time={res['elapsed_sec']:.1f}s"
        )

    json_path = out_path / "scripted_expert_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full evaluation metrics to {json_path}")


if __name__ == "__main__":
    tyro.cli(main)
