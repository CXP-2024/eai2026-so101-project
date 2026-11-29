"""Evaluate scripted expert across LongSort L1, L2 (train/OOD), and L3 (train/OOD) in parallel."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
import tyro

from eai_so101.envs.tasks import make_env
from eai_so101.experts.scripted import make_scripted_expert


def _eval_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    task, split, seeds = args
    env = make_env(task, split=split, render_obs=False)
    out = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        expert = make_scripted_expert(task, env)
        expert.reset()
        subtasks_seen: list[str] = []
        terminated = truncated = False
        steps = 0
        info: dict[str, Any] = {}
        while not (terminated or truncated):
            action, meta = expert.get_action_and_meta(obs)
            if not subtasks_seen or subtasks_seen[-1] != meta["subtask"]:
                subtasks_seen.append(meta["subtask"])
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
        out.append(
            {
                "seed": int(seed),
                "success": bool(info.get("success", False)),
                "steps": steps,
                "ik_failures": expert.ik_failures,
                "prompt": env.prompt,
                "num_subtasks": len(subtasks_seen),
            }
        )
    return out


def eval_longsort_task(
    task: str,
    split: str,
    num_episodes: int = 30,
    seed_start: int = 0,
    num_workers: int = 4,
    save_gif: bool = True,
    out_dir: Path = Path("outputs/eval"),
) -> dict:
    t0 = time.time()
    seeds = [seed_start + i for i in range(num_episodes)]
    if num_workers > 1 and num_episodes >= num_workers:
        ctx = mp.get_context("spawn")
        shards = [seeds[w::num_workers] for w in range(num_workers)]
        with ctx.Pool(processes=num_workers) as pool:
            parts = pool.map(_eval_worker, [(task, split, sh) for sh in shards if sh])
        records = [r for p in parts for r in p]
        records.sort(key=lambda r: r["seed"])
    else:
        records = _eval_worker((task, split, seeds))

    if save_gif:
        env_vis = make_env(task, split=split, render_obs=True, rt_spp=4)
        obs, _ = env_vis.reset(seed=seed_start)
        ex = make_scripted_expert(task, env_vis)
        ex.reset()
        frames = [obs["images"]["front"]]
        term = trunc = False
        st = 0
        info: dict[str, Any] = {}
        while not (term or trunc):
            act, _ = ex.get_action_and_meta(obs)
            obs, _, term, trunc, info = env_vis.step(act)
            st += 1
            if st % 5 == 0 or term or trunc:
                frames.append(obs["images"]["front"])
        gif_path = out_dir / f"{task}_{split}_seed{seed_start}_{'ok' if info.get('success') else 'fail'}.gif"
        imageio.mimsave(gif_path, frames, fps=12, loop=0)

    elapsed = time.time() - t0
    succ = [r["success"] for r in records]
    succ_steps = [r["steps"] for r in records if r["success"]]
    return {
        "task": task,
        "split": split,
        "num_episodes": num_episodes,
        "success_count": int(sum(succ)),
        "success_rate": float(np.mean(succ)),
        "mean_steps_all": float(np.mean([r["steps"] for r in records])),
        "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "total_ik_failures": int(sum(r["ik_failures"] for r in records)),
        "elapsed_sec": round(elapsed, 2),
        "episodes": records,
    }


def main(num_episodes: int = 30, seed_start: int = 0, num_workers: int = 4, out_dir: str = "outputs/eval") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    suites = [
        ("longsort_l1", "train"),
        ("longsort_l2", "train"),
        ("longsort_l2", "ood"),
        ("longsort_l3", "train"),
        ("longsort_l3", "ood"),
    ]
    results = {}
    for task, split in suites:
        res = eval_longsort_task(
            task, split, num_episodes=num_episodes, seed_start=seed_start, num_workers=num_workers, out_dir=out_path
        )
        key = f"{task}_{split}"
        results[key] = res
        print(
            f"[{key:18s}] success={res['success_count']:2d}/{res['num_episodes']:2d} "
            f"({res['success_rate']*100:5.1f}%) | mean_steps={res['mean_steps_all']:5.1f} "
            f"| ik_fails={res['total_ik_failures']} | time={res['elapsed_sec']:.1f}s",
            flush=True,
        )
    json_path = out_path / "longsort_expert_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {json_path}")


if __name__ == "__main__":
    tyro.cli(main)
