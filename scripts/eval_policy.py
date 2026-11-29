"""Closed-loop simulation evaluation for trained ACT / LangACT / SmolVLA policies."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import tyro

from eai_so101.envs.tasks import make_env
from eai_so101.policies.act import ACTPolicyRunner
from eai_so101.policies.lang_act import LangACTPolicyRunner


def evaluate_policy_on_task(
    task: str,
    checkpoint: str,
    backend: str = "act",
    num_episodes: int = 50,
    seed_start: int = 0,
    replan_every: int = 8,
    temporal_ensemble: bool = False,
    ensemble_m: float = 0.03,
    save_gif: bool = True,
    rt_spp: int = 2,
    out_dir: Path = Path("outputs/eval"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "act":
        runner: Any = ACTPolicyRunner(
            checkpoint_path=checkpoint,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
        )
    elif backend == "lang_act":
        runner = LangACTPolicyRunner(
            checkpoint_path=checkpoint,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    env = make_env(task, render_obs=True, rt_spp=rt_spp)
    records = []
    latencies_ms = []
    t0 = time.time()

    saved_ok_gif = False
    saved_fail_gif = False

    for i in range(num_episodes):
        seed = seed_start + i
        obs, _ = env.reset(seed=seed)
        runner.reset()

        frames = [obs["images"]["front"]] if save_gif else []
        terminated = False
        truncated = False
        steps = 0
        info: dict[str, Any] = {}

        while not (terminated or truncated):
            t_inf0 = time.perf_counter()
            act = runner.get_step_action(obs)
            latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)
            if env.mode == "single_arm" and act.shape[0] == 12:
                act = act[6:12]
            obs, _, terminated, truncated, info = env.step(act)
            steps += 1
            if save_gif and (steps % 4 == 0 or terminated or truncated):
                frames.append(obs["images"]["front"])

        ok = bool(info.get("success", False))
        rec: dict[str, Any] = {"seed": seed, "success": ok, "steps": steps}
        for k in ("cube_bottom_height", "xy_dist", "dz", "red_in_right", "green_in_left"):
            if k in info:
                v = info[k]
                rec[k] = float(v) if isinstance(v, (int, float, np.floating)) else bool(v)
        records.append(rec)

        if save_gif and frames:
            if ok and not saved_ok_gif:
                imageio.mimsave(out_dir / f"{backend}_{task}_seed{seed}_ok.gif", frames, fps=12, loop=0)
                saved_ok_gif = True
            elif (not ok) and not saved_fail_gif:
                imageio.mimsave(out_dir / f"{backend}_{task}_seed{seed}_fail.gif", frames, fps=12, loop=0)
                saved_fail_gif = True

        if (i + 1) % 10 == 0 or (i + 1) == num_episodes:
            so_far = sum(r["success"] for r in records)
            print(
                f"  [{backend}:{task}] {i+1:2d}/{num_episodes} -> {so_far}/{i+1} ({so_far/(i+1)*100:5.1f}%)",
                flush=True,
            )

    elapsed = time.time() - t0
    succ = [r["success"] for r in records]
    succ_steps = [r["steps"] for r in records if r["success"]]
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    return {
        "task": task,
        "backend": backend,
        "checkpoint": str(checkpoint),
        "num_episodes": num_episodes,
        "replan_every": replan_every,
        "temporal_ensemble": temporal_ensemble,
        "success_count": int(sum(succ)),
        "success_rate": float(np.mean(succ)),
        "mean_steps_all": float(np.mean([r["steps"] for r in records])),
        "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "mean_step_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "elapsed_sec": round(elapsed, 2),
        "episodes": records,
    }


def main(
    task: str = "lift",
    checkpoint: str = "outputs/runs/act_lift/best.pt",
    backend: str = "act",
    num_episodes: int = 50,
    seed_start: int = 0,
    replan_every: int = 8,
    temporal_ensemble: bool = False,
    ensemble_m: float = 0.03,
    out_json: str | None = None,
) -> None:
    res = evaluate_policy_on_task(
        task=task,
        checkpoint=checkpoint,
        backend=backend,
        num_episodes=num_episodes,
        seed_start=seed_start,
        replan_every=replan_every,
        temporal_ensemble=temporal_ensemble,
        ensemble_m=ensemble_m,
    )
    out_path = Path(out_json) if out_json else Path("outputs/eval") / f"{backend}_{task}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(
        f"FINAL [{backend}:{task}] {res['success_count']}/{res['num_episodes']} "
        f"({res['success_rate']*100:.1f}%) | VRAM={res['peak_vram_mb']:.0f}MB -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    tyro.cli(main)
