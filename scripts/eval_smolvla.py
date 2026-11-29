"""Evaluate fine-tuned SmolVLA policy closed-loop on Lift, Stack, and Sort (run inside `.venv_smolvla`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import imageio.v2 as imageio
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import numpy as np
import torch
import tyro

from eai_so101.envs.tasks import make_env


def _obs_to_smolvla_batch(obs: dict[str, Any], prompt: str, device: torch.device) -> dict[str, Any]:
    imgs = obs["images"]

    def _prep(rgb: np.ndarray) -> torch.Tensor:
        if rgb.shape[:2] != (256, 256):
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

    front = _prep(imgs["front"])
    lw = _prep(imgs["left_wrist"]) if "left_wrist" in imgs else torch.zeros_like(front)
    rw_arr = imgs.get("right_wrist", imgs.get("wrist", np.zeros_like(imgs["front"])))
    rw = _prep(rw_arr)

    st = obs["state"]
    state12 = np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
    return {
        "observation.images.camera1": front,
        "observation.images.camera2": lw,
        "observation.images.camera3": rw,
        "observation.state": torch.from_numpy(state12).unsqueeze(0).to(device),
        "task": [prompt],
    }


def eval_task(
    policy: SmolVLAPolicy,
    task: str,
    num_episodes: int = 30,
    seed_start: int = 0,
    rt_spp: int = 2,
    save_gif: bool = True,
    out_dir: Path = Path("outputs/eval"),
    use_atomic_lift_prompt: bool = False,
) -> dict[str, Any]:
    # Optional prompt override when evaluating an atomically-trained SmolVLA on single-step Lift
    device = next(policy.parameters()).device
    env = make_env(task, render_obs=True, rt_spp=rt_spp)
    records = []
    latencies_ms = []
    t0 = time.time()
    saved_gif = False

    prompt_override = "right arm: pick the red cube" if (use_atomic_lift_prompt and task == "lift") else None

    for i in range(num_episodes):
        seed = seed_start + i
        obs, _ = env.reset(seed=seed)
        policy.reset()
        frames = [obs["images"]["front"]] if save_gif else []
        term = trunc = False
        steps = 0
        info: dict[str, Any] = {}

        while not (term or trunc):
            prompt = prompt_override or obs["prompt"]
            batch = _obs_to_smolvla_batch(obs, prompt, device)
            t_inf0 = time.perf_counter()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                act_t = policy.select_action(batch)
            latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)
            act = act_t[0].float().cpu().numpy()
            if env.mode == "single_arm" and act.shape[0] == 12:
                act = act[6:12]
            obs, _, term, trunc, info = env.step(act)
            steps += 1
            if save_gif and (steps % 4 == 0 or term or trunc):
                frames.append(obs["images"]["front"])

        ok = bool(info.get("success", False))
        records.append({"seed": seed, "success": ok, "steps": steps})
        if save_gif and frames and (ok or i == num_episodes - 1) and not saved_gif:
            imageio.mimsave(out_dir / f"smolvla_{task}_seed{seed}_{'ok' if ok else 'fail'}.gif", frames, fps=12, loop=0)
            saved_gif = True

    succ = [r["success"] for r in records]
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    return {
        "task": task,
        "backend": "smolvla",
        "num_episodes": num_episodes,
        "success_count": int(sum(succ)),
        "success_rate": float(np.mean(succ)),
        "mean_steps_all": float(np.mean([r["steps"] for r in records])),
        "mean_step_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "elapsed_sec": round(time.time() - t0, 2),
        "episodes": records,
    }


def main(
    checkpoint_dir: str = "outputs/runs/smolvla_multitask/best",
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    num_episodes: int = 30,
    seed_start: int = 0,
    out_dir: str = "outputs/eval",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir).to(device)
    policy.eval()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        res = eval_task(policy, task, num_episodes=num_episodes, seed_start=seed_start, out_dir=out_path)
        p = out_path / f"smolvla_{task}_eval.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(
            f"[SmolVLA:{task}] {res['success_count']}/{res['num_episodes']} "
            f"({res['success_rate']*100:.1f}%) | lat={res['mean_step_latency_ms']:.2f}ms/step "
            f"| VRAM={res['peak_vram_mb']:.0f}MB -> {p}",
            flush=True,
        )


if __name__ == "__main__":
    tyro.cli(main)
