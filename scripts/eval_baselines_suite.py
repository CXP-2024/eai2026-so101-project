"""Controlled baseline evaluation suite for Course Project Track 1 (SO-101).

Evaluates:
  - B1 (Flat End-to-End LangACT, 360x480 d384, no VLM, no skills) on LongSort L2-OOD & L3-OOD (5 seeds)
  - B2a (Hierarchical VLM + Monolithic Atomic LangACT, no MoE, no Visual Prompt) on L2-OOD (5 seeds) & L3-OOD (3 seeds)
  - B2b (Hierarchical VLM + Language-Only MoE, no Visual Prompt) on L2-OOD (5 seeds) & L3-OOD (3 seeds)
  - Real-Robot Held-Out Comparison: No-Aug ACT vs 5-Augmentation ACT on official 10% validation split (`lift` & `sort`)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro

from eai_so101.envs.longsort import LongSortL2Env, LongSortL3Env
from eai_so101.policies.lang_act import LangACTPolicyRunner
from eai_so101.vlm.client import ParateraVLMClient, read_api_key_file
from eai_so101.vlm.skill_agent import EmbodiedSkillAgent
from scripts.eval_skill_agent_suite import _run_longsort_eval
from scripts.train_real_act import RealAugmentedChunkDataset


def eval_flat_baseline(
    ckpt_path: str,
    env_cls,
    name: str,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    max_steps: int = 950,
    replan_every: int = 32,
) -> dict[str, Any]:
    runner = LangACTPolicyRunner(checkpoint_path=ckpt_path, device="cuda", replan_every=replan_every)
    env = env_cls(split="ood", render_obs=True, rt_spp=4, max_steps=max_steps)
    episodes: list[dict[str, Any]] = []
    succ = 0
    t0 = time.time()
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        obs["prompt"] = env.prompt
        runner.reset()
        steps = 0
        term = False
        trunc = False
        info: dict[str, Any] = {}
        while not (term or trunc) and steps < max_steps:
            obs["prompt"] = env.prompt
            act = runner.get_step_action(obs)
            obs, _, term, trunc, info = env.step(act)
            steps += 1
        ok = bool(info.get("success", False))
        succ += int(ok)
        episodes.append({"seed": seed, "success": ok, "steps": steps})
        print(f"[{name}] seed={seed} success={ok} steps={steps}", flush=True)
    env.close()
    return {
        "benchmark": name,
        "checkpoint": ckpt_path,
        "success_count": succ,
        "num_episodes": len(episodes),
        "success_rate": succ / max(len(episodes), 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "episodes": episodes,
    }


def eval_real_heldout_mae(task: str, ckpt_path: str, horizon: int = 16) -> dict[str, Any]:
    from eai_so101.policies.dataset import _decode_view_frame
    from eai_so101.policies.eval_interface import RealACTPolicyRunner

    tdir = Path("data/real_trajectories") / task
    ep_files = sorted(tdir.glob("episode_*.npz"))
    n_val = max(2, int(round(len(ep_files) * 0.10)))
    val_files = ep_files[-n_val:]
    val_ds = RealAugmentedChunkDataset(val_files, chunk_size=45, img_hw=(360, 480), augment=False)
    runner = RealACTPolicyRunner(checkpoint_path=ckpt_path, device="cuda")
    _, _, cfg = runner._models["default"]

    clean_maes, pert_maes = [], []
    rng = np.random.default_rng(2026)
    for ep in val_ds.episodes:
        s_seq, a_seq = val_ds._ep_sa(ep)
        ts = np.linspace(0, max(0, ep.num_steps - horizon - 1), min(12, ep.num_steps)).round().astype(int)
        for t in ts:
            imgs_clean, imgs_pert = {}, {}
            f_rgb = _decode_view_frame(ep.views["front"], int(t), (360, 480))
            imgs_clean["front"] = f_rgb
            imgs_pert["front"] = val_ds._augment_real_rgb(f_rgb, rng)
            if cfg.num_cams == 3:
                lw = _decode_view_frame(ep.views["left_wrist"], int(t), (360, 480))
                rw = _decode_view_frame(ep.views["right_wrist"], int(t), (360, 480))
                imgs_clean["left_wrist"], imgs_clean["right_wrist"] = lw, rw
                imgs_pert["left_wrist"] = val_ds._augment_real_rgb(lw, rng)
                imgs_pert["right_wrist"] = val_ds._augment_real_rgb(rw, rng)
            else:
                wk = "wrist" if "wrist" in ep.views else "right_wrist"
                wr = _decode_view_frame(ep.views[wk], int(t), (360, 480))
                imgs_clean["wrist"] = wr
                imgs_pert["wrist"] = val_ds._augment_real_rgb(wr, rng)

            gt = a_seq[int(t) : int(t) + horizon]
            pred_c = runner.get_action({"images": imgs_clean, "state": s_seq[int(t)], "prompt": ep.prompt}, horizon=horizon)
            s_pert = s_seq[int(t)] + rng.normal(0.0, 0.8, size=s_seq[int(t)].shape).astype(np.float32)
            pred_p = runner.get_action({"images": imgs_pert, "state": s_pert, "prompt": ep.prompt}, horizon=horizon)
            L = min(len(pred_c), len(gt))
            clean_maes.append(float(np.abs(pred_c[:L] - gt[:L]).mean()))
            pert_maes.append(float(np.abs(pred_p[:L] - gt[:L]).mean()))

    c_mae = float(np.mean(clean_maes))
    p_mae = float(np.mean(pert_maes))
    res = {
        "task": task,
        "checkpoint": ckpt_path,
        "num_val_episodes": len(val_files),
        "num_eval_windows": len(clean_maes),
        "clean_h16_mae": round(c_mae, 3),
        "clean_pct_range": round(c_mae / 200.0 * 100.0, 2),
        "perturbed_h16_mae": round(p_mae, 3),
        "perturbed_pct_range": round(p_mae / 200.0 * 100.0, 2),
    }
    print(
        f"[REAL_VAL {task}] {Path(ckpt_path).parent.name} | "
        f"clean_MAE={res['clean_h16_mae']} ({res['clean_pct_range']}%) | "
        f"perturbed_MAE={res['perturbed_h16_mae']} ({res['perturbed_pct_range']}%)",
        flush=True,
    )
    return res


def main(
    mode: str = "b2",  # "b2" | "b1" | "real"
    out_dir: str = "outputs/eval/baselines_course",
    api_key_file: str = "/root/paratera_key",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if mode == "b2":
        os.environ["PARATERA_API_KEY"] = read_api_key_file(api_key_file)
        client = ParateraVLMClient()
        results: dict[str, Any] = {}
        for tag, pick_c, place_c in [
            ("B2a_vlm_monolithic_langact", "outputs/runs/lang_act_atomic_360x480_d384/best.pt", "outputs/runs/lang_act_atomic_360x480_d384/best.pt"),
            ("B2b_vlm_lang_moe_novp", "outputs/runs/moe_pick_360x480_d384/best.pt", "outputs/runs/moe_place_360x480_d384/best.pt"),
        ]:
            agent = EmbodiedSkillAgent.from_checkpoints(
                pick_ckpt=pick_c,
                place_ckpt=place_c,
                vlm_client=client,
                device="cuda",
                replan_every=32,
                window_k=2,
                retract_steps=14,
                max_retries_per_step=2,
                enforce_reachability=False,
                free_place_mode="auto",
                retract_on_retry="only_when_needed",
                enable_memory=True,
            )
            print(f"\n=== [{tag}] L2-OOD (5 seeds) ===", flush=True)
            r_l2 = _run_longsort_eval(agent, LongSortL2Env, f"{tag}_l2", seeds=(0, 1, 2, 3, 4), split="ood", max_steps=950)
            print(f"\n=== [{tag}] L3-OOD (3 seeds) ===", flush=True)
            r_l3 = _run_longsort_eval(agent, LongSortL3Env, f"{tag}_l3", seeds=(0, 1, 2), split="ood", max_steps=1350)
            results[tag] = {"l2_ood": r_l2, "l3_ood": r_l3}
            (out_path / f"{tag}.json").write_text(json.dumps(results[tag], indent=2), encoding="utf-8")
        print(f"B2_DONE -> {out_path}", flush=True)

    elif mode == "b1":
        ckpt = "outputs/runs/flat_lang_act_360x480_d384/best.pt"
        r_l2 = eval_flat_baseline(ckpt, LongSortL2Env, "B1_flat_langact_l2", seeds=(0, 1, 2, 3, 4), max_steps=950)
        r_l3 = eval_flat_baseline(ckpt, LongSortL3Env, "B1_flat_langact_l3", seeds=(0, 1, 2, 3, 4), max_steps=1350)
        res = {"l2_ood": r_l2, "l3_ood": r_l3}
        (out_path / "B1_flat_langact.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"B1_DONE: L2={r_l2['success_count']}/5 L3={r_l3['success_count']}/5", flush=True)

    elif mode == "real":
        out = {}
        for task in ("lift", "sort"):
            out[f"{task}_noaug"] = eval_real_heldout_mae(task, f"outputs/runs/real_act_{task}_noaug_360x480_d384/best.pt")
            out[f"{task}_aug"] = eval_real_heldout_mae(task, f"outputs/runs/real_act_{task}_aug_360x480_d384/best.pt")
        (out_path / "real_aug_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"REAL_BASELINE_DONE -> {out_path / 'real_aug_ablation.json'}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
