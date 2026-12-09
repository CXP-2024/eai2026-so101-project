"""Train LangACT-Atomic (hierarchical executor) or LangACT-Flat (B1 baseline)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import tyro

from eai_so101.policies.dataset import TrajectoryChunkDataset, dataloader_worker_init
from eai_so101.policies.lang_act import LangACTConfig, LangACTPolicy, TextEncoderCache


def main(
    mode: str = "atomic",  # "atomic" | "flat"
    skill_filter: str = "all",  # "all" | "pick" | "place"
    visual_prompt: bool = False,
    data_root: str = "data/sim_trajectories",
    dirs: tuple[str, ...] = ("longsort_l1_train", "longsort_l2_train", "longsort_l3_train"),
    out_dir: str | None = None,
    steps: int = 22000,
    batch_size: int = 64,
    chunk_size: int = 24,
    img_h: int = 240,
    img_w: int = 320,
    d_model: int = 256,
    dim_feedforward: int = 1024,
    num_encoder_layers: int = 4,
    num_decoder_layers: int = 4,
    lr: float = 1e-4,
    backbone_lr: float = 1.5e-5,
    kl_weight: float = 5.0,
    num_workers: int = 8,
    save_every: int = 4000,
    text_model: str = "BAAI/bge-small-en-v1.5",
    seed: int = 42,
    resume_from: str | None = None,
    dir_boosts: tuple[str, ...] = (),  # e.g. ("multi_height_pick=3.0", "full_yaw_pick=1.5")
) -> None:
    assert mode in ("atomic", "flat"), f"Unknown mode: {mode}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    root = Path(data_root)
    candidate_dirs = [root / d for d in dirs]
    task_dirs = [d for d in candidate_dirs if d.is_dir() and list(d.glob("episode_*.npz"))]
    if not task_dirs:
        raise RuntimeError(f"No trajectory directories found under {root}")

    run_dir = Path(out_dir) if out_dir else Path("outputs/runs") / f"lang_act_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)

    boost_map: dict[str, float] = {}
    for spec in dir_boosts:
        if "=" in spec:
            k, v = spec.split("=", 1)
            boost_map[k.strip()] = float(v.strip())

    atomic_subtasks = mode == "atomic"
    dataset = TrajectoryChunkDataset(
        task_dirs=task_dirs,
        chunk_size=chunk_size,
        img_hw=(img_h, img_w),
        unified_dual_arm=True,
        atomic_subtasks=atomic_subtasks,
        skill_filter=None if skill_filter == "all" else skill_filter,
        visual_prompt=visual_prompt,
        augment=True,
        dir_weight_boosts=boost_map or None,
    )
    if boost_map:
        print(f"[LangACT:{mode}] Applied dir_weight_boosts={boost_map}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_enc = TextEncoderCache(model_name=text_model, device=str(device))

    # Pre-warm text cache with all unique prompts in dataset
    unique_prompts = sorted(
        {
            str(ep.subtask[t]) if atomic_subtasks else ep.prompt
            for ep in dataset.episodes
            for t in range(ep.num_steps)
        }
    )
    print(f"[LangACT:{mode}] Pre-encoding {len(unique_prompts)} unique prompts...", flush=True)
    text_enc.encode(unique_prompts, torch.device("cpu"))

    cfg = LangACTConfig(
        state_dim=12,
        action_dim=12,
        num_cams=3,
        chunk_size=chunk_size,
        img_h=img_h,
        img_w=img_w,
        d_model=d_model,
        dim_feedforward=dim_feedforward,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        text_dim=text_enc.embed_dim,
        text_model_name=text_model,
        kl_weight=kl_weight,
        pretrained_backbone=True,
        visual_prompt=visual_prompt,
    )
    model = LangACTPolicy(cfg).to(device)
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        print(f"[LangACT:{mode}] Resumed weights from {resume_from}", flush=True)

    backbone_params = list(model.vision_encoder.stem.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr},
            {"params": backbone_params, "lr": backbone_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-6)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(dataset.episode_weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=dataloader_worker_init if num_workers > 0 else None,
    )

    print(
        f"[LangACT:{mode}] dirs={[d.name for d in task_dirs]} episodes={len(dataset.episodes)} "
        f"samples={len(dataset)} steps={steps} text_dim={text_enc.embed_dim}",
        flush=True,
    )

    history: list[dict[str, float]] = []
    data_iter = iter(loader)
    t0 = time.time()
    best_l1 = float("inf")
    ema_loss = 0.0
    ema_l1 = 0.0
    ema_kl = 0.0

    model.train()
    for step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        imgs = batch["images"].to(device, non_blocking=True)
        state = batch["state"].to(device, non_blocking=True)
        action = batch["action"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)
        text_emb = text_enc.encode(batch["prompt"], device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, metrics = model.compute_loss(imgs, state, text_emb, action, is_pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        alpha = 0.05 if step > 20 else 1.0 / step
        ema_loss = (1 - alpha) * ema_loss + alpha * metrics["loss"]
        ema_l1 = (1 - alpha) * ema_l1 + alpha * metrics["l1"]
        ema_kl = (1 - alpha) * ema_kl + alpha * metrics["kl"]

        if step % 250 == 0 or step == 1:
            elapsed = time.time() - t0
            rec = {
                "step": step,
                "loss": round(ema_loss, 5),
                "l1": round(ema_l1, 5),
                "kl": round(ema_kl, 5),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "elapsed_s": round(elapsed, 1),
            }
            history.append(rec)
            if step % 1000 == 0 or step == 1 or step == steps:
                print(
                    f"  step {step:5d}/{steps} | loss={ema_loss:.4f} l1={ema_l1:.4f} kl={ema_kl:.4f} "
                    f"| lr={rec['lr']:.2e} | {elapsed:.1f}s",
                    flush=True,
                )

        if (step % save_every == 0) or (step == steps):
            ckpt_payload = {
                "config": vars(cfg),
                "stats": dataset.stats_dict(),
                "model": model.state_dict(),
                "step": step,
                "mode": mode,
            }
            torch.save(ckpt_payload, run_dir / f"ckpt_{step}.pt")
            if ema_l1 < best_l1:
                best_l1 = ema_l1
                torch.save(ckpt_payload, run_dir / "best.pt")

    torch.save(
        {
            "config": vars(cfg),
            "stats": dataset.stats_dict(),
            "model": model.state_dict(),
            "step": steps,
            "mode": mode,
        },
        run_dir / "last.pt",
    )
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(
            {"mode": mode, "config": vars(cfg), "dirs": [d.name for d in task_dirs], "history": history},
            f,
            indent=2,
        )
    print(f"[LangACT:{mode}] Finished in {time.time() - t0:.1f}s -> {run_dir}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
