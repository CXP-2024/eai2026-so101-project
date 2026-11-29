"""Train single-task ACT policy on Lift, Stack, or Sort with bf16 mixed precision."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import tyro

from eai_so101.policies.act import ACTConfig, ACTPolicy
from eai_so101.policies.dataset import TrajectoryChunkDataset, dataloader_worker_init


def main(
    task: str = "lift",
    data_dir: str | None = None,
    out_dir: str | None = None,
    steps: int = 10000,
    batch_size: int = 64,
    chunk_size: int = 24,
    img_h: int = 240,
    img_w: int = 320,
    d_model: int = 256,
    num_decoder_layers: int = 4,
    lr: float = 1e-4,
    backbone_lr: float = 1.5e-5,
    kl_weight: float = 5.0,
    num_workers: int = 8,
    save_every: int = 2000,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    src_dir = Path(data_dir) if data_dir else Path("data/sim_trajectories") / task
    run_dir = Path(out_dir) if out_dir else Path("outputs/runs") / f"act_{task}"
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = TrajectoryChunkDataset(
        task_dirs=[src_dir],
        chunk_size=chunk_size,
        img_hw=(img_h, img_w),
        unified_dual_arm=False,
        atomic_subtasks=False,
        augment=True,
    )
    sample0 = dataset[0]
    num_cams = int(sample0["images"].shape[0])
    state_dim = int(sample0["state"].shape[0])
    action_dim = int(sample0["action"].shape[1])

    cfg = ACTConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        num_cams=num_cams,
        chunk_size=chunk_size,
        img_h=img_h,
        img_w=img_w,
        d_model=d_model,
        num_decoder_layers=num_decoder_layers,
        kl_weight=kl_weight,
        pretrained_backbone=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ACTPolicy(cfg).to(device)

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

    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=dataloader_worker_init if num_workers > 0 else None,
    )

    print(
        f"[ACT:{task}] episodes={len(dataset.episodes)} samples={len(dataset)} "
        f"cams={num_cams} dims=({state_dim}->{action_dim}) steps={steps} device={device}",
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

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, metrics = model.compute_loss(imgs, state, action, is_pad)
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
                "task": task,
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
            "task": task,
        },
        run_dir / "last.pt",
    )
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"task": task, "config": vars(cfg), "history": history}, f, indent=2)
    print(f"[ACT:{task}] Training finished in {time.time() - t0:.1f}s -> {run_dir}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
