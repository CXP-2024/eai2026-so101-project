"""Train data-augmented real-robot ACT policies on official Track 1 SO-101 datasets (30 Hz).

Implements label-preserving real-world augmentations tailored for LeRobot SO-101 hardware:
  1. Photometric + color-temperature + mild hue/saturation jitter (lab lighting robustness)
  2. Random translucent shadow / cutout masks (arm & human shadow occlusion robustness)
  3. Mild camera affine jitter (±2.5% shift, 0.97-1.03 scale, ±1.5 deg) (camera mount drift)
  4. Temporal speed jitter (0.85x-1.15x action chunk resampling) (servo battery/load variation)
  5. Proprioception Gaussian noise (sigma=0.8 servo units) (Feetech STS3215 backlash & latency)

Holds out the last 10% of episodes as a clean validation split and saves `best.pt` by lowest
held-out validation L1 loss to prevent overfitting on 50-100 real demonstrations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import tyro
from torch.utils.data import DataLoader, Dataset

from eai_so101.policies.dataset import (
    EpisodeRecord,
    _decode_view_frame,
    _load_episode_to_ram,
    dataloader_worker_init,
)
from eai_so101.policies.lang_act import LangACTConfig, LangACTPolicy, TextEncoderCache


class RealAugmentedChunkDataset(Dataset):
    """Real-robot 30 Hz chunk dataset with full photometric, shadow, affine, temporal & state aug."""

    def __init__(
        self,
        ep_files: list[Path],
        chunk_size: int = 45,
        img_hw: tuple[int, int] = (360, 480),
        augment: bool = True,
        state_noise_std: float = 0.8,
        speed_jitter: tuple[float, float] = (0.85, 1.15),
        stats: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.img_hw = img_hw
        self.augment = augment
        self.state_noise_std = state_noise_std
        self.speed_jitter = speed_jitter

        self.episodes: list[EpisodeRecord] = []
        self.index: list[tuple[int, int]] = []
        for epf in ep_files:
            rec = _load_episode_to_ram(epf)
            ep_i = len(self.episodes)
            self.episodes.append(rec)
            for t in range(rec.num_steps):
                self.index.append((ep_i, t))

        if not self.episodes:
            raise RuntimeError("No real episodes loaded")

        self.mode = self.episodes[0].mode
        self.state_dim = 12 if self.mode == "dual_arm" else 6
        self.action_dim = 12 if self.mode == "dual_arm" else 6
        self.num_cams = 3 if self.mode == "dual_arm" else 2

        if stats is not None:
            self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
            self.state_std = np.asarray(stats["state_std"], dtype=np.float32)
            self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
            self.action_std = np.asarray(stats["action_std"], dtype=np.float32)
        else:
            all_s, all_a = [], []
            for rec in self.episodes:
                s, a = self._ep_sa(rec)
                all_s.append(s)
                all_a.append(a)
            S = np.concatenate(all_s, axis=0)
            A = np.concatenate(all_a, axis=0)
            self.state_mean = S.mean(axis=0).astype(np.float32)
            self.state_std = np.maximum(S.std(axis=0), 1e-3).astype(np.float32)
            self.action_mean = A.mean(axis=0).astype(np.float32)
            self.action_std = np.maximum(A.std(axis=0), 1e-3).astype(np.float32)

    def _ep_sa(self, rec: EpisodeRecord) -> tuple[np.ndarray, np.ndarray]:
        if rec.mode == "dual_arm":
            s = np.concatenate([rec.left_arm, rec.right_arm], axis=-1).astype(np.float32)
            a = rec.action.astype(np.float32)
        else:
            s = rec.right_arm.astype(np.float32)
            a = rec.action[:, :6].astype(np.float32)
        return s, a

    def stats_dict(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    def _augment_real_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = rgb.shape[:2]
        img = rgb.copy()

        # 1. Mild camera pose / affine jitter (±2.5% shift, 0.97-1.03 scale, ±1.5 deg)
        if rng.random() < 0.55:
            angle = float(rng.uniform(-1.5, 1.5))
            scale = float(rng.uniform(0.97, 1.03))
            tx = float(rng.uniform(-0.025, 0.025)) * w
            ty = float(rng.uniform(-0.025, 0.025)) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 2. Photometric + color temperature + mild hue/sat jitter (preserves red vs green!)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-5.0, 5.0))) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.82, 1.18)), 0.0, 255.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.82, 1.18)) + float(rng.uniform(-18.0, 18.0)), 0.0, 255.0)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Channel balance (white-balance drift)
        ch = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
        img = np.clip(img.astype(np.float32) * ch, 0.0, 255.0).astype(np.uint8)

        # 3. Random translucent shadow rectangle (lab shadow / arm occlusion)
        if rng.random() < 0.35:
            sh = int(rng.uniform(0.12, 0.32) * h)
            sw = int(rng.uniform(0.12, 0.32) * w)
            y0 = int(rng.integers(0, max(1, h - sh)))
            x0 = int(rng.integers(0, max(1, w - sw)))
            alpha = float(rng.uniform(0.55, 0.80))
            img[y0 : y0 + sh, x0 : x0 + sw] = (img[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32) * alpha).astype(np.uint8)

        # 4. Occasional slight Gaussian blur (motion blur / focus softness)
        if rng.random() < 0.20:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))

        return img

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.index[idx]
        rec = self.episodes[ep_i]
        rng = np.random.default_rng() if self.augment else None

        # Decode cameras
        front = _decode_view_frame(rec.views["front"], t, self.img_hw)
        if self.augment and rng is not None:
            front = self._augment_real_rgb(front, rng)

        if self.mode == "dual_arm":
            lw = _decode_view_frame(rec.views["left_wrist"], t, self.img_hw)
            rw = _decode_view_frame(rec.views["right_wrist"], t, self.img_hw)
            if self.augment and rng is not None:
                lw = self._augment_real_rgb(lw, rng)
                rw = self._augment_real_rgb(rw, rng)
            imgs = np.stack([front, lw, rw], axis=0)
        else:
            wr = _decode_view_frame(rec.views["wrist"], t, self.img_hw)
            if self.augment and rng is not None:
                wr = self._augment_real_rgb(wr, rng)
            imgs = np.stack([front, wr], axis=0)

        imgs_f = np.transpose(imgs, (0, 3, 1, 2)).astype(np.float32) / 255.0

        s_seq, a_seq = self._ep_sa(rec)
        T = rec.num_steps
        s_t = s_seq[t].copy()
        if self.augment and rng is not None and self.state_noise_std > 0.0:
            s_t = s_t + rng.normal(0.0, self.state_noise_std, size=s_t.shape).astype(np.float32)

        # Temporal speed jitter on action chunk
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        if self.augment and rng is not None and rng.random() < 0.50:
            speed = float(rng.uniform(self.speed_jitter[0], self.speed_jitter[1]))
            rel = np.arange(self.chunk_size, dtype=np.float32) * speed
            is_pad = (t + rel) >= float(T)
            t_idx = np.clip(t + rel, 0.0, float(T - 1))
            i0 = np.floor(t_idx).astype(np.int64)
            i1 = np.minimum(i0 + 1, T - 1)
            w1 = (t_idx - i0)[:, None].astype(np.float32)
            chunk = a_seq[i0] * (1.0 - w1) + a_seq[i1] * w1
        else:
            end = min(t + self.chunk_size, T)
            chunk = a_seq[t:end]
            if len(chunk) < self.chunk_size:
                is_pad[len(chunk) :] = True
                pad = np.repeat(chunk[-1:], self.chunk_size - len(chunk), axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)

        s_norm = (s_t - self.state_mean) / self.state_std
        a_norm = (chunk - self.action_mean[None, :]) / self.action_std[None, :]
        return {
            "images": torch.from_numpy(imgs_f),
            "state": torch.from_numpy(s_norm.astype(np.float32)),
            "action": torch.from_numpy(a_norm.astype(np.float32)),
            "is_pad": torch.from_numpy(is_pad),
            "prompt": rec.prompt,
        }


@torch.no_grad()
def _eval_val_l1(
    model: LangACTPolicy,
    val_loader: DataLoader,
    text_enc: TextEncoderCache,
    device: torch.device,
    max_batches: int = 24,
) -> float:
    model.eval()
    total_l1 = 0.0
    n_b = 0
    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        imgs = batch["images"].to(device, non_blocking=True)
        state = batch["state"].to(device, non_blocking=True)
        action = batch["action"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)
        t_emb = text_enc.encode(list(batch["prompt"]), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, _, _ = model(imgs, state, t_emb)
            valid = (~is_pad).unsqueeze(-1).float()
            l1 = (torch.abs(pred - action) * valid).sum() / valid.sum().clamp_min(1.0) / action.shape[-1]
        total_l1 += float(l1.item())
        n_b += 1
    model.train()
    return total_l1 / max(n_b, 1)


def main(
    task: str = "lift",  # lift | stack | sort
    data_root: str = "data/real_trajectories",
    out_dir: str | None = None,
    steps: int = 12000,
    batch_size: int = 64,
    chunk_size: int = 45,
    img_h: int = 360,
    img_w: int = 480,
    d_model: int = 384,
    dim_feedforward: int = 1536,
    num_encoder_layers: int = 4,
    num_decoder_layers: int = 6,
    lr: float = 1e-4,
    backbone_lr: float = 1.5e-5,
    kl_weight: float = 5.0,
    val_ratio: float = 0.10,
    eval_every: int = 1000,
    save_every: int = 4000,
    num_workers: int = 8,
    text_model: str = "BAAI/bge-small-en-v1.5",
    augment: bool = True,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    tdir = Path(data_root) / task
    ep_files = sorted(tdir.glob("episode_*.npz"))
    if not ep_files:
        raise RuntimeError(f"No episodes found in {tdir}")

    n_val = max(2, int(round(len(ep_files) * val_ratio)))
    train_files = ep_files[:-n_val]
    val_files = ep_files[-n_val:]

    tag = "aug" if augment else "noaug"
    run_dir = Path(out_dir) if out_dir else Path("outputs/runs") / f"real_act_{task}_{tag}_{img_h}x{img_w}_d{d_model}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RealAugmentedChunkDataset(train_files, chunk_size=chunk_size, img_hw=(img_h, img_w), augment=augment)
    val_ds = RealAugmentedChunkDataset(
        val_files,
        chunk_size=chunk_size,
        img_hw=(img_h, img_w),
        augment=False,
        stats=train_ds.stats_dict(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_enc = TextEncoderCache(model_name=text_model, device=str(device))
    unique_prompts = sorted({ep.prompt for ep in train_ds.episodes} | {ep.prompt for ep in val_ds.episodes})
    text_enc.encode(unique_prompts, torch.device("cpu"))

    cfg = LangACTConfig(
        state_dim=train_ds.state_dim,
        action_dim=train_ds.action_dim,
        num_cams=train_ds.num_cams,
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
        visual_prompt=False,
    )
    model = LangACTPolicy(cfg).to(device)

    backbone_params = list(model.vision_encoder.stem.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": lr}, {"params": backbone_params, "lr": backbone_lr}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-6)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=dataloader_worker_init if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        num_workers=min(4, num_workers),
        pin_memory=True,
        worker_init_fn=dataloader_worker_init if num_workers > 0 else None,
    )

    print(
        f"[RealACT:{task}] train_eps={len(train_files)} ({len(train_ds)} frames) "
        f"val_eps={len(val_files)} ({len(val_ds)} frames) dims={train_ds.state_dim}D cams={train_ds.num_cams} "
        f"chunk={chunk_size} steps={steps}",
        flush=True,
    )

    data_iter = iter(train_loader)
    history: list[dict[str, float]] = []
    best_val_l1 = float("inf")
    ema_l1 = 0.0
    t0 = time.time()

    model.train()
    for step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        imgs = batch["images"].to(device, non_blocking=True)
        state = batch["state"].to(device, non_blocking=True)
        action = batch["action"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)
        t_emb = text_enc.encode(list(batch["prompt"]), device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, metrics = model.compute_loss(imgs, state, t_emb, action, is_pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        l1_val = float(metrics["l1"])
        ema_l1 = l1_val if step == 1 else 0.98 * ema_l1 + 0.02 * l1_val

        if step == 1 or step % eval_every == 0 or step == steps:
            val_l1 = _eval_val_l1(model, val_loader, text_enc, device)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            elapsed = time.time() - t0
            print(
                f"  step {step:5d}/{steps} | train_l1={ema_l1:.4f} val_l1={val_l1:.4f} "
                f"kl={float(metrics['kl']):.4f} | lr={cur_lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )
            history.append({"step": step, "train_l1": ema_l1, "val_l1": val_l1, "lr": cur_lr})
            if val_l1 < best_val_l1:
                best_val_l1 = val_l1
                torch.save(
                    {
                        "config": vars(cfg),
                        "stats": train_ds.stats_dict(),
                        "model": model.state_dict(),
                        "step": step,
                        "task": task,
                        "val_l1": val_l1,
                        "fps": 30,
                    },
                    run_dir / "best.pt",
                )

        if step % save_every == 0 or step == steps:
            torch.save(
                {
                    "config": vars(cfg),
                    "stats": train_ds.stats_dict(),
                    "model": model.state_dict(),
                    "step": step,
                    "task": task,
                    "fps": 30,
                },
                run_dir / f"ckpt_{step}.pt",
            )

    (run_dir / "history.json").write_text(
        json.dumps({"task": task, "best_val_l1": best_val_l1, "config": vars(cfg), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"[RealACT:{task}] Finished in {time.time()-t0:.1f}s | best_val_l1={best_val_l1:.4f} -> {run_dir}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
