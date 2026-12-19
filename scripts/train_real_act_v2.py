"""High-precision 30 Hz real-robot ACT trainer (v2) with delta actions, EMA, and label-preserving aug.

Key upgrades over v1 (`train_real_act.py`):
  1. Pure `ACTPolicy` (removes redundant 408-d text FiLM branch for single-task real checkpoints).
  2. `delta_arm_abs_gripper` action representation: arm joints predict `a_{t+k} - s_t`, gripper predicts
     absolute `a_{t+k}` (eliminates global trajectory memorization and improves pose generalization).
  3. Label-preserving photometric-only augmentation (HSV, white-balance, translucent shadow, light blur)
     with ZERO unlabelled geometric affine shifts and ZERO speed jitter.
  4. Proportionally scaled proprioception noise (`state_noise_scale * state_std`), cosine LR with warmup,
     linear KL warmup (`kl_weight=1.0`), stronger AdamW regularization (`weight_decay=1e-2`), and EMA.
  5. Direct degree/% `h16 MAE` evaluation (both Clean and Photometric/Full Perturbed) every 250 steps so
     model selection optimizes real physical tracking accuracy rather than normalized training proxy.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import tyro

from eai_so101.policies.act import ACTConfig, ACTPolicy
from eai_so101.policies.dataset import (
    EpisodeRecord,
    _decode_view_frame,
    _load_episode_to_ram,
    dataloader_worker_init,
)


def _arm_delta_mask(dim: int) -> np.ndarray:
    """True for arm joints (delta relative to s_t), False for gripper dims (idx 5, 11)."""
    mask = np.ones(dim, dtype=bool)
    mask[5] = False
    if dim == 12:
        mask[11] = False
    return mask


def augment_photo_only(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strictly geometry-preserving photometric + shadow + blur augmentation."""
    h, w = rgb.shape[:2]
    img = rgb.copy()

    # 1. Mild HSV jitter (preserves red vs green hue separation)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-4.5, 4.5))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.80, 1.20)), 0.0, 255.0)
    hsv[:, :, 2] = np.clip(
        hsv[:, :, 2] * float(rng.uniform(0.80, 1.20)) + float(rng.uniform(-20.0, 20.0)), 0.0, 255.0
    )
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 2. White-balance channel drift
    ch = rng.uniform(0.91, 1.09, size=(1, 1, 3)).astype(np.float32)
    img = np.clip(img.astype(np.float32) * ch, 0.0, 255.0).astype(np.uint8)

    # 3. Random translucent shadow rectangle (overhead light / arm occlusion)
    if rng.random() < 0.40:
        sh = int(rng.uniform(0.12, 0.34) * h)
        sw = int(rng.uniform(0.12, 0.34) * w)
        y0 = int(rng.integers(0, max(1, h - sh)))
        x0 = int(rng.integers(0, max(1, w - sw)))
        alpha = float(rng.uniform(0.55, 0.82))
        img[y0 : y0 + sh, x0 : x0 + sw] = (
            img[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32) * alpha
        ).astype(np.uint8)

    # 4. Occasional slight Gaussian blur (focus / motion softness)
    if rng.random() < 0.20:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.85)))

    return img


def augment_full_legacy(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Legacy perturbation from `eval_baselines_suite.py` (includes ±2.5% affine bump)."""
    h, w = rgb.shape[:2]
    img = rgb.copy()
    if rng.random() < 0.55:
        angle = float(rng.uniform(-1.5, 1.5))
        scale = float(rng.uniform(0.97, 1.03))
        tx = float(rng.uniform(-0.025, 0.025)) * w
        ty = float(rng.uniform(-0.025, 0.025)) * h
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return augment_photo_only(img, rng)


def _detect_active_window(
    a_seq: np.ndarray,
    motion_thresh: float = 2.0,
    sustained_thresh: float = 6.0,
    lead_keep: int = 1,
    trail_keep: int = 12,
    min_active_frames: int = 40,
) -> tuple[int, int] | None:
    """Detect sustained motion window `[start_t, end_t)` trimming idle teleop lead-in and long trailing holds.

    Returns `None` for dead/aborted episodes with negligible total joint movement or active span `< min_active_frames`.
    """
    T = len(a_seq)
    if T < min_active_frames:
        return None
    if float(np.max(a_seq.max(axis=0) - a_seq.min(axis=0))) < 10.0:
        return None
    da_lead = np.max(np.abs(a_seq - a_seq[0:1]), axis=1)
    if not np.any(da_lead > motion_thresh):
        return None
    t_simple = int(np.argmax(da_lead > motion_thresh))
    # Require sustained motion (> sustained_thresh within 10 ticks) so isolated pre-start twitches are trimmed
    t_lead = next(
        (t for t in range(max(0, T - 8)) if da_lead[t] > motion_thresh and float(np.max(da_lead[t : min(T, t + 10)])) > sustained_thresh),
        t_simple,
    )
    da_trail = np.max(np.abs(a_seq[::-1] - a_seq[-1:]), axis=1)
    n_trail = int(np.argmax(da_trail > motion_thresh)) if np.any(da_trail > motion_thresh) else T
    active = (T - n_trail) - t_lead
    if active < min_active_frames:
        return None
    start_t = max(0, t_lead - lead_keep)
    end_t = min(T, T - max(0, n_trail - trail_keep))
    return (start_t, end_t) if end_t > start_t else None


class RealACTv2Dataset(Dataset):
    def __init__(
        self,
        ep_files: list[Path],
        chunk_size: int = 32,
        img_hw: tuple[int, int] = (360, 480),
        action_mode: str = "delta_arm_abs_gripper",  # "delta_arm_abs_gripper" | "abs"
        aug_mode: str = "photo",  # "photo" | "photo_tiny_affine" | "none"
        state_noise_scale: float = 0.015,
        stats: dict[str, np.ndarray] | None = None,
        trim_static_prefix: bool = True,
        lead_keep: int = 1,
        trail_keep: int = 12,
        min_active_frames: int = 40,
        start_oversample: int = 2,
    ) -> None:
        self.chunk_size = chunk_size
        self.img_hw = img_hw
        self.action_mode = action_mode
        self.aug_mode = aug_mode
        self.state_noise_scale = state_noise_scale
        self.trim_static_prefix = trim_static_prefix

        raw_episodes: list[EpisodeRecord] = [_load_episode_to_ram(p) for p in ep_files]
        self.mode = raw_episodes[0].mode
        self.state_dim = 12 if self.mode == "dual_arm" else 6
        self.action_dim = self.state_dim
        self.num_cams = 3 if self.mode == "dual_arm" else 2
        self.delta_mask = _arm_delta_mask(self.action_dim)

        self.episodes: list[EpisodeRecord] = []
        self.ep_bounds: list[tuple[int, int]] = []
        self.index: list[tuple[int, int]] = []
        self.dropped_episodes: list[str] = []
        raw_frames = 0
        kept_frames = 0
        for p_file, rec in zip(ep_files, raw_episodes):
            raw_frames += rec.num_steps
            if trim_static_prefix:
                _, a_seq = self._ep_sa(rec)
                win = _detect_active_window(
                    a_seq,
                    lead_keep=lead_keep,
                    trail_keep=trail_keep,
                    min_active_frames=min_active_frames,
                )
                if win is None:
                    self.dropped_episodes.append(p_file.name)
                    continue
                s_t, e_t = win
            else:
                s_t, e_t = 0, rec.num_steps
            ep_i = len(self.episodes)
            self.episodes.append(rec)
            self.ep_bounds.append((s_t, e_t))
            kept_frames += (e_t - s_t)
            for t in range(s_t, e_t):
                self.index.append((ep_i, t))
            # Mild oversampling of the immediate start transition (only when training with aug)
            if trim_static_prefix and start_oversample > 1 and aug_mode != "none":
                for _ in range(start_oversample - 1):
                    for dt in range(min(2, e_t - s_t)):
                        self.index.append((ep_i, s_t + dt))
        self.raw_frames = raw_frames
        self.kept_frames = kept_frames

        if stats is not None:
            self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
            self.state_std = np.asarray(stats["state_std"], dtype=np.float32)
            self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
            self.action_std = np.asarray(stats["action_std"], dtype=np.float32)
        else:
            all_s, all_targets = [], []
            for rec, (s_t, e_t) in zip(self.episodes, self.ep_bounds):
                s, a = self._ep_sa(rec)
                s_sub = s[s_t:e_t]
                a_sub = a[s_t:e_t]
                all_s.append(s_sub)
                if action_mode == "delta_arm_abs_gripper":
                    # Sample delta targets across trimmed active chunks
                    T_sub = len(s_sub)
                    for t in range(0, T_sub, 2):
                        end = min(t + chunk_size, T_sub)
                        ch = a_sub[t:end].copy()
                        ch[:, self.delta_mask] -= s_sub[t : t + 1, self.delta_mask]
                        all_targets.append(ch)
                else:
                    all_targets.append(a_sub)
            s_cat = np.concatenate(all_s, axis=0)
            a_cat = np.concatenate(all_targets, axis=0)
            self.state_mean = s_cat.mean(axis=0).astype(np.float32)
            self.state_std = np.maximum(s_cat.std(axis=0), 1e-2).astype(np.float32)
            self.action_mean = a_cat.mean(axis=0).astype(np.float32)
            self.action_std = np.maximum(a_cat.std(axis=0), 1e-2).astype(np.float32)

    def _ep_sa(self, rec: EpisodeRecord) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "dual_arm":
            s = np.concatenate([rec.left_arm, rec.right_arm], axis=-1).astype(np.float32)
            a = rec.action[:, :12].astype(np.float32)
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

    def _aug_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.aug_mode == "none":
            return rgb
        img = rgb
        if self.aug_mode == "photo_tiny_affine" and rng.random() < 0.35:
            h, w = img.shape[:2]
            angle = float(rng.uniform(-0.6, 0.6))
            scale = float(rng.uniform(0.99, 1.01))
            tx = float(rng.uniform(-0.008, 0.008)) * w
            ty = float(rng.uniform(-0.008, 0.008)) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return augment_photo_only(img, rng)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.index[idx]
        rec = self.episodes[ep_i]
        rng = np.random.default_rng() if self.aug_mode != "none" else None

        front = _decode_view_frame(rec.views["front"], t, self.img_hw)
        if rng is not None:
            front = self._aug_rgb(front, rng)

        if self.mode == "dual_arm":
            lw = _decode_view_frame(rec.views["left_wrist"], t, self.img_hw)
            rw = _decode_view_frame(rec.views["right_wrist"], t, self.img_hw)
            if rng is not None:
                lw = self._aug_rgb(lw, rng)
                rw = self._aug_rgb(rw, rng)
            imgs = np.stack([front, lw, rw], axis=0)
        else:
            wk = "wrist" if "wrist" in rec.views else "right_wrist"
            wr = _decode_view_frame(rec.views[wk], t, self.img_hw)
            if rng is not None:
                wr = self._aug_rgb(wr, rng)
            imgs = np.stack([front, wr], axis=0)

        imgs_f = np.transpose(imgs, (0, 3, 1, 2)).astype(np.float32) / 255.0

        s_seq, a_seq = self._ep_sa(rec)
        _, e_t = self.ep_bounds[ep_i]
        s_clean = s_seq[t].copy()
        s_in = s_clean.copy()
        if rng is not None and self.state_noise_scale > 0.0:
            s_in = s_in + rng.normal(0.0, self.state_noise_scale * self.state_std).astype(np.float32)

        end = min(t + self.chunk_size, e_t)
        chunk = a_seq[t:end].copy()
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        if len(chunk) < self.chunk_size:
            is_pad[len(chunk) :] = True
            pad = np.repeat(chunk[-1:], self.chunk_size - len(chunk), axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        if self.action_mode == "delta_arm_abs_gripper":
            # Target delta relative to observed (possibly slightly noisy) s_in teaches drift recovery!
            chunk[:, self.delta_mask] -= s_in[None, self.delta_mask]

        s_norm = (s_in - self.state_mean) / self.state_std
        a_norm = (chunk - self.action_mean[None, :]) / self.action_std[None, :]
        return {
            "images": torch.from_numpy(imgs_f),
            "state": torch.from_numpy(s_norm.astype(np.float32)),
            "action": torch.from_numpy(a_norm.astype(np.float32)),
            "is_pad": torch.from_numpy(is_pad),
        }


@torch.no_grad()
def eval_physical_mae(
    model: ACTPolicy,
    val_ds: RealACTv2Dataset,
    device: torch.device,
    horizon: int = 16,
) -> dict[str, float]:
    """Evaluate exact degree/% MAE on held-out episodes (clean, photo-perturbed, full-perturbed)."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    delta_mask = val_ds.delta_mask
    is_delta = val_ds.action_mode == "delta_arm_abs_gripper"

    rng_photo = np.random.default_rng(2026)
    rng_full = np.random.default_rng(2026)

    clean_h16, clean_h1, clean_grip, photo_h16, full_h16 = [], [], [], [], []
    for ep in val_ds.episodes:
        s_seq, a_seq = val_ds._ep_sa(ep)
        ts = np.linspace(0, max(0, ep.num_steps - horizon - 1), min(12, ep.num_steps)).round().astype(int)
        for t in ts:
            t_i = int(t)
            f_rgb = _decode_view_frame(ep.views["front"], t_i, val_ds.img_hw)
            if val_ds.num_cams == 3:
                lw = _decode_view_frame(ep.views["left_wrist"], t_i, val_ds.img_hw)
                rw = _decode_view_frame(ep.views["right_wrist"], t_i, val_ds.img_hw)
                im_c = np.stack([f_rgb, lw, rw], axis=0)
                im_p = np.stack([
                    augment_photo_only(f_rgb, rng_photo),
                    augment_photo_only(lw, rng_photo),
                    augment_photo_only(rw, rng_photo),
                ], axis=0)
                im_f = np.stack([
                    augment_full_legacy(f_rgb, rng_full),
                    augment_full_legacy(lw, rng_full),
                    augment_full_legacy(rw, rng_full),
                ], axis=0)
            else:
                wk = "wrist" if "wrist" in ep.views else "right_wrist"
                wr = _decode_view_frame(ep.views[wk], t_i, val_ds.img_hw)
                im_c = np.stack([f_rgb, wr], axis=0)
                im_p = np.stack([
                    augment_photo_only(f_rgb, rng_photo),
                    augment_photo_only(wr, rng_photo),
                ], axis=0)
                im_f = np.stack([
                    augment_full_legacy(f_rgb, rng_full),
                    augment_full_legacy(wr, rng_full),
                ], axis=0)

            s0 = s_seq[t_i]
            s_p = s0 + rng_photo.normal(0.0, 0.8, size=s0.shape).astype(np.float32)
            s_f = s0 + rng_full.normal(0.0, 0.8, size=s0.shape).astype(np.float32)

            imgs_b = np.stack([im_c, im_p, im_f], axis=0)  # (3, C, H, W, 3)
            imgs_t = torch.from_numpy(
                np.transpose(imgs_b, (0, 1, 4, 2, 3)).astype(np.float32) / 255.0
            ).to(device)
            states_raw = np.stack([s0, s_p, s_f], axis=0)
            s_t = torch.from_numpy((states_raw - val_ds.state_mean[None, :]) / val_ds.state_std[None, :]).to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                pred_norm, _, _ = model(imgs_t, s_t)
            pred = pred_norm.float().cpu().numpy() * val_ds.action_std[None, None, :] + val_ds.action_mean[None, None, :]
            if is_delta:
                pred[:, :, delta_mask] += states_raw[:, None, delta_mask]

            gt = a_seq[t_i : t_i + horizon]
            L = min(len(gt), pred.shape[1])
            err_c = np.abs(pred[0, :L] - gt[:L])
            clean_h16.append(float(err_c.mean()))
            clean_h1.append(float(err_c[0].mean()))
            grip_idx = [5, 11] if val_ds.action_dim == 12 else [5]
            clean_grip.append(float(err_c[:, grip_idx].mean()))
            photo_h16.append(float(np.abs(pred[1, :L] - gt[:L]).mean()))
            full_h16.append(float(np.abs(pred[2, :L] - gt[:L]).mean()))

    model.train()
    return {
        "clean_h16_mae": float(np.mean(clean_h16)),
        "clean_h1_mae": float(np.mean(clean_h1)),
        "clean_grip_mae": float(np.mean(clean_grip)),
        "photo_h16_mae": float(np.mean(photo_h16)),
        "full_h16_mae": float(np.mean(full_h16)),
    }


def _update_ema(ema_model: ACTPolicy, model: ACTPolicy, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main(
    task: str = "lift",  # lift | stack | sort
    data_root: str = "data/real_trajectories",
    out_dir: str | None = None,
    steps: int = 5000,
    batch_size: int = 64,
    chunk_size: int = 32,
    img_h: int = 360,
    img_w: int = 480,
    d_model: int = 256,
    dim_feedforward: int = 1024,
    num_encoder_layers: int = 4,
    num_decoder_layers: int = 4,
    dropout: float = 0.15,
    lr: float = 1e-4,
    backbone_lr: float = 1.5e-5,
    weight_decay: float = 1e-2,
    kl_weight: float = 1.0,
    kl_warmup_steps: int = 600,
    ema_decay: float = 0.995,
    action_mode: str = "delta_arm_abs_gripper",  # delta_arm_abs_gripper | abs
    aug_mode: str = "photo",  # photo | photo_tiny_affine | none
    backbone: str = "resnet18",  # resnet18 | dinov2_vits14
    freeze_vision_blocks: int = 12,
    state_noise_scale: float = 0.015,
    val_ratio: float = 0.10,
    full_data: bool = False,
    trim_static_prefix: bool = True,
    lead_keep: int = 1,
    trail_keep: int = 12,
    min_active_frames: int = 40,
    start_oversample: int = 2,
    exclude_episodes: str = "",
    eval_every: int = 250,
    num_workers: int = 8,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    tdir = Path(data_root) / task
    ep_files = sorted(tdir.glob("episode_*.npz"))
    if exclude_episodes.strip():
        excl = {x.strip() for x in exclude_episodes.split(",") if x.strip()}
        ep_files = [f for f in ep_files if f.name not in excl]
        print(f"[RealACTv2:{task}] Explicitly excluded dirty episodes: {sorted(excl)} -> {len(ep_files)} remaining", flush=True)
    if not ep_files:
        raise RuntimeError(f"No episodes found in {tdir}")

    if full_data:
        train_files = ep_files
        val_files: list[Path] = []
    else:
        n_val = max(2, int(round(len(ep_files) * val_ratio)))
        train_files = ep_files[:-n_val]
        val_files = ep_files[-n_val:]

    tag = f"v2_{action_mode}_{aug_mode}_c{chunk_size}_d{d_model}" + ("_full" if full_data else "") + f"_s{seed}"
    run_dir = Path(out_dir) if out_dir else Path("outputs/runs") / f"real_act_{task}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RealACTv2Dataset(
        train_files,
        chunk_size=chunk_size,
        img_hw=(img_h, img_w),
        action_mode=action_mode,
        aug_mode=aug_mode,
        state_noise_scale=state_noise_scale,
        trim_static_prefix=trim_static_prefix,
        lead_keep=lead_keep,
        trail_keep=trail_keep,
        min_active_frames=min_active_frames,
        start_oversample=start_oversample,
    )
    val_ds = (
        RealACTv2Dataset(
            val_files,
            chunk_size=chunk_size,
            img_hw=(img_h, img_w),
            action_mode=action_mode,
            aug_mode="none",
            state_noise_scale=0.0,
            stats=train_ds.stats_dict(),
            trim_static_prefix=trim_static_prefix,
            lead_keep=lead_keep,
            trail_keep=trail_keep,
            min_active_frames=min_active_frames,
            start_oversample=1,
        )
        if val_files
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    cfg = ACTConfig(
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
        dropout=dropout,
        kl_weight=kl_weight,
        gripper_loss_weight=2.0,
        pretrained_backbone=True,
        backbone=backbone,
        freeze_vision_blocks=freeze_vision_blocks,
    )
    model = ACTPolicy(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    backbone_params = [p for p in model.vision_encoder.stem.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in model.vision_encoder.stem.parameters()}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad]
    param_groups = [{"params": head_params, "lr": lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    warmup_steps = min(200, max(50, steps // 20))

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = (s - warmup_steps) / max(1, steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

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

    print(
        f"[RealACTv2:{task}] train_eps={len(train_ds.episodes)}/{len(train_files)} "
        f"(raw={train_ds.raw_frames} -> kept={train_ds.kept_frames}, idx={len(train_ds)}, dropped={train_ds.dropped_episodes}) "
        f"val_eps={len(val_ds.episodes) if val_ds else 0} trim={trim_static_prefix}(lead={lead_keep},trail={trail_keep}) "
        f"mode={action_mode} aug={aug_mode} chunk={chunk_size} d={d_model} steps={steps} seed={seed}",
        flush=True,
    )

    data_iter = iter(train_loader)
    history: list[dict[str, float]] = []
    best_score = float("inf")
    best_metrics: dict[str, float] = {}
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

        # Linear KL warmup
        cfg.kl_weight = kl_weight * min(1.0, step / max(1, kl_warmup_steps))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            loss, metrics = model.compute_loss(imgs, state, action, is_pad)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Ramp EMA decay early so early checkpoints aren't stuck at random init
        eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
        _update_ema(ema_model, model, eff_decay)

        l1_val = float(metrics["l1"])
        ema_l1 = l1_val if step == 1 else 0.98 * ema_l1 + 0.02 * l1_val

        if step % eval_every == 0 or step == steps:
            rec_row: dict[str, float] = {
                "step": float(step),
                "train_l1": round(ema_l1, 5),
                "kl": round(float(metrics["kl"]), 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if val_ds is not None:
                m_ema = eval_physical_mae(ema_model, val_ds, device, horizon=16)
                score = 0.5 * m_ema["clean_h16_mae"] + 0.5 * m_ema["photo_h16_mae"]
                rec_row.update({k: round(v, 4) for k, v in m_ema.items()})
                rec_row["score"] = round(score, 4)
                history.append(rec_row)
                print(
                    f"[step {step:5d}/{steps}] train_l1={ema_l1:.4f} | "
                    f"clean_h16={m_ema['clean_h16_mae']:.3f} ({m_ema['clean_h16_mae']/2:.2f}%) | "
                    f"photo_h16={m_ema['photo_h16_mae']:.3f} | full_h16={m_ema['full_h16_mae']:.3f} | "
                    f"h1={m_ema['clean_h1_mae']:.3f} grip={m_ema['clean_grip_mae']:.3f} | "
                    f"t={rec_row['elapsed_s']}s",
                    flush=True,
                )
                if score < best_score:
                    best_score = score
                    best_metrics = dict(rec_row)
                    cfg.kl_weight = kl_weight
                    torch.save(
                        {
                            "arch": "act",
                            "action_mode": action_mode,
                            "config": asdict(cfg),
                            "model": ema_model.state_dict(),
                            "stats": train_ds.stats_dict(),
                            "step": step,
                            "task": task,
                            "fps": 30,
                            "val_metrics": best_metrics,
                        },
                        run_dir / "best.pt",
                    )
            else:
                history.append(rec_row)
                print(
                    f"[step {step:5d}/{steps}] FULL-DATA train_l1={ema_l1:.4f} kl={metrics['kl']:.3f} t={rec_row['elapsed_s']}s",
                    flush=True,
                )

    if full_data:
        cfg.kl_weight = kl_weight
        torch.save(
            {
                "arch": "act",
                "action_mode": action_mode,
                "config": asdict(cfg),
                "model": ema_model.state_dict(),
                "stats": train_ds.stats_dict(),
                "step": steps,
                "task": task,
                "fps": 30,
                "full_data": True,
                "trim_static_prefix": trim_static_prefix,
                "lead_keep": lead_keep,
                "trail_keep": trail_keep,
                "exclude_episodes": exclude_episodes,
                "seed": seed,
            },
            run_dir / "best.pt",
        )

    (run_dir / "history.json").write_text(
        json.dumps(
            {
                "task": task,
                "action_mode": action_mode,
                "aug_mode": aug_mode,
                "full_data": full_data,
                "seed": seed,
                "best_metrics": best_metrics,
                "config": asdict(cfg),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DONE {task}] saved to {run_dir / 'best.pt'} | best={best_metrics}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
