"""Fine-tune pretrained `lerobot/smolvla_base` on SO-101 trajectories (run inside `.venv_smolvla`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
cv2.setNumThreads(0)
from huggingface_hub import hf_hub_download
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import numpy as np
from safetensors.torch import load_file
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import tyro

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.policies.dataset import _decode_view_frame, _load_episode_to_ram, dataloader_worker_init


class SmolVLATrajectoryDataset(Dataset):
    """Dataset adapting our JPEG-packed `.npz` trajectories to `SmolVLAPolicy` batch dict."""

    def __init__(
        self,
        task_dirs: list[Path],
        chunk_size: int = 32,
        img_hw: tuple[int, int] = (256, 256),
        atomic_subtasks: bool = True,
        augment: bool = True,
    ) -> None:
        self.chunk_size = chunk_size
        self.img_hw = img_hw
        self.atomic_subtasks = atomic_subtasks
        self.augment = augment
        self.arm_home = ARM_HOME_QPOS.astype(np.float32)

        self.episodes = []
        self.index: list[tuple[int, int]] = []
        self.weights: list[float] = []
        dir_sample_counts: list[int] = []
        ep_to_dir: list[int] = []

        for d_idx, tdir in enumerate(task_dirs):
            ep_files = sorted(tdir.glob("episode_*.npz"))
            n_dir_samples = 0
            for epf in ep_files:
                rec = _load_episode_to_ram(epf)
                ep_i = len(self.episodes)
                self.episodes.append(rec)
                ep_to_dir.append(d_idx)
                n_dir_samples += rec.num_steps
                for t in range(rec.num_steps):
                    self.index.append((ep_i, t))
            dir_sample_counts.append(n_dir_samples)

        for ep_i, _ in self.index:
            self.weights.append(1.0 / (max(1, dir_sample_counts[ep_to_dir[ep_i]]) ** 0.5))

        self.stats = self._compute_lerobot_stats()

    def _ep_state_action(self, rec) -> tuple[np.ndarray, np.ndarray]:
        state = np.concatenate([rec.left_arm, rec.right_arm], axis=-1).astype(np.float32)
        if rec.action.shape[1] == 6:
            home_pad = np.broadcast_to(self.arm_home[None, :], (rec.num_steps, 6)).copy()
            action = np.concatenate([home_pad, rec.action], axis=-1).astype(np.float32)
        else:
            action = rec.action.astype(np.float32)
        return state, action

    def _compute_lerobot_stats(self) -> dict[str, dict[str, torch.Tensor]]:
        states, actions = [], []
        for rec in self.episodes:
            s, a = self._ep_state_action(rec)
            states.append(s)
            actions.append(a)
        all_s = np.concatenate(states, axis=0)
        all_a = np.concatenate(actions, axis=0)

        def _mk(arr: np.ndarray) -> dict[str, torch.Tensor]:
            return {
                "mean": torch.from_numpy(arr.mean(axis=0).astype(np.float32)),
                "std": torch.from_numpy(np.clip(arr.std(axis=0), 1e-2, None).astype(np.float32)),
                "min": torch.from_numpy(arr.min(axis=0).astype(np.float32)),
                "max": torch.from_numpy(arr.max(axis=0).astype(np.float32)),
            }

        img_stats = {
            "mean": torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1),
            "std": torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1),
            "min": torch.zeros(3, 1, 1, dtype=torch.float32),
            "max": torch.ones(3, 1, 1, dtype=torch.float32),
        }
        return {
            "observation.state": _mk(all_s),
            "action": _mk(all_a),
            "observation.images.camera1": img_stats,
            "observation.images.camera2": img_stats,
            "observation.images.camera3": img_stats,
        }

    def __len__(self) -> int:
        return len(self.index)

    @staticmethod
    def _jitter(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        img = rgb.astype(np.float32) * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-10.0, 10.0))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.index[idx]
        rec = self.episodes[ep_i]
        rng = np.random.default_rng() if self.augment else None

        front = _decode_view_frame(rec.views["front"], t, self.img_hw)
        if "left_wrist" in rec.views:
            lw = _decode_view_frame(rec.views["left_wrist"], t, self.img_hw)
        else:
            lw = np.zeros((self.img_hw[0], self.img_hw[1], 3), dtype=np.uint8)
        rw_key = "right_wrist" if "right_wrist" in rec.views else "wrist"
        rw = _decode_view_frame(rec.views[rw_key], t, self.img_hw)

        if self.augment and rng is not None:
            front = self._jitter(front, rng)
            if "left_wrist" in rec.views:
                lw = self._jitter(lw, rng)
            rw = self._jitter(rw, rng)

        def _to_chw(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(im).permute(2, 0, 1).float() / 255.0

        state_seq, action_seq = self._ep_state_action(rec)
        end_idx = int(rec.seg_end[t]) if self.atomic_subtasks else rec.num_steps
        chunk = np.empty((self.chunk_size, 12), dtype=np.float32)
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        for k in range(self.chunk_size):
            src_i = t + k
            if src_i < end_idx:
                chunk[k] = action_seq[src_i]
            else:
                chunk[k] = action_seq[end_idx - 1]
                is_pad[k] = True

        prompt = str(rec.subtask[t]) if self.atomic_subtasks else rec.prompt
        return {
            "observation.images.camera1": _to_chw(front),
            "observation.images.camera2": _to_chw(lw),
            "observation.images.camera3": _to_chw(rw),
            "observation.state": torch.from_numpy(state_seq[t].copy()),
            "action": torch.from_numpy(chunk),
            "actions_id_pad": torch.from_numpy(is_pad),
            "task": prompt,
        }


def build_smolvla_policy(stats: dict[str, dict[str, torch.Tensor]], chunk_size: int = 32, n_action_steps: int = 16) -> SmolVLAPolicy:
    cfg = SmolVLAConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (12,)),
            "observation.images.camera1": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
            "observation.images.camera2": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
            "observation.images.camera3": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
        },
        output_features={
            "action": PolicyFeature(FeatureType.ACTION, (12,)),
        },
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        freeze_vision_encoder=True,
        train_expert_only=True,
        train_state_proj=True,
        load_vlm_weights=True,
    )
    policy = SmolVLAPolicy(cfg, dataset_stats=stats)

    # Load pretrained lerobot/smolvla_base action-expert + VLM weights while preserving our dataset_stats buffers
    ckpt_file = hf_hub_download("lerobot/smolvla_base", "model.safetensors")
    sd = load_file(ckpt_file)
    filtered = {
        k: v
        for k, v in sd.items()
        if not (k.startswith("normalize_") or k.startswith("unnormalize_"))
    }
    missing, unexpected = policy.load_state_dict(filtered, strict=False)
    print(f"[SmolVLA] Loaded smolvla_base weights: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    return policy


def main(
    data_root: str = "data/sim_trajectories",
    out_dir: str = "outputs/runs/smolvla_multitask",
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    steps: int = 8000,
    batch_size: int = 24,
    chunk_size: int = 32,
    n_action_steps: int = 16,
    lr: float = 1e-4,
    num_workers: int = 6,
    save_every: int = 2000,
    atomic_subtasks: bool = True,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    root = Path(data_root)
    task_dirs = [root / t for t in tasks if (root / t).is_dir() and list((root / t).glob("episode_*.npz"))]
    if not task_dirs:
        raise RuntimeError(f"No data dirs found for {tasks} in {root}")

    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = SmolVLATrajectoryDataset(
        task_dirs=task_dirs,
        chunk_size=chunk_size,
        img_hw=(256, 256),
        atomic_subtasks=atomic_subtasks,
        augment=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = build_smolvla_policy(dataset.stats, chunk_size=chunk_size, n_action_steps=n_action_steps).to(device)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in policy.parameters())
    print(f"[SmolVLA] Trainable params: {n_train/1e6:.1f}M / {n_total/1e6:.1f}M | samples={len(dataset)}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=2e-6)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(dataset.weights, dtype=torch.double),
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

    history: list[dict[str, float]] = []
    data_iter = iter(loader)
    t0 = time.time()
    ema_loss = 0.0
    policy.train()

    for step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        batch_dev = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, _ = policy.forward(batch_dev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        lv = float(loss.detach())
        alpha = 0.05 if step > 20 else 1.0 / step
        ema_loss = (1 - alpha) * ema_loss + alpha * lv

        if step % 200 == 0 or step == 1:
            elapsed = time.time() - t0
            rec = {"step": step, "loss": round(ema_loss, 5), "elapsed_s": round(elapsed, 1)}
            history.append(rec)
            if step % 500 == 0 or step == 1 or step == steps:
                print(
                    f"  [SmolVLA] step {step:5d}/{steps} | loss={ema_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )

        if (step % save_every == 0) or (step == steps):
            save_sub = run_dir / f"ckpt_{step}"
            policy.save_pretrained(save_sub)
            torch.save(dataset.stats, save_sub / "dataset_stats.pt")

    best_sub = run_dir / "best"
    policy.save_pretrained(best_sub)
    torch.save(dataset.stats, best_sub / "dataset_stats.pt")
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"tasks": list(tasks), "steps": steps, "atomic_subtasks": atomic_subtasks, "history": history}, f, indent=2)
    print(f"[SmolVLA] Finished in {time.time() - t0:.1f}s -> {best_sub}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
