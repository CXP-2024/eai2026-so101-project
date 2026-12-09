"""Fast PyTorch dataset over JPEG-packed and legacy `.npz` trajectory episodes."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
from torch.utils.data import Dataset


def dataloader_worker_init(_worker_id: int) -> None:
    """Disable OpenCV internal thread pool inside DataLoader workers to prevent CPU thrashing."""
    cv2.setNumThreads(0)


@dataclass
class EpisodeRecord:
    path: Path
    num_steps: int
    mode: str
    prompt: str
    left_arm: np.ndarray
    right_arm: np.ndarray
    action: np.ndarray      # (T, 6) or (T, 12)
    subtask: np.ndarray     # (T,) str
    seg_end: np.ndarray     # (T,) int64 exclusive end index of current atomic subtask
    views: dict[str, tuple[np.ndarray, np.ndarray] | np.ndarray]
    target_norm: list[tuple[float, float] | None] | None = None
    saved_target_norm: np.ndarray | None = None


def _compute_segment_ends(subtasks: np.ndarray) -> np.ndarray:
    T = len(subtasks)
    seg_end = np.empty(T, dtype=np.int64)
    i = 0
    while i < T:
        j = i + 1
        while j < T and subtasks[j] == subtasks[i]:
            j += 1
        seg_end[i:j] = j
        i = j
    return seg_end


def _canonicalize_subtask_array(subtasks: np.ndarray, arms: np.ndarray | None) -> np.ndarray:
    """Normalize legacy Lift/Stack/Sort subtask strings to match VLM canonical grammar."""
    out = []
    for i, s in enumerate(subtasks):
        txt = str(s).strip()
        if txt == "pick and lift the red cube":
            txt = "right arm: pick the red cube"
        elif not (txt.startswith("left arm:") or txt.startswith("right arm:")):
            arm = str(arms[i]).strip() if arms is not None else "right"
            if arm not in ("left", "right"):
                arm = "right"
            txt = f"{arm} arm: {txt}"
        out.append(txt)
    return np.asarray(out)


def _load_episode_to_ram(ep_path: Path, target_size: tuple[int, int] | None = None) -> EpisodeRecord:
    """Load non-image arrays and compressed JPEG bytes (or raw images) into RAM."""
    with np.load(ep_path, allow_pickle=False) as d:
        left_arm = np.asarray(d["left_arm"], dtype=np.float32)
        right_arm = np.asarray(d["right_arm"], dtype=np.float32)
        action = np.asarray(d["action"], dtype=np.float32)
        arms = np.asarray(d["arm"]).astype(str) if "arm" in d else None
        subtask = _canonicalize_subtask_array(np.asarray(d["subtask"]).astype(str), arms)
        prompt = str(d["prompt"].item()) if "prompt" in d else ""
        mode = "dual_arm" if action.shape[1] == 12 else "single_arm"
        seg_end = _compute_segment_ends(subtask)
        saved_target_norm = np.asarray(d["target_norm"], dtype=np.float32) if "target_norm" in d else None

        views: dict[str, tuple[np.ndarray, np.ndarray] | np.ndarray] = {}
        files = set(d.files)
        for view in ("front", "wrist", "left_wrist", "right_wrist"):
            jb = f"image_{view}_jpg_bytes"
            jo = f"image_{view}_jpg_offsets"
            raw = f"image_{view}"
            if jb in files and jo in files:
                views[view] = (np.asarray(d[jb], dtype=np.uint8), np.asarray(d[jo], dtype=np.int64))
            elif raw in files:
                arr = np.asarray(d[raw], dtype=np.uint8)
                views[view] = arr

    return EpisodeRecord(
        path=ep_path,
        num_steps=int(action.shape[0]),
        mode=mode,
        prompt=prompt,
        left_arm=left_arm,
        right_arm=right_arm,
        action=action,
        subtask=subtask,
        seg_end=seg_end,
        views=views,
        saved_target_norm=saved_target_norm,
    )


def _decode_view_frame(
    view_store: tuple[np.ndarray, np.ndarray] | np.ndarray,
    idx: int,
    img_hw: tuple[int, int],
) -> np.ndarray:
    th, tw = img_hw
    if isinstance(view_store, tuple):
        buf, offsets = view_store
        s, e = int(offsets[idx]), int(offsets[idx + 1])
        flag = cv2.IMREAD_REDUCED_COLOR_2 if (th <= 240 and tw <= 320) else cv2.IMREAD_COLOR
        bgr = cv2.imdecode(buf[s:e], flag)
        if th <= 240 and tw <= 320 and (bgr.shape[0] < th or bgr.shape[1] < tw):
            bgr = cv2.imdecode(buf[s:e], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = view_store[idx]
    if rgb.shape[0] != th or rgb.shape[1] != tw:
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb


def _matches_skill_filter(subtask_str: str, skill_filter: str | None) -> bool:
    if not skill_filter or skill_filter == "all":
        return True
    s = subtask_str.lower()
    if skill_filter == "pick":
        return ": pick " in s or s.startswith("pick ")
    if skill_filter == "place":
        return ": place " in s or s.startswith("place ")
    raise ValueError(f"Unknown skill_filter: {skill_filter!r} (expected 'all', 'pick', or 'place')")


class TrajectoryChunkDataset(Dataset):
    """Action-chunk dataset supporting single-arm (6-DoF) and unified dual-arm (12-DoF) policies."""

    def __init__(
        self,
        task_dirs: Sequence[str | Path],
        chunk_size: int = 24,
        img_hw: tuple[int, int] = (240, 320),
        unified_dual_arm: bool = False,
        atomic_subtasks: bool = False,
        skill_filter: str | None = None,
        visual_prompt: bool = False,
        augment: bool = True,
        max_episodes_per_dir: int | None = None,
        arm_home_qpos: np.ndarray | None = None,
        dir_weight_boosts: dict[str, float] | None = None,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.img_hw = img_hw
        self.unified_dual_arm = unified_dual_arm
        self.atomic_subtasks = atomic_subtasks
        self.skill_filter = skill_filter
        self.visual_prompt = visual_prompt
        self.augment = augment
        if arm_home_qpos is None:
            from eai_so101.constants import ARM_HOME_QPOS
            arm_home_qpos = ARM_HOME_QPOS
        self.arm_home = np.asarray(arm_home_qpos, dtype=np.float32)

        self.episodes: list[EpisodeRecord] = []
        self.index: list[tuple[int, int]] = []
        self.episode_weights: list[float] = []

        dir_sample_counts: list[int] = []
        ep_to_dir: list[int] = []

        for d_idx, tdir in enumerate(task_dirs):
            p = Path(tdir)
            ep_files = sorted(p.glob("episode_*.npz"))
            if max_episodes_per_dir is not None:
                ep_files = ep_files[:max_episodes_per_dir]
            n_dir_samples = 0
            for epf in ep_files:
                rec = _load_episode_to_ram(epf)
                if self.visual_prompt:
                    if rec.saved_target_norm is not None and len(rec.saved_target_norm) == rec.num_steps:
                        rec.target_norm = [
                            (float(xy[0]), float(xy[1]))
                            if (np.isfinite(xy[0]) and np.isfinite(xy[1]) and 0.0 <= xy[0] <= 1.0 and 0.0 <= xy[1] <= 1.0)
                            else None
                            for xy in rec.saved_target_norm
                        ]
                    else:
                        from eai_so101.policies.visual_prompt import parse_subtask_target_norm
                        t_norm: list[tuple[float, float] | None] = [None] * rec.num_steps
                        t_cur = 0
                        while t_cur < rec.num_steps:
                            t_end = int(rec.seg_end[t_cur])
                            fr0 = _decode_view_frame(rec.views["front"], t_cur, (480, 640))
                            pt = parse_subtask_target_norm(fr0, str(rec.subtask[t_cur]))
                            for k_i in range(t_cur, t_end):
                                t_norm[k_i] = pt
                            t_cur = t_end
                        rec.target_norm = t_norm
                ep_i = len(self.episodes)
                self.episodes.append(rec)
                ep_to_dir.append(d_idx)
                for t in range(rec.num_steps):
                    if _matches_skill_filter(str(rec.subtask[t]), skill_filter):
                        self.index.append((ep_i, t))
                        n_dir_samples += 1
            dir_sample_counts.append(n_dir_samples)

        if not self.episodes:
            raise RuntimeError(f"No episodes found in {task_dirs}")

        # Balanced per-sample weights across directories when combining heterogeneous datasets
        boosts = dir_weight_boosts or {}
        dir_names = [Path(td).name for td in task_dirs]
        for ep_i, _ in self.index:
            d_i = ep_to_dir[ep_i]
            cnt = max(1, dir_sample_counts[d_i])
            mult = float(boosts.get(dir_names[d_i], 1.0))
            self.episode_weights.append(mult / (cnt ** 0.7))

        self.state_mean, self.state_std, self.action_mean, self.action_std = self._compute_stats()

    def _ep_state_action(self, rec: EpisodeRecord) -> tuple[np.ndarray, np.ndarray]:
        if self.unified_dual_arm:
            state = np.concatenate([rec.left_arm, rec.right_arm], axis=-1)
            if rec.action.shape[1] == 6:
                home_pad = np.broadcast_to(self.arm_home[None, :], (rec.num_steps, 6)).copy()
                action = np.concatenate([home_pad, rec.action], axis=-1)
            else:
                action = rec.action
        else:
            if rec.mode == "single_arm":
                state = rec.right_arm
                action = rec.action
            else:
                state = np.concatenate([rec.left_arm, rec.right_arm], axis=-1)
                action = rec.action
        return state, action

    def _compute_stats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        states = []
        actions = []
        for rec in self.episodes:
            s, a = self._ep_state_action(rec)
            states.append(s)
            actions.append(a)
        all_s = np.concatenate(states, axis=0)
        all_a = np.concatenate(actions, axis=0)
        s_mean = all_s.mean(axis=0).astype(np.float32)
        s_std = np.clip(all_s.std(axis=0), 1e-2, None).astype(np.float32)
        a_mean = all_a.mean(axis=0).astype(np.float32)
        a_std = np.clip(all_a.std(axis=0), 1e-2, None).astype(np.float32)
        return s_mean, s_std, a_mean, a_std

    def stats_dict(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    def __len__(self) -> int:
        return len(self.index)

    def _augment_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Photometric jitter only (no spatial shift so tabletop coordinates stay pixel-exact)."""
        img = rgb.astype(np.float32)
        alpha = float(rng.uniform(0.88, 1.12))  # contrast
        beta = float(rng.uniform(-14.0, 14.0))  # brightness
        img = img * alpha + beta
        # Slight channel balance jitter
        ch_scale = rng.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
        img = np.clip(img * ch_scale, 0.0, 255.0).astype(np.uint8)
        return img

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.index[idx]
        rec = self.episodes[ep_i]
        rng = np.random.default_rng() if self.augment else None

        # Decode camera views
        front = _decode_view_frame(rec.views["front"], t, self.img_hw)
        if self.augment and rng is not None:
            front = self._augment_rgb(front, rng)
        if self.visual_prompt and rec.target_norm is not None:
            from eai_so101.policies.visual_prompt import draw_target_reticle
            front = draw_target_reticle(
                front,
                rec.target_norm[t],
                jitter_px=5.0 if self.augment else 0.0,
                rng=rng,
            )

        if self.unified_dual_arm or rec.mode == "dual_arm":
            if "left_wrist" in rec.views:
                lw = _decode_view_frame(rec.views["left_wrist"], t, self.img_hw)
                if self.augment and rng is not None:
                    lw = self._augment_rgb(lw, rng)
            else:
                lw = np.zeros((self.img_hw[0], self.img_hw[1], 3), dtype=np.uint8)

            rw_key = "right_wrist" if "right_wrist" in rec.views else "wrist"
            rw = _decode_view_frame(rec.views[rw_key], t, self.img_hw)
            if self.augment and rng is not None:
                rw = self._augment_rgb(rw, rng)

            imgs = np.stack([front, lw, rw], axis=0)  # (3, H, W, 3)
        else:
            w = _decode_view_frame(rec.views["wrist"], t, self.img_hw)
            if self.augment and rng is not None:
                w = self._augment_rgb(w, rng)
            imgs = np.stack([front, w], axis=0)  # (2, H, W, 3)

        # Normalize images to CHW float32 [0, 1] (ImageNet norm applied inside model)
        imgs_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0

        state_seq, action_seq = self._ep_state_action(rec)
        state = state_seq[t].copy()
        if self.augment and rng is not None:
            state = state + rng.normal(0.0, 0.004, size=state.shape).astype(np.float32)

        end_idx = int(rec.seg_end[t]) if self.atomic_subtasks else rec.num_steps
        chunk = np.empty((self.chunk_size, action_seq.shape[1]), dtype=np.float32)
        is_pad = np.zeros(self.chunk_size, dtype=np.float32)
        for k in range(self.chunk_size):
            src_i = t + k
            if src_i < end_idx:
                chunk[k] = action_seq[src_i]
            else:
                chunk[k] = action_seq[end_idx - 1]
                is_pad[k] = 1.0

        state_norm = (state - self.state_mean) / self.state_std
        action_norm = (chunk - self.action_mean) / self.action_std

        text_prompt = str(rec.subtask[t]) if self.atomic_subtasks else rec.prompt
        return {
            "images": imgs_t,
            "state": torch.from_numpy(state_norm),
            "action": torch.from_numpy(action_norm),
            "is_pad": torch.from_numpy(is_pad),
            "prompt": text_prompt,
        }
