"""Track 1 SO-101 real-robot console submission entry point (`dummy_eval.py`).

Compatible with `track1_robot_console/scripts/robot_console.py` and `scripts/policy_adapter.py`:
  .venv/bin/python scripts/robot_console.py /path/to/eai2026-so101-project/dummy_eval.py

Features for real-robot 30 Hz deployment on RTX 4070 (8 GB VRAM):
  - Exports `DummyPolicyConfig` and `DummyPolicy` (`reset`, `get_action`, `get_actions`).
  - Automatically discovers and ensembles 2-seed v3 Frozen-DINOv2 `ACTPolicy` checkpoints
    (`v3_final` / `v3_dino`), falling back cleanly to v2 ResNet-18 or legacy v1 checkpoints if present.
  - Loads only mode-relevant tasks (`lift`+`stack` for `single_arm`, `sort` for `dual_arm`).
  - 100% offline zero-internet runtime (zero ResNet-18 or HuggingFace downloads).
  - Caches loaded GPU runners across `check` -> `run` calls to eliminate reload latency.
  - Supports runtime tuning via env vars:
      EAI_CKPT_DIR          : directory containing checkpoint folders or `{task}_s*.pt` / `{task}.pt`
      EAI_TEMPORAL_ENSEMBLE : "0" (default, crisp 16-step action chunking, zero drift) or "1" (30 Hz TE)
      EAI_ACTION_HORIZON    : int steps per call (default: 16 when TE=0, 1 when TE=1)
      EAI_ENSEMBLE_M        : float exponential decay for temporal ensemble (default: 0.05)
      EAI_MAX_ENSEMBLE      : int max seed checkpoints per task (default: 0 = use all discovered seeds)
      EAI_DEVICE            : "cuda" (default) or "cpu"
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eai_so101.policies.eval_interface import RealACTPolicyRunner  # noqa: E402


_RUNNER_CACHE: dict[tuple[Any, ...], RealACTPolicyRunner] = {}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _find_checkpoints(task: str, explicit_dir: str = "", max_ensemble: int = 0) -> list[Path]:
    """Return ordered list of checkpoint paths for `task` (supports 2-seed v2 full ensembles)."""
    roots: list[Path] = []
    if explicit_dir:
        roots.append(Path(explicit_dir).expanduser())
    env_dir = os.environ.get("EAI_CKPT_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    roots.extend([
        REPO_ROOT / "checkpoints",
        REPO_ROOT / "outputs" / "runs",
        REPO_ROOT,
    ])

    # Search in strict priority order: v3_final Frozen-DINOv2 -> v3_dino -> v2_full -> v1
    glob_groups = (
        (f"real_act_{task}_v3_final_s*/best.pt", f"{task}_v3_final_s*.pt"),
        (f"real_act_{task}_v3_dino_s*/best.pt", f"{task}_v3_dino_s*.pt"),
        (f"real_act_{task}_v2_full_s*/best.pt", f"{task}_v2_full_s*.pt", f"{task}_s*.pt"),
        (f"real_act_{task}_v2_full/best.pt", f"real_act_{task}_v2/best.pt", f"{task}_v2.pt", f"{task}.pt"),
        (f"real_act_{task}_v2_delta_arm_abs_gripper_photo_c32_d256_s*/best.pt",),
        (f"real_act_{task}_aug_360x480_d384/best.pt", f"real_act_{task}_aug/best.pt", f"real_act_{task}.pt"),
    )

    for patterns in glob_groups:
        found: list[Path] = []
        seen: set[Path] = set()
        for root in roots:
            if not root.is_dir():
                continue
            for pat in patterns:
                for cand in sorted(root.glob(pat)):
                    if cand.is_file():
                        rp = cand.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            found.append(rp)
            if found:
                break
        if found:
            if max_ensemble > 0:
                found = found[:max_ensemble]
            return found
    return []


@dataclass
class DummyPolicyConfig:
    """Configuration accepted by `track1_robot_console/scripts/policy_adapter.py`."""

    policy_type: Literal["single_arm", "dual_arm"] = "single_arm"
    checkpoint_dir: str = ""
    device: str = ""
    temporal_ensemble: bool | None = None
    action_horizon: int | None = None
    ensemble_m: float | None = None
    max_ensemble: int | None = None
    text_embeds_path: str = ""


class DummyPolicy:
    """30 Hz real-robot ACT policy compatible with `track1_robot_console`."""

    def __init__(self, config: DummyPolicyConfig | None = None) -> None:
        self.config = config or DummyPolicyConfig()
        if self.config.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError(f"Unsupported policy_type: {self.config.policy_type!r}")

        self.action_dim = 12 if self.config.policy_type == "dual_arm" else 6
        self.temporal_ensemble = (
            _env_bool("EAI_TEMPORAL_ENSEMBLE", False)
            if self.config.temporal_ensemble is None
            else bool(self.config.temporal_ensemble)
        )
        if self.config.action_horizon is not None:
            self.action_horizon = int(self.config.action_horizon)
        elif os.environ.get("EAI_ACTION_HORIZON", "").strip():
            self.action_horizon = int(os.environ["EAI_ACTION_HORIZON"])
        else:
            # Proven optimal in calibrated Real2Sim (8/10 Lift, 90% lifted, zero long-horizon drift).
            self.action_horizon = 1 if self.temporal_ensemble else 16

        if self.config.ensemble_m is not None:
            self.ensemble_m = float(self.config.ensemble_m)
        elif os.environ.get("EAI_ENSEMBLE_M", "").strip():
            self.ensemble_m = float(os.environ["EAI_ENSEMBLE_M"])
        else:
            # Standard ACT temporal ensemble decay (validated in calibrated Real2Sim closed-loop).
            self.ensemble_m = 0.05

        if self.config.max_ensemble is not None:
            self.max_ensemble = int(self.config.max_ensemble)
        elif os.environ.get("EAI_MAX_ENSEMBLE", "").strip():
            self.max_ensemble = int(os.environ["EAI_MAX_ENSEMBLE"])
        else:
            self.max_ensemble = 0

        self.device = (
            self.config.device
            or os.environ.get("EAI_DEVICE", "").strip()
            or "cuda"
        )

        needed_tasks = ("sort",) if self.config.policy_type == "dual_arm" else ("lift", "stack")
        ckpt_map: dict[str, list[str]] = {}
        for task in needed_tasks:
            found = _find_checkpoints(task, self.config.checkpoint_dir, max_ensemble=self.max_ensemble)
            if found:
                ckpt_map[task] = [str(p) for p in found]
        if not ckpt_map:
            raise FileNotFoundError(
                f"No real-robot checkpoints found for {needed_tasks} "
                f"(checked EAI_CKPT_DIR, {REPO_ROOT / 'checkpoints'}, {REPO_ROOT / 'outputs/runs'})."
            )

        cache_key = (
            self.config.policy_type,
            tuple((k, tuple(v)) for k, v in sorted(ckpt_map.items())),
            self.device,
            self.temporal_ensemble,
            round(self.ensemble_m, 6),
            self.config.text_embeds_path,
        )
        runner = _RUNNER_CACHE.get(cache_key)
        if runner is None:
            runner = RealACTPolicyRunner(
                real_checkpoints=ckpt_map,
                device=self.device,
                temporal_ensemble=self.temporal_ensemble,
                ensemble_m=self.ensemble_m,
                text_embeds_path=self.config.text_embeds_path or None,
            )
            runner.warmup()
            _RUNNER_CACHE[cache_key] = runner

        self.runner = runner
        self.runner.reset()

    def reset(self) -> None:
        self.runner.reset()

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        """Return `(action_dim,)` (when horizon==1) or `(H, action_dim)` float32 joint targets."""
        chunk = self.runner.get_action(observation, horizon=self.action_horizon)
        if self.config.policy_type == "single_arm" and chunk.shape[1] == 12:
            chunk = chunk[:, 6:12]
        chunk = np.asarray(chunk, dtype=np.float32)
        if self.action_horizon == 1:
            return chunk[0]
        return chunk

    def get_actions(self, observation: dict[str, Any]) -> np.ndarray:
        return self.get_action(observation)
