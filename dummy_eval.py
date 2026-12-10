"""Track 1 SO-101 real-robot console submission entry point (`dummy_eval.py`).

Compatible with `track1_robot_console/scripts/robot_console.py` and `scripts/policy_adapter.py`:
  .venv/bin/python scripts/robot_console.py /path/to/eai2026-so101-project/dummy_eval.py

Features for real-robot 30 Hz deployment on RTX 4070 (8 GB VRAM):
  - Exports `DummyPolicyConfig` and `DummyPolicy` (`reset`, `get_action`, `get_actions`).
  - Loads only mode-relevant checkpoints (`lift`+`stack` for `single_arm`, `sort` for `dual_arm`).
  - Uses precomputed 408-d text embeddings (`real_task_text_embeds.npz`) — zero internet / HF dependency
    and exact alignment with canonical training prompts (`lift` -> `"lift up the red cube"`).
  - Caches loaded GPU runners across `check` -> `run` calls to avoid disk reloads or stalls.
  - Supports runtime tuning via env vars:
      EAI_CKPT_DIR          : directory containing `real_act_{task}_aug_360x480_d384/best.pt` or `{task}.pt`
      EAI_TEMPORAL_ENSEMBLE : "1" (default, smooth 30 Hz closed-loop) or "0" (open-loop action chunking)
      EAI_ACTION_HORIZON    : int steps per call (default: 1 when TE=1, 12 when TE=0)
      EAI_ENSEMBLE_M        : float exponential decay for temporal ensemble (default: 0.05)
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


def _find_checkpoint(task: str, explicit_dir: str = "") -> Path | None:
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

    rel_candidates = (
        f"real_act_{task}_aug_360x480_d384/best.pt",
        f"real_act_{task}_aug/best.pt",
        f"real_act_{task}/best.pt",
        f"real_act_{task}.pt",
        f"{task}.pt",
    )
    for root in roots:
        if not root.is_dir():
            continue
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file():
                return cand.resolve()
    return None


@dataclass
class DummyPolicyConfig:
    """Configuration accepted by `track1_robot_console/scripts/policy_adapter.py`."""

    policy_type: Literal["single_arm", "dual_arm"] = "single_arm"
    checkpoint_dir: str = ""
    device: str = ""
    temporal_ensemble: bool | None = None
    action_horizon: int | None = None
    ensemble_m: float | None = None
    text_embeds_path: str = ""


class DummyPolicy:
    """30 Hz real-robot ACT policy compatible with `track1_robot_console`."""

    def __init__(self, config: DummyPolicyConfig | None = None) -> None:
        self.config = config or DummyPolicyConfig()
        if self.config.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError(f"Unsupported policy_type: {self.config.policy_type!r}")

        self.action_dim = 12 if self.config.policy_type == "dual_arm" else 6
        self.temporal_ensemble = (
            _env_bool("EAI_TEMPORAL_ENSEMBLE", True)
            if self.config.temporal_ensemble is None
            else bool(self.config.temporal_ensemble)
        )
        if self.config.action_horizon is not None:
            self.action_horizon = int(self.config.action_horizon)
        elif os.environ.get("EAI_ACTION_HORIZON", "").strip():
            self.action_horizon = int(os.environ["EAI_ACTION_HORIZON"])
        else:
            # Temporal ensemble needs horizon=1 so the console calls get_action at 30 Hz.
            self.action_horizon = 1 if self.temporal_ensemble else 12

        if self.config.ensemble_m is not None:
            self.ensemble_m = float(self.config.ensemble_m)
        elif os.environ.get("EAI_ENSEMBLE_M", "").strip():
            self.ensemble_m = float(os.environ["EAI_ENSEMBLE_M"])
        else:
            self.ensemble_m = 0.05

        self.device = (
            self.config.device
            or os.environ.get("EAI_DEVICE", "").strip()
            or "cuda"
        )

        needed_tasks = ("sort",) if self.config.policy_type == "dual_arm" else ("lift", "stack")
        ckpt_map: dict[str, str] = {}
        missing: list[str] = []
        for task in needed_tasks:
            found = _find_checkpoint(task, self.config.checkpoint_dir)
            if found is not None:
                ckpt_map[task] = str(found)
            else:
                missing.append(task)
        if not ckpt_map:
            raise FileNotFoundError(
                f"No real-robot checkpoints found for {needed_tasks} "
                f"(checked EAI_CKPT_DIR, {REPO_ROOT / 'checkpoints'}, {REPO_ROOT / 'outputs/runs'})."
            )

        cache_key = (
            self.config.policy_type,
            tuple(sorted(ckpt_map.items())),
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
