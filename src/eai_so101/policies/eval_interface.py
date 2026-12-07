"""Course real-robot & simulation evaluation interface compatible with `dummy_eval.py`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch


@dataclass
class DeployPolicyConfig:
    policy_type: Literal["single_arm", "dual_arm"] = "single_arm"
    backend: Literal["act", "lang_act", "hierarchical_vlm", "skill_agent", "real_act"] = "act"
    checkpoint_path: str = ""
    pick_checkpoint_path: str = ""
    place_checkpoint_path: str = ""
    real_checkpoints: dict[str, str] = field(default_factory=dict)
    action_horizon: int = 16
    replan_every: int = 8
    temporal_ensemble: bool = False
    ensemble_m: float = 0.05
    vlm_model: str = "GLM-4.5V"
    async_verify: bool = True
    device: str = "cuda"


class RealACTPolicyRunner:
    """Native 30 Hz real-robot runner for `train_real_act.py` checkpoints (6-DoF or 12-DoF).

    Accepts either nested `{"images": {...}, "state": {...}, "prompt": ...}` or flat LeRobot keys
    `{"observation.images.front": ..., "observation.state": ..., "task": ...}`. When `real_checkpoints`
    maps task names (`lift`/`stack`/`sort`) to checkpoints, automatically routes by prompt.
    """

    def __init__(
        self,
        checkpoint_path: str = "",
        real_checkpoints: dict[str, str] | None = None,
        device: str = "cuda",
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.05,
    ) -> None:
        from eai_so101.policies.lang_act import LangACTConfig, LangACTPolicy, TextEncoderCache

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.temporal_ensemble = temporal_ensemble
        self.ensemble_m = float(ensemble_m)
        self._te_step: int = 0
        self._te_history: list[tuple[int, np.ndarray]] = []
        self._ckpt_map: dict[str, str] = dict(real_checkpoints or {})
        if checkpoint_path and "default" not in self._ckpt_map:
            self._ckpt_map["default"] = checkpoint_path
        if not self._ckpt_map:
            raise ValueError("RealACTPolicyRunner requires `checkpoint_path` or `real_checkpoints`")

        self._models: dict[str, tuple[LangACTPolicy, dict[str, np.ndarray], LangACTConfig]] = {}
        self._text_enc: TextEncoderCache | None = None
        for key, path in self._ckpt_map.items():
            ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
            cfg = LangACTConfig(**ckpt["config"])
            model = LangACTPolicy(cfg).to(self.device)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
            stats = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["stats"].items()}
            self._models[key] = (model, stats, cfg)
            if self._text_enc is None:
                self._text_enc = TextEncoderCache(model_name=cfg.text_model_name, device=str(self.device))

    def reset(self, **kwargs: Any) -> None:
        self._te_step = 0
        self._te_history.clear()
        return None

    def _select_key(self, prompt: str) -> str:
        p = prompt.lower()
        for k in ("lift", "stack", "sort"):
            if k in p and k in self._models:
                return k
        if "default" in self._models:
            return "default"
        return next(iter(self._models))

    @staticmethod
    def _resize_rgb(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        th, tw = hw
        arr = np.asarray(img, dtype=np.uint8)
        if arr.shape[0] != th or arr.shape[1] != tw:
            arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return arr

    def _extract_obs(
        self, obs: dict[str, Any], cfg: Any
    ) -> tuple[np.ndarray, np.ndarray, str]:
        prompt = str(obs.get("prompt") or obs.get("task") or "")
        hw = (int(cfg.img_h), int(cfg.img_w))

        if "images" in obs and isinstance(obs["images"], dict):
            im = obs["images"]
            front = self._resize_rgb(im["front"], hw)
            if cfg.num_cams == 3:
                lw = self._resize_rgb(im["left_wrist"], hw)
                rw = self._resize_rgb(im["right_wrist"], hw)
                imgs = np.stack([front, lw, rw], axis=0)
            else:
                wr = self._resize_rgb(im.get("wrist", im.get("right_wrist")), hw)
                imgs = np.stack([front, wr], axis=0)
        else:
            front = self._resize_rgb(obs["observation.images.front"], hw)
            if cfg.num_cams == 3:
                lw = self._resize_rgb(obs["observation.images.left_wrist"], hw)
                rw = self._resize_rgb(obs["observation.images.right_wrist"], hw)
                imgs = np.stack([front, lw, rw], axis=0)
            else:
                wr = self._resize_rgb(obs.get("observation.images.wrist", obs.get("observation.images.right_wrist")), hw)
                imgs = np.stack([front, wr], axis=0)

        if "observation.state" in obs:
            state = np.asarray(obs["observation.state"], dtype=np.float32).reshape(-1)
        elif isinstance(obs.get("state"), dict):
            st = obs["state"]
            if cfg.state_dim == 12:
                state = np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
            else:
                state = np.asarray(st.get("right_arm", st.get("arm")), dtype=np.float32).reshape(-1)
        else:
            state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)

        return imgs, state[: cfg.state_dim], prompt

    @torch.no_grad()
    def get_action(self, observation: dict[str, Any], horizon: int = 16) -> np.ndarray:
        prompt_hint = str(observation.get("prompt") or observation.get("task") or "")
        key = self._select_key(prompt_hint)
        model, stats, cfg = self._models[key]
        imgs, state, prompt = self._extract_obs(observation, cfg)

        imgs_t = torch.from_numpy(np.transpose(imgs, (0, 3, 1, 2)).astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
        s_norm = (state - stats["state_mean"]) / stats["state_std"]
        s_t = torch.from_numpy(s_norm.astype(np.float32)).unsqueeze(0).to(self.device)
        assert self._text_enc is not None
        t_emb = self._text_enc.encode([prompt], self.device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred_norm, _, _ = model(imgs_t, s_t, t_emb)
        pred = pred_norm[0].float().cpu().numpy() * stats["action_std"][None, :] + stats["action_mean"][None, :]
        if self.temporal_ensemble and horizon == 1:
            self._te_history.append((self._te_step, pred))
            cutoff = self._te_step - len(pred) + 1
            self._te_history = [(t0, c) for (t0, c) in self._te_history if t0 >= cutoff]
            num = np.zeros(pred.shape[1], dtype=np.float64)
            den = 0.0
            for t0, c in self._te_history:
                off = self._te_step - t0
                if 0 <= off < len(c):
                    w = float(np.exp(-self.ensemble_m * off))
                    num += w * c[off]
                    den += w
            self._te_step += 1
            return (num / max(den, 1e-8)).astype(np.float32)[None, :]
        if horizon <= len(pred):
            return pred[:horizon].astype(np.float32)
        pad = np.repeat(pred[-1:], horizon - len(pred), axis=0)
        return np.concatenate([pred, pad], axis=0).astype(np.float32)


class DeployableSO101Policy:
    """Unified evaluation wrapper exposing `reset()` and `get_action(obs)` (and `get_actions`)."""

    def __init__(self, config: DeployPolicyConfig) -> None:
        self.config = config
        self.action_dim = 6 if config.policy_type == "single_arm" else 12
        self.action_horizon = config.action_horizon

        if config.backend == "act":
            from eai_so101.policies.act import ACTPolicyRunner

            self.runner: Any = ACTPolicyRunner(
                checkpoint_path=config.checkpoint_path,
                device=config.device,
                replan_every=config.replan_every,
                temporal_ensemble=config.temporal_ensemble,
            )
        elif config.backend == "lang_act":
            from eai_so101.policies.lang_act import LangACTPolicyRunner

            self.runner = LangACTPolicyRunner(
                checkpoint_path=config.checkpoint_path,
                device=config.device,
                replan_every=config.replan_every,
                temporal_ensemble=config.temporal_ensemble,
            )
        elif config.backend == "real_act":
            self.runner = RealACTPolicyRunner(
                checkpoint_path=config.checkpoint_path,
                real_checkpoints=config.real_checkpoints,
                device=config.device,
                temporal_ensemble=config.temporal_ensemble,
                ensemble_m=config.ensemble_m,
            )
        elif config.backend == "hierarchical_vlm":
            from eai_so101.policies.hierarchical import HierarchicalVLMPolicy
            from eai_so101.policies.lang_act import LangACTPolicyRunner
            from eai_so101.vlm.client import ParateraVLMClient

            executor = LangACTPolicyRunner(
                checkpoint_path=config.checkpoint_path,
                device=config.device,
                replan_every=config.replan_every,
                temporal_ensemble=config.temporal_ensemble,
            )
            client = ParateraVLMClient(preferred_model=config.vlm_model, allow_fallback=True)
            self.runner = HierarchicalVLMPolicy(
                executor=executor,
                vlm_client=client,
                mode="ours",
                async_verify=config.async_verify,
            )
        elif config.backend == "skill_agent":
            from eai_so101.vlm.client import ParateraVLMClient
            from eai_so101.vlm.skill_agent import EmbodiedSkillAgent

            client = ParateraVLMClient(preferred_model=config.vlm_model, allow_fallback=True)
            self.runner = EmbodiedSkillAgent.from_checkpoints(
                pick_ckpt=config.pick_checkpoint_path or config.checkpoint_path,
                place_ckpt=config.place_checkpoint_path or config.checkpoint_path,
                vlm_client=client,
                device=config.device,
                replan_every=config.replan_every,
                temporal_ensemble=config.temporal_ensemble,
                ensemble_m=config.ensemble_m,
            )
        else:
            raise ValueError(f"Unknown backend: {config.backend}")

    def reset(self, **kwargs: Any) -> None:
        self.runner.reset(**kwargs)

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        """Return `(action_horizon, action_dim)` float32 target joint positions."""
        chunk = self.runner.get_action(observation, horizon=self.action_horizon)
        if self.config.policy_type == "single_arm" and chunk.shape[1] == 12:
            # Slice right arm dims [6:12] if running a unified dual-arm model in single-arm mode
            chunk = chunk[:, 6:12]
        return np.asarray(chunk, dtype=np.float32)

    def get_actions(self, observation: dict[str, Any]) -> np.ndarray:
        """Alias in case course harness uses `get_actions` (plural)."""
        return self.get_action(observation)
