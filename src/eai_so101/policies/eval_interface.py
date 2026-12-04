"""Course real-robot & simulation evaluation interface compatible with `dummy_eval.py`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass
class DeployPolicyConfig:
    policy_type: Literal["single_arm", "dual_arm"] = "single_arm"
    backend: Literal["act", "lang_act", "hierarchical_vlm", "skill_agent"] = "act"
    checkpoint_path: str = ""
    pick_checkpoint_path: str = ""
    place_checkpoint_path: str = ""
    action_horizon: int = 16
    replan_every: int = 8
    temporal_ensemble: bool = False
    vlm_model: str = "DeepSeek-V4-Flash"
    async_verify: bool = True
    device: str = "cuda"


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
