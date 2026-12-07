"""Concrete pluggable physical skills: PickSkill, PlaceSkill, and RetractSkill."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.policies.lang_act import LangACTPolicyRunner, TextEncoderCache
from eai_so101.skills.base import PhysicalSkill, SkillCall, SkillSpec


class VisualPromptedSkill(PhysicalSkill):
    """Generic neural physical skill backed by a Visual-Prompted ACT checkpoint."""

    def __init__(
        self,
        spec: SkillSpec,
        checkpoint_path: str | Path,
        device: str = "cuda",
        replan_every: int = 32,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.05,
        text_encoder: TextEncoderCache | None = None,
    ) -> None:
        self._spec = spec
        self.runner = LangACTPolicyRunner(
            checkpoint_path=checkpoint_path,
            device=device,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            text_encoder=text_encoder,
        )
        self._active_call: SkillCall | None = None

    @property
    def spec(self) -> SkillSpec:
        return self._spec

    def reset(self) -> None:
        self.runner.reset()
        self._active_call = None

    def clear_cache(self) -> None:
        self.runner.clear_chunk_cache()

    def start(self, call: SkillCall, obs: dict[str, Any]) -> None:
        self._active_call = call
        self.runner.clear_chunk_cache()

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        call = self._active_call
        return self.runner.get_step_action(
            obs,
            prompt_override=call.prompt if call else None,
            target_norm=call.target_xy if call else None,
        )

    def get_action(self, obs: dict[str, Any], horizon: int = 16) -> np.ndarray:
        call = self._active_call
        chunk = self.runner.predict_chunk(
            obs,
            prompt_override=call.prompt if call else None,
            target_norm=call.target_xy if call else None,
        )
        if len(chunk) >= horizon:
            return chunk[:horizon].astype(np.float32)
        pad = np.repeat(chunk[-1:], horizon - len(chunk), axis=0)
        return np.concatenate([chunk, pad], axis=0).astype(np.float32)


class PickSkill(VisualPromptedSkill):
    """Spatially grounded grasping skill `pick(arm, target_xy)` with workspace reachability guard.

    Front-camera horizontal convention (normalized `nx` in [0, 1]):
      - Image-LEFT (`nx` small)  = robot RIGHT arm side
      - Image-RIGHT (`nx` large) = robot LEFT arm side
    """

    LEFT_ARM_MIN_NX: float = 0.405
    RIGHT_ARM_MAX_NX: float = 0.655

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        replan_every: int = 32,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.05,
        text_encoder: TextEncoderCache | None = None,
        enforce_reachability: bool = True,
    ) -> None:
        self.enforce_reachability = enforce_reachability
        spec = SkillSpec(
            name="pick",
            description=(
                "Grasp and lift the target object at normalized 2D front-camera coordinate `target_xy=[nx, ny]` "
                "using the specified arm (`left` or `right`)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_xy": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Normalized [nx, ny] in [0, 1] on the front camera image.",
                    },
                    "object_color": {"type": "string", "description": "Semantic target description/color."},
                },
                "required": ["arm", "target_xy"],
            },
            default_timeout_steps=100,
        )
        super().__init__(
            spec=spec,
            checkpoint_path=checkpoint_path,
            device=device,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            text_encoder=text_encoder,
        )

    def check_preconditions(self, call: SkillCall, obs: dict[str, Any]) -> tuple[bool, str]:
        if call.arm not in ("left", "right"):
            return False, f"Invalid arm {call.arm!r}; expected 'left' or 'right'."
        if call.target_xy is None:
            return False, "pick() requires a grounded target_xy=[nx, ny] coordinate."
        nx, ny = call.target_xy
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return False, f"target_xy=({nx:.3f}, {ny:.3f}) is out of normalized [0, 1] image bounds."
        if self.enforce_reachability:
            if call.arm == "left" and nx < self.LEFT_ARM_MIN_NX:
                return (
                    False,
                    f"Target nx={nx:.3f} is beyond left-arm reach (min {self.LEFT_ARM_MIN_NX:.3f}; "
                    "image-left is the right-arm side). Consider switching arm or repositioning.",
                )
            if call.arm == "right" and nx > self.RIGHT_ARM_MAX_NX:
                return (
                    False,
                    f"Target nx={nx:.3f} is beyond right-arm reach (max {self.RIGHT_ARM_MAX_NX:.3f}; "
                    "image-right is the left-arm side). Consider switching arm or repositioning.",
                )
        return True, ""


class PlaceSkill(VisualPromptedSkill):
    """Spatially grounded placement & stacking skill `place(arm, target_xy)`."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        replan_every: int = 32,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.05,
        text_encoder: TextEncoderCache | None = None,
    ) -> None:
        spec = SkillSpec(
            name="place",
            description=(
                "Move the currently held object to normalized 2D front-camera coordinate `target_xy=[nx, ny]` "
                "(a zone slot or a base object to stack on), release it cleanly, and retract upward."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_xy": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Normalized [nx, ny] in [0, 1] on the front camera image.",
                    },
                    "target_zone": {"type": "string", "enum": ["left", "middle", "right"]},
                    "target_object": {"type": "string", "description": "Optional base object to stack onto."},
                },
                "required": ["arm", "target_xy"],
            },
            default_timeout_steps=120,
        )
        super().__init__(
            spec=spec,
            checkpoint_path=checkpoint_path,
            device=device,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            text_encoder=text_encoder,
        )

    def check_preconditions(self, call: SkillCall, obs: dict[str, Any]) -> tuple[bool, str]:
        if call.arm not in ("left", "right"):
            return False, f"Invalid arm {call.arm!r}; expected 'left' or 'right'."
        if call.target_xy is None:
            return False, "place() requires a grounded target_xy=[nx, ny] coordinate."
        return True, ""


class RetractSkill(PhysicalSkill):
    """Deterministic smooth cosine retraction of an arm back to `ARM_HOME_QPOS`."""

    def __init__(self, duration_steps: int = 14) -> None:
        self.duration_steps = max(4, int(duration_steps))
        self._spec = SkillSpec(
            name="retract",
            description="Smoothly retract the specified arm (`left`, `right`, or `both`) back to its parked home pose.",
            parameters={
                "type": "object",
                "properties": {"arm": {"type": "string", "enum": ["left", "right", "both"]}},
                "required": ["arm"],
            },
            default_timeout_steps=self.duration_steps,
        )
        self._queue: list[np.ndarray] = []

    @property
    def spec(self) -> SkillSpec:
        return self._spec

    def reset(self) -> None:
        self._queue.clear()

    @staticmethod
    def _extract_state12(obs: dict[str, Any]) -> np.ndarray:
        st = obs["state"]
        if "left_arm" in st and "right_arm" in st:
            return np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
        arm = np.asarray(st["arm"], dtype=np.float32)
        return arm if arm.shape[0] == 12 else np.concatenate([arm, arm], axis=-1)

    def start(self, call: SkillCall, obs: dict[str, Any]) -> None:
        q_curr = self._extract_state12(obs)
        q_target = q_curr.copy()
        home_pose = ARM_HOME_QPOS.astype(np.float32).copy()
        if call.arm in ("left", "both"):
            q_target[:6] = home_pose
        if call.arm in ("right", "both"):
            q_target[6:] = home_pose
        self._queue = []
        for s in range(1, self.duration_steps + 1):
            u = 0.5 * (1.0 - np.cos(np.pi * (s / self.duration_steps)))
            self._queue.append(((1.0 - u) * q_curr + u * q_target).astype(np.float32))

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self._queue:
            return self._queue.pop(0)
        return np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

    def check_local_done(self, obs: dict[str, Any], steps_in_skill: int) -> str | None:
        if not self._queue and steps_in_skill > 0:
            return "retract_done"
        return None
