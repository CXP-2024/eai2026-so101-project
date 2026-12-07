"""VLM subgoal verifier using sliding-window RGB frames and non-privileged proprioception."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.planner import annotate_front_view
from eai_so101.vlm.schema import SubgoalStep, VerificationResult


def summarize_proprioception(
    left_qpos: np.ndarray,
    right_qpos: np.ndarray,
    active_arm: str,
    skill: str = "pick",
) -> str:
    """Summarize non-privileged gripper joint state in human-readable form for the VLM."""
    q = right_qpos if active_arm == "right" else left_qpos
    g = float(q[5])
    if skill == "pick":
        if g >= 0.42:
            grip_desc = f"open/empty ({g:.2f} rad)"
        elif g <= 0.13:
            grip_desc = f"fully closed near empty jaw contact ({g:.2f} rad — NOT holding a 3cm cube)"
        else:
            grip_desc = f"closed gripping ~3cm object ({g:.2f} rad)"
    else:
        # For place_in_zone / place_on, returning to home tucks the empty gripper back to ~0.00 rad
        if g >= 0.42:
            grip_desc = f"open and empty ({g:.2f} rad)"
        elif g <= 0.13:
            grip_desc = f"empty closed at parked home pose ({g:.2f} rad — NOT holding a cube)"
        else:
            grip_desc = f"partially closed around ~3cm width ({g:.2f} rad — MAY still be holding cube)"
    return (
        f"Active arm: {active_arm}. {active_arm} gripper angle = {grip_desc}; "
        f"left_grip={float(left_qpos[5]):.2f} rad, right_grip={float(right_qpos[5]):.2f} rad."
    )


VERIFIER_SYSTEM_PROMPT = """You are a strict visual subgoal verifier for a bimanual SO-101 robot cell.

CAMERA & ZONE CONVENTION:
- Overhead `front` camera faces the robot bases (top of image).
- Image-LEFT = ROBOT RIGHT ZONE (served by RIGHT arm, top-left).
- Image-CENTER = MIDDLE ZONE.
- Image-RIGHT = ROBOT LEFT ZONE (served by LEFT arm, top-right).
- Optional `wrist` image shows close-up of the active arm's gripper jaws.

VERIFICATION RULES:
- Answer `satisfied=true` ONLY if the visual evidence clearly confirms the subgoal's `expected_state` has ALREADY been achieved.
- For `pick`:
  - The target object (colored cube, cup/handle, or specified tabletop item) MUST visibly be grasped between the active gripper jaws AND lifted above the tabletop (or moved up out of its initial table spot between t-1 and latest frame), AND gripper angle must be closed around the object (between 0.14 and 0.42 rad for a 3cm cube, or between 0.08 and 0.42 rad for a slender cup handle when visibly lifted).
  - If the gripper angle is >=0.42 rad (open), or <=0.13 rad with no object visibly lifted between the jaws, or the target object is still resting flat on the table, `satisfied=false`, `failure_mode="not_grasped"`.
  - If the object slipped out onto the table/zone, `satisfied=false`, `failure_mode="dropped"`.
- For `place_in_zone`:
  - The target colored cube MUST be visibly resting inside the specified target zone (`left`, `middle`, or `right`), AND the active gripper must NOT still be holding it (gripper either open >=0.42 rad OR parked empty at home <=0.13 rad clear of the cube).
  - If still held in midair, `satisfied=false`, `failure_mode="in_progress"` or `"dropped"`.
  - If resting in the wrong zone, `satisfied=false`, `failure_mode="wrong_zone"`.
- For `place_on`:
  - CAMERA GEOMETRY NOTE: The overhead front camera sits above the middle zone with wide-angle perspective. When a cube is cleanly stacked ON TOP of a base cube in the left or right zone, radial perspective parallax makes the upper cube appear slightly shifted outward and partially overlapping/occluding the base cube's top face (with the base cube's lower/side face still visible underneath).
  - Answer `satisfied=true` if the target cube is visibly resting on/overlapping the base cube as a vertical two-cube stack in the target zone (no gap of white tabletop between them, upper cube overlapping the base cube's footprint, and the active gripper is open >=0.42 rad or parked empty <=0.13 rad clear of the stack).
  - Answer `satisfied=false`, `failure_mode="misaligned_stack"` ONLY if the two cubes are clearly separated on the tabletop with white table visible between them, or the upper cube has toppled off onto the table, or is in the wrong zone.

Return ONLY valid JSON:
{
  "satisfied": true | false,
  "confidence": 0.0_to_1.0,
  "failure_mode": "none" | "not_grasped" | "dropped" | "wrong_zone" | "misaligned_stack" | "in_progress" | "other",
  "reason": "brief 1-sentence visual explanation"
}"""


class VLMVerifier:
    """Verify whether an atomic subgoal's expected state is satisfied from recent frames."""

    def __init__(
        self,
        client: ParateraVLMClient,
        annotate_zones: bool = True,
        include_wrist: bool = True,
    ) -> None:
        self.client = client
        self.annotate_zones = annotate_zones
        self.include_wrist = include_wrist

    def verify(
        self,
        front_frames: Sequence[np.ndarray],
        step: SubgoalStep,
        wrist_frames: Sequence[np.ndarray] | None = None,
        left_qpos: np.ndarray | None = None,
        right_qpos: np.ndarray | None = None,
        annotate: bool | None = None,
        include_wrist: bool | None = None,
        model_override: str | None = None,
    ) -> VerificationResult:
        use_ann = self.annotate_zones if annotate is None else annotate
        use_wrist = self.include_wrist if include_wrist is None else include_wrist

        images: list[tuple[str, np.ndarray]] = []
        n_front = len(front_frames)
        for i, fr in enumerate(front_frames):
            img = annotate_front_view(fr) if use_ann else np.asarray(fr, dtype=np.uint8)
            tag = "Front view (latest):" if i == n_front - 1 else f"Front view (t-{n_front - 1 - i}):"
            images.append((tag, img))

        if use_wrist and wrist_frames:
            images.append((f"{step.arm.capitalize()} wrist camera (latest):", np.asarray(wrist_frames[-1], dtype=np.uint8)))

        proprio_txt = (
            summarize_proprioception(left_qpos, right_qpos, step.arm, skill=step.skill)
            if (left_qpos is not None and right_qpos is not None)
            else f"Active arm: {step.arm}"
        )
        zone_explain = {
            "right": "'right' (labeled 'right zone (R-arm)' on the IMAGE-LEFT side!)",
            "left": "'left' (labeled 'left zone (L-arm)' on the IMAGE-RIGHT side!)",
            "middle": "'middle' (labeled 'middle zone' in the IMAGE-CENTER)",
        }.get(step.target_zone or "", str(step.target_zone))
        user_text = (
            f"Current subgoal: {step.subtask_prompt}\n"
            f"Skill: {step.skill} | Target cube: {step.object_color} | "
            f"Target zone: {zone_explain} | Base cube: {step.target_object}\n"
            f"Expected state to verify: {step.expected_state}\n"
            f"Proprioception: {proprio_txt}\n"
            "NOTE: Follow the bottom image zone labels ('right zone (R-arm)' is image-left; "
            "'left zone (L-arm)' is image-right). Has the expected state been satisfied? Return JSON only."
        )

        payload, model_used, dt, raw = self.client.chat_vision_json(
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            user_text=user_text,
            images=images,
            max_tokens=220,
            temperature=0.0,
            model_override=model_override,
        )
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON dict from verifier, got {type(payload)}")

        sat_raw = payload.get("satisfied", False)
        if isinstance(sat_raw, str):
            satisfied = sat_raw.strip().lower() in ("true", "yes", "1")
        else:
            satisfied = bool(sat_raw)

        conf = float(payload.get("confidence", 0.8 if satisfied else 0.7))
        fmode = str(payload.get("failure_mode", "none" if satisfied else "other")).strip().lower()
        reason = str(payload.get("reason", "")).strip()
        return VerificationResult(
            satisfied=satisfied,
            confidence=max(0.0, min(1.0, conf)),
            failure_mode=fmode,
            reason=reason,
            latency_s=dt,
            model_used=model_used,
            raw_text=raw,
        )
