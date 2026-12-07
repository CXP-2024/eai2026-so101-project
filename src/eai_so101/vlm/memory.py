"""General Episodic Keyframe Memory & Structured Working-Memory Blackboard for Embodied VLM Agents.

Task-agnostic memory pipeline designed to solve partial-observability benchmarks (SO101-MemBench):
  1. `VisualKeyframeMemory`: Monitors the tabletop ROI using fast max-patch visual novelty so any
     transient visual cue (flashing cube, disappearing zone pad, object swap) is automatically
     captured into a compact chronological keyframe sequence with zero task-specific rules.
  2. `WorkingMemory`: Structured episodic blackboard storing VLM-extracted cue bindings, ordered
     sequences, initial 0-1000 object coordinates, and verified execution event counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from eai_so101.policies.visual_prompt import draw_vlm_coordinate_grid
from eai_so101.vlm.client import ParateraVLMClient


MEMORY_EXTRACT_SYSTEM_PROMPT = (
    "You are the episodic visual memory module of a dual-arm tabletop robot (SO-101). "
    "You are given a chronological sequence of keyframes captured at the start of an episode, "
    "each stamped with an EVENT number and timestep (t=...), plus a 0-1000 coordinate grid "
    "(x left->right, y top->bottom; RIGHT ZONE is on image-left, MIDDLE ZONE in center, LEFT ZONE on image-right). "
    "Analyze ALL visual changes across the keyframes carefully:\n"
    "- Temporary colored cue pads in left/right zones that later disappear.\n"
    "- Cubes that are highlighted one by one with a bright white-gold halo/beacon in a specific chronological order.\n- Objects/cubes covered by identical opaque cups and shuffled via swaps: track EVERY swap step-by-step across the chronological EVENT frames (noting which two slots move off-center in opposing arcs during each swap) to determine the exact FINAL zone/slot of the target cube!\n"
    "- Initial 0-1000 coordinates of colored cubes on the tabletop.\n"
    "- Any required repetition count in the task instruction.\n"
    "Return ONLY valid JSON with keys:\n"
    "{\n"
    '  "summary": "short factual summary of what changed across frames",\n'
    '  "cue_bindings": {"left_zone": [...], "right_zone": [...]},\n'
    '  "ordered_sequence": ["color1", "color2", ...],\n'
    '  "initial_object_coords_1000": {"red": [x, y], ...},\n'
    '  "concrete_task_instruction": "Self-contained explicit instruction resolving ALL visual/memory cues into exact colors, exact order, exact counts, and/or exact [x, y] return coordinates."\n'
    "}"
)


@dataclass
class KeyframeRecord:
    step: int
    rgb: np.ndarray
    patch_diff: float


@dataclass
class WorkingMemory:
    summary: str = ""
    cue_bindings: dict[str, list[str]] = field(default_factory=dict)
    ordered_sequence: list[str] = field(default_factory=list)
    initial_object_coords_1000: dict[str, list[int]] = field(default_factory=dict)
    concrete_task_instruction: str = ""
    event_log: list[str] = field(default_factory=list)

    def to_context_str(self) -> str:
        parts = []
        if self.summary:
            parts.append(f"Episodic Memory Summary: {self.summary}")
        if self.ordered_sequence:
            parts.append(f"Remembered Sequence (STRICT ORDER): {self.ordered_sequence}")
        if self.cue_bindings:
            parts.append(f"Remembered Zone Cue Bindings: {self.cue_bindings}")
        if self.initial_object_coords_1000:
            parts.append(f"Initial Object Coordinates (0-1000): {self.initial_object_coords_1000}")
        if self.event_log:
            parts.append("Completed Execution History:\n" + "\n".join(f"  - {e}" for e in self.event_log[-10:]))
        return "\n".join(parts)


class VisualKeyframeMemory:
    """Task-agnostic dual-scale visual novelty buffer supporting BOTH discrete flashes and smooth motion.

    Uses two complementary signals on a downsampled tabletop ROI (`10x7` grid of `16x16` patches):
      - `step_diff`: frame-to-frame max-patch change. Any `step_diff >= motion_thresh` (default 2.2)
        indicates active tabletop motion (e.g., smooth cup glide/swap) so `is_scene_settled()` will
        not exit prematurely.
      - `kf_diff`: max-patch divergence from the last stored keyframe. Triggers a new keyframe
        whenever `kf_diff >= patch_diff_thresh` (even mid-motion, capturing swap midpoints) OR when
        the scene just settled after motion (`post_motion_settle`) with `kf_diff >= settle_diff_thresh`.
    """

    def __init__(
        self,
        patch_diff_thresh: float = 18.0,
        motion_thresh: float = 2.2,
        settle_diff_thresh: float = 8.0,
        min_gap_steps: int = 10,
        settle_steps: int = 20,
        max_keyframes: int = 8,
    ) -> None:
        self.patch_diff_thresh = patch_diff_thresh
        self.motion_thresh = motion_thresh
        self.settle_diff_thresh = settle_diff_thresh
        self.min_gap_steps = min_gap_steps
        self.settle_steps = settle_steps
        self.max_keyframes = max_keyframes
        self.reset()

    def reset(self) -> None:
        self.keyframes: list[KeyframeRecord] = []
        self._last_kf_roi: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._last_change_step: int = -1
        self._last_kf_step: int = -999
        self._was_moving: bool = False
        self._step_count: int = 0

    @staticmethod
    def _extract_roi(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        roi = rgb[int(0.18 * h) : int(0.86 * h), int(0.04 * w) : int(0.96 * w)]
        return cv2.resize(roi, (160, 112), interpolation=cv2.INTER_AREA).astype(np.float32)

    @staticmethod
    def _max_patch_diff(a: np.ndarray, b: np.ndarray) -> float:
        diff = np.abs(a - b).mean(axis=-1)
        patches = diff.reshape(7, 16, 10, 16).mean(axis=(1, 3))
        return float(patches.max())

    def observe(self, step: int, front_rgb: np.ndarray) -> bool:
        """Observe a frame; returns True if a new episodic keyframe was stored."""
        self._step_count = step
        roi = self._extract_roi(front_rgb)

        if self._last_kf_roi is None:
            self.keyframes.append(KeyframeRecord(step=step, rgb=front_rgb.copy(), patch_diff=0.0))
            self._last_kf_roi = roi
            self._prev_roi = roi
            self._last_kf_step = step
            self._last_change_step = step
            return True

        step_diff = self._max_patch_diff(roi, self._prev_roi) if self._prev_roi is not None else 0.0
        kf_diff = self._max_patch_diff(roi, self._last_kf_roi)
        self._prev_roi = roi

        is_moving = step_diff >= self.motion_thresh
        if is_moving:
            self._last_change_step = step
            self._was_moving = True

        # Trigger 1: Significant visual novelty vs last keyframe (captures both flashes AND smooth swap midpoints)
        gap_ok = (step - self._last_kf_step) >= self.min_gap_steps
        novel_trigger = (kf_diff >= self.patch_diff_thresh) and gap_ok

        # Trigger 2: Crisp post-motion settled frame (3 steps after motion stops, if scene changed from last kf)
        just_settled = (
            self._was_moving
            and (not is_moving)
            and (step - self._last_change_step) == 3
            and (kf_diff >= self.settle_diff_thresh)
            and (step - self._last_kf_step) >= 4
        )
        if just_settled:
            self._was_moving = False

        if novel_trigger or just_settled:
            self.keyframes.append(KeyframeRecord(step=step, rgb=front_rgb.copy(), patch_diff=kf_diff))
            self._last_kf_roi = roi
            self._last_kf_step = step
            return True
        return False

    def is_scene_settled(self, current_step: int, instruction: str) -> bool:
        """Decide when the opening observation / visual-cue window has finished (task-agnostic)."""
        low = instruction.lower()
        expects_cue = any(
            kw in low
            for kw in ("observe", "watch", "cue", "highlight", "flash", "start of the episode", "disappear", "shuffle", "swap")
        )
        if not expects_cue:
            return current_step >= 1
        min_wait = 32
        return (current_step >= min_wait) and ((current_step - self._last_change_step) >= self.settle_steps)

    def select_keyframes(self) -> list[KeyframeRecord]:
        """Compress captured keyframes to <= max_keyframes, always keeping first, last, and evenly spread intermediates."""
        kfs = self.keyframes
        if len(kfs) <= self.max_keyframes:
            return list(kfs)
        idxs = np.linspace(0, len(kfs) - 1, self.max_keyframes).round().astype(int).tolist()
        seen = []
        for i in idxs:
            if i not in seen:
                seen.append(i)
        return [kfs[i] for i in seen]

    def render_annotated_keyframes(self) -> list[tuple[str, np.ndarray]]:
        """Stamp chronological EVENT badges + 0-1000 coordinate grid onto selected keyframes."""
        out: list[tuple[str, np.ndarray]] = []
        for idx, kf in enumerate(self.select_keyframes()):
            img = draw_vlm_coordinate_grid(kf.rgb)
            badge = f"EVENT #{idx + 1} (t={kf.step})"
            cv2.rectangle(img, (8, 28), (225, 56), (0, 0, 0), -1)
            cv2.putText(img, badge, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
            out.append((f"{badge}:", img))
        return out


def extract_working_memory_vlm(
    client: ParateraVLMClient,
    kf_memory: VisualKeyframeMemory,
    instruction: str,
) -> WorkingMemory:
    """Single general VLM call converting chronological keyframes + instruction into WorkingMemory."""
    images = kf_memory.render_annotated_keyframes()
    user_txt = (
        f"Original Task Instruction: {instruction}\n"
        f"Number of captured episodic keyframes: {len(images)} (in strict chronological order from EVENT #1 to EVENT #{len(images)}).\n"
        f"Inspect every frame carefully. If cubes were highlighted one by one across different EVENT frames, "
        f"list their colors in exact chronological order in `ordered_sequence`. "
        f"If temporary colored pads appeared in LEFT ZONE (image-right) and RIGHT ZONE (image-left) in early frames, "
        f"record them in `cue_bindings`. "
        f"Always record visible cubes' initial [x, y] (0-1000) coordinates in `initial_object_coords_1000`, "
        f"and write a crystal-clear, self-contained `concrete_task_instruction`."
    )
    payload, _, _, _ = client.chat_vision_json(
        system_prompt=MEMORY_EXTRACT_SYSTEM_PROMPT,
        user_text=user_txt,
        images=images,
        max_tokens=512,
        temperature=0.0,
    )
    wm = WorkingMemory(concrete_task_instruction=instruction)
    if isinstance(payload, dict):
        wm.summary = str(payload.get("summary", ""))
        cb = payload.get("cue_bindings")
        if isinstance(cb, dict):
            wm.cue_bindings = {str(k): [str(x).lower() for x in v] for k, v in cb.items() if isinstance(v, list)}
        seq = payload.get("ordered_sequence")
        if isinstance(seq, list):
            wm.ordered_sequence = [str(x).lower().strip() for x in seq if x]
        coords = payload.get("initial_object_coords_1000")
        if isinstance(coords, dict):
            for k, v in coords.items():
                if isinstance(v, list) and len(v) == 2:
                    wm.initial_object_coords_1000[str(k).lower().strip()] = [int(round(float(v[0]))), int(round(float(v[1])))]
        ci = payload.get("concrete_task_instruction")
        if isinstance(ci, str) and ci.strip():
            wm.concrete_task_instruction = ci.strip()
    return wm
