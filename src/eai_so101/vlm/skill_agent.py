"""Embodied Tool-Use Agent orchestrating pluggable physical skills via `SkillRegistry`.

Architecture:
  Observe(front, wrists, proprio)
    -> Plan & Ground via cloud VLM (GLM-4.5V outputs 2D [x1,y1,x2,y2] boxes)
    -> Dispatch `SkillCall(name, arm, target_xy)` through `SkillRegistry`
       (with fast kinematic precondition guards before execution)
    -> Event-Triggered Tool Observation -> Verify -> Advance / Retract+Retry / Replan
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.policies.lang_act import TextEncoderCache
from eai_so101.policies.visual_prompt import ZONE_NORM_CENTERS, draw_vlm_coordinate_grid, find_cube_centroid_hsv
from eai_so101.skills import (
    PhysicalSkill,
    PickSkill,
    PlaceSkill,
    RetractSkill,
    SkillCall,
    SkillRegistry,
    SkillResult,
)
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.memory import (
    VisualKeyframeMemory,
    WorkingMemory,
    _coord_x_to_zone,
    detect_external_motion,
    extract_working_memory_vlm,
    track_mid_episode_motion,
)
from eai_so101.vlm.monitor import EventTriggeredMonitor
from eai_so101.vlm.planner import VLMPlanner
from eai_so101.vlm.schema import SubgoalStep, TaskPlan
from eai_so101.vlm.verifier import VLMVerifier


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise 2D open-vocabulary visual grounding module for a tabletop SO-101 robot camera. "
    "The image has a 0-1000 coordinate grid (x left->right, y top->bottom) with labeled ticks every 100 units "
    "and zone headers (RIGHT ZONE on image-left, MIDDLE ZONE in center, LEFT ZONE on image-right). "
    "For each requested tabletop object (colored cube, cup top handle, or described item), return its tight "
    "graspable bounding box [x1, y1, x2, y2] in 0-1000 normalized coordinates. "
    "For a cup or container with a top knob/handle, box the DARK TOP HANDLE/GRASP POINT tightly rather than the wide base. "
    "Return ONLY valid JSON."
)

FREE_PLACE_SYSTEM_PROMPT = (
    "You are a precise 2D spatial grounding module for a tabletop SO-101 robot camera. "
    "The image has a 0-1000 coordinate grid (x left->right, y top->bottom) with labeled ticks every 100 units "
    "and zone headers (RIGHT ZONE on image-left, MIDDLE ZONE in center, LEFT ZONE on image-right). "
    "Read the grid directly to choose a collision-free EMPTY tabletop point [x, y] matching the placement goal, "
    "at least 80 units away from existing cubes and away from black tape borders. "
    "Return ONLY valid JSON: {\"point\": [x, y], \"reason\": \"brief explanation\"}."
)


def build_default_skill_registry(
    pick_ckpt: str | Path,
    place_ckpt: str | Path,
    device: str = "cuda",
    replan_every: int = 32,
    place_replan_every: int | None = 24,
    temporal_ensemble: bool = False,
    ensemble_m: float = 0.05,
    retract_steps: int = 14,
    enforce_reachability: bool = True,
) -> SkillRegistry:
    """Create the default 3-skill registry: `pick`, `place` (aliased to `place_in_zone`/`place_on`), `retract`."""
    shared_enc = TextEncoderCache(device=device)
    registry = SkillRegistry()
    registry.register(
        PickSkill(
            checkpoint_path=pick_ckpt,
            device=device,
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            text_encoder=shared_enc,
            enforce_reachability=enforce_reachability,
        )
    )
    registry.register(
        PlaceSkill(
            checkpoint_path=place_ckpt,
            device=device,
            replan_every=replan_every if place_replan_every is None else place_replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            text_encoder=shared_enc,
        ),
        aliases=("place_in_zone", "place_on"),
    )
    registry.register(RetractSkill(duration_steps=retract_steps))
    return registry


class EmbodiedSkillAgent:
    """Cloud VLM Agent dispatching spatially parameterized physical skills from a `SkillRegistry`."""

    def __init__(
        self,
        registry: SkillRegistry,
        vlm_client: ParateraVLMClient,
        window_k: int = 2,
        max_retries_per_step: int = 2,
        annotate_zones: bool = True,
        include_wrist: bool = True,
        free_place_mode: str = "auto",
        retract_on_retry: str = "only_when_needed",
        enable_memory: bool = True,
        enable_mid_episode_mot: bool = True,
    ) -> None:
        self.registry = registry
        self.client = vlm_client
        self.free_place_mode = free_place_mode
        self.retract_on_retry = retract_on_retry
        self.enable_memory = enable_memory
        self.enable_mid_episode_mot = enable_mid_episode_mot
        self._exec_motion_frames: list[np.ndarray] = []
        self.kf_memory = VisualKeyframeMemory()
        self.working_memory: WorkingMemory | None = None
        self._obs_step: int = 0
        self.planner = VLMPlanner(self.client, annotate_zones=annotate_zones)
        self.verifier = VLMVerifier(
            self.client, annotate_zones=annotate_zones, include_wrist=include_wrist
        )
        self.monitor = EventTriggeredMonitor(
            verifier=self.verifier,
            window_k=window_k,
            async_mode=False,
            max_retries_per_step=max_retries_per_step,
            pick_timeout_steps=100,
            place_timeout_steps=120,
        )

        self.plan: TaskPlan | None = None
        self.steps: list[SubgoalStep] = []
        self.step_idx: int = 0
        self.steps_in_current: int = 0
        self.completed_steps: list[SubgoalStep] = []
        self.skill_log: list[SkillResult] = []

        self._active_skill: PhysicalSkill | None = None
        self._active_call: SkillCall | None = None
        self._active_step_key: tuple[int, int] | None = None
        self._retracting: bool = False
        self._pending_replan_reason: str | None = None
        self._pending_failed_step: SubgoalStep | None = None
        self._cube_boxes_norm: dict[str, tuple[float, float]] = {}
        self._handoff_done: set[tuple[str, str]] = set()

    @classmethod
    def from_checkpoints(
        cls,
        pick_ckpt: str | Path,
        place_ckpt: str | Path,
        vlm_client: ParateraVLMClient,
        device: str = "cuda",
        replan_every: int = 32,
        place_replan_every: int | None = 24,
        temporal_ensemble: bool = False,
        ensemble_m: float = 0.05,
        window_k: int = 2,
        retract_steps: int = 14,
        max_retries_per_step: int = 2,
        enforce_reachability: bool = True,
        free_place_mode: str = "auto",
        retract_on_retry: str = "only_when_needed",
        enable_memory: bool = True,
        enable_mid_episode_mot: bool = True,
    ) -> EmbodiedSkillAgent:
        """Convenience constructor building the default Pick + Place + Retract registry."""
        registry = build_default_skill_registry(
            pick_ckpt=pick_ckpt,
            place_ckpt=place_ckpt,
            device=device,
            replan_every=replan_every,
            place_replan_every=place_replan_every,
            temporal_ensemble=temporal_ensemble,
            ensemble_m=ensemble_m,
            retract_steps=retract_steps,
            enforce_reachability=enforce_reachability,
        )
        return cls(
            registry=registry,
            vlm_client=vlm_client,
            window_k=window_k,
            max_retries_per_step=max_retries_per_step,
            free_place_mode=free_place_mode,
            retract_on_retry=retract_on_retry,
            enable_memory=enable_memory,
            enable_mid_episode_mot=enable_mid_episode_mot,
        )

    def reset(self, **kwargs: Any) -> None:
        self.registry.reset_all()
        self.monitor.reset_episode()
        self.plan = None
        self.steps = []
        self.step_idx = 0
        self.steps_in_current = 0
        self.completed_steps = []
        self.skill_log = []
        self._active_skill = None
        self._active_call = None
        self._active_step_key = None
        self._retracting = False
        self._pending_replan_reason = None
        self._pending_failed_step = None
        self._cube_boxes_norm = {}
        self._handoff_done = set()
        self.kf_memory.reset()
        self.working_memory = None
        self._obs_step = 0
        self._exec_motion_frames = []

    def current_step(self) -> SubgoalStep | None:
        if 0 <= self.step_idx < len(self.steps):
            return self.steps[self.step_idx]
        return None

    @staticmethod
    def _zone_x_bounds(zone: str | None) -> tuple[float, float] | None:
        z = (zone or "").lower().strip()
        if z == "right":
            return (0.02, 0.42)
        if z == "middle":
            return (0.28, 0.72)
        if z == "left":
            return (0.58, 0.98)
        return None

    @staticmethod
    def _infer_zone_from_desc(desc: str) -> str | None:
        low = desc.lower()
        for z in ("left", "right", "middle"):
            if f"{z} zone" in low or f"in {z}" in low or f"on {z}" in low:
                return z
        return None

    @staticmethod
    def _extract_bbox_fuzzy(payload: Any, key: str, single_target: bool) -> tuple[float, float] | None:
        if not isinstance(payload, dict):
            return None
        cand = payload.get(key)
        if not (isinstance(cand, list) and len(cand) == 4):
            for rk, rv in payload.items():
                if isinstance(rv, list) and len(rv) == 4:
                    rkl = str(rk).lower().strip()
                    if key in rkl or rkl in key or single_target:
                        cand = rv
                        break
        if isinstance(cand, list) and len(cand) == 4:
            x1, y1, x2, y2 = [float(v) for v in cand]
            return (
                float(np.clip((x1 + x2) / 2000.0, 0.02, 0.98)),
                float(np.clip((y1 + y2) / 2000.0, 0.02, 0.98)),
            )
        return None

    def _refine_target_local(
        self,
        front_rgb: np.ndarray,
        target_desc: str,
        coarse_xy: tuple[float, float],
        zone_hint: str | None = None,
        allow_vlm_zoom: bool = False,
    ) -> tuple[float, float]:
        """Coarse-to-fine 2D target refinement inside a local window around `coarse_xy`.

        1. For canonical colored objects (`red/green/blue/yellow`), snaps in 0.3ms (0 extra API calls)
           to the exact RGB HSV blob centroid inside a tight local ROI around `coarse_xy`.
        2. For open-vocabulary non-colored targets (e.g., cup handles) when `allow_vlm_zoom=True`,
           zooms 2.5x into a 160x160 local crop with a fine 0-1000 grid for sub-3px VLM grounding.
        """
        h, w = front_rgb.shape[:2]
        cx_px = int(round(coarse_xy[0] * w))
        cy_px = int(round(coarse_xy[1] * h))

        # 1. Fast local HSV sub-pixel polish for colored cubes/objects (pure RGB, zero privileged state)
        td_low = target_desc.lower().strip()
        matched_color = next((c for c in ("red", "green", "blue", "yellow") if td_low == c or f"{c} cube" in td_low), None)
        if matched_color is not None:
            half = 72
            x0, x1 = max(0, cx_px - half), min(w, cx_px + half)
            y0, y1 = max(0, cy_px - half), min(h, cy_px + half)
            zb = self._zone_x_bounds(zone_hint)
            if zb is not None:
                x0 = max(x0, int(zb[0] * w))
                x1 = min(x1, int(zb[1] * w))
            if (x1 - x0) >= 24 and (y1 - y0) >= 24:
                masked = np.zeros_like(front_rgb)
                masked[y0:y1, x0:x1] = front_rgb[y0:y1, x0:x1]
                c_pt = find_cube_centroid_hsv(masked, matched_color)
                if c_pt is not None:
                    return c_pt

        # 2. Fast local distance-transform polish for achromatic raised graspable handles (e.g., gray cup knobs)
        if any(kw in td_low for kw in ("cup", "handle", "knob", "lid", "gray", "grey")):
            clean = self._mask_parked_arm_corners(front_rgb)
            half_dt = 64
            x0 = max(0, cx_px - half_dt)
            x1 = min(w, cx_px + half_dt)
            y0 = max(0, cy_px - half_dt)
            y1 = min(h, cy_px + half_dt)
            zb = self._zone_x_bounds(zone_hint)
            if zb is not None:
                x0 = max(x0, int(zb[0] * w))
                x1 = min(x1, int(zb[1] * w))
            if (x1 - x0) >= 24 and (y1 - y0) >= 24:
                roi = clean[y0:y1, x0:x1]
                hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
                # Uniform compact achromatic top surface (S<38, V in [132,148]): separates raised knob from shadow/rim
                mask = ((hsv[:, :, 1] < 38) & (hsv[:, :, 2] >= 136) & (hsv[:, :, 2] <= 147)).astype(np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                if int(mask.sum()) >= 100:
                    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                    yy, xx = np.mgrid[0 : dt.shape[0], 0 : dt.shape[1]]
                    rcx, rcy = float(cx_px - x0), float(cy_px - y0)
                    prior = np.exp(-0.5 * (((xx - rcx) / 80.0) ** 2 + ((yy - rcy) / 80.0) ** 2))
                    score = dt * prior
                    py, px = np.unravel_index(int(np.argmax(score)), score.shape)
                    peak_d = float(dt[py, px])
                    if peak_d >= 5.0:
                        core = (dt >= 0.80 * peak_d) & ((xx - px) ** 2 + (yy - py) ** 2 <= (peak_d * 1.3) ** 2)
                        rx = float(np.clip((x0 + float(xx[core].mean())) / float(w), 0.02, 0.98))
                        ry = float(np.clip((y0 + float(yy[core].mean())) / float(h), 0.02, 0.98))
                        return rx, ry

        # 3. General open-vocabulary VLM zoom-in crop refinement (fallback for arbitrary non-colored objects)
        if allow_vlm_zoom:
            half = 56
            x0 = max(0, cx_px - half)
            x1 = min(w, cx_px + half)
            y0 = max(0, cy_px - half)
            y1 = min(h, cy_px + half)
            crop = front_rgb[y0:y1, x0:x1]
            if crop.shape[0] >= 40 and crop.shape[1] >= 40:
                zoom = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_CUBIC)
                user_txt = (
                    f"ZOOMED-IN view tightly centered on '{target_desc}'. "
                    f"Return the tight bounding box [x1, y1, x2, y2] (0-1000 in this zoomed image) "
                    f"around the exact graspable center/top handle of '{target_desc}' near the center of the crop "
                    f"(ignore robot arm links near image edges). "
                    f'Return ONLY valid JSON: {{"{target_desc}": [x1, y1, x2, y2]}}.'
                )
                try:
                    payload, _, _, _ = self.client.chat_vision_json(
                        system_prompt=GROUNDING_SYSTEM_PROMPT,
                        user_text=user_txt,
                        images=[("Zoomed local crop with 0-1000 fine grid:", draw_vlm_coordinate_grid(zoom))],
                        max_tokens=160,
                        temperature=0.0,
                    )
                    pt = self._extract_bbox_fuzzy(payload, target_desc.lower().strip(), single_target=True)
                    if pt is not None:
                        rx = float(np.clip((x0 + pt[0] * (x1 - x0)) / float(w), 0.02, 0.98))
                        ry = float(np.clip((y0 + pt[1] * (y1 - y0)) / float(h), 0.02, 0.98))
                        if float(np.hypot(rx - coarse_xy[0], ry - coarse_xy[1])) <= 0.075:
                            return rx, ry
                except Exception:
                    pass
        return coarse_xy

    @staticmethod
    def _mask_parked_arm_corners(front_rgb: np.ndarray) -> np.ndarray:
        """Mask only the two fixed upper-outer robot-arm hardware corners outside the tabletop workspace."""
        out = front_rgb.copy()
        h, w = out.shape[:2]
        fill = (225, 225, 225)
        cv2.rectangle(out, (0, 0), (int(0.18 * w), int(0.42 * h)), fill, -1)
        cv2.rectangle(out, (int(0.82 * w), 0), (w, int(0.42 * h)), fill, -1)
        return out

    def _ground_in_zone_crop(
        self, front_rgb: np.ndarray, target: str, zone: str
    ) -> tuple[float, float] | None:
        """Ground a target inside a zone using full-width tabletop context (arm-corner masked) to preserve
        comparative scene layout while preventing robot-arm bracket false positives."""
        zb = self._zone_x_bounds(zone)
        if zb is None:
            return None
        h, w = front_rgb.shape[:2]
        clean = self._mask_parked_arm_corners(front_rgb)
        x0, x1 = int(0.04 * w), int(0.96 * w)
        y0, y1 = int(0.28 * h), int(0.88 * h)
        band = cv2.resize(clean[y0:y1, x0:x1], (640, 420), interpolation=cv2.INTER_CUBIC)
        bh, bw = band.shape[:2]
        cv2.rectangle(band, (0, bh - 24), (int(0.34 * bw), bh), (180, 50, 50), -1)
        cv2.rectangle(band, (int(0.34 * bw), bh - 24), (int(0.66 * bw), bh), (55, 65, 81), -1)
        cv2.rectangle(band, (int(0.66 * bw), bh - 24), (bw, bh), (37, 99, 235), -1)
        cv2.putText(band, "RIGHT ZONE", (35, bh - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(band, "MIDDLE ZONE", (int(0.34 * bw) + 45, bh - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(band, "LEFT ZONE", (int(0.66 * bw) + 45, bh - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        k = target.lower().strip()
        user_txt = (
            f"Tabletop workspace view showing RIGHT ZONE (image-left), MIDDLE ZONE (center), and LEFT ZONE (image-right). "
            f"Locate '{k}' strictly inside the {zone.upper()} ZONE. "
            f"If it is a cup/container, tightly box its DARK TOP HANDLE rather than the wide base. "
            f'Return ONLY valid JSON: {{"{k}": [x1, y1, x2, y2]}} in 0-1000 coordinates of this image.'
        )
        try:
            payload, _, _, _ = self.client.chat_vision_json(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_text=user_txt,
                images=[("Tabletop workspace view (0-1000 grid):", draw_vlm_coordinate_grid(band))],
                max_tokens=180,
                temperature=0.0,
            )
            pt = self._extract_bbox_fuzzy(payload, k, single_target=True)
            if pt is not None:
                rx = float(np.clip((x0 + pt[0] * (x1 - x0)) / float(w), 0.02, 0.98))
                ry = float(np.clip((y0 + pt[1] * (y1 - y0)) / float(h), 0.02, 0.98))
                if zb[0] <= rx <= zb[1]:
                    return rx, ry
        except Exception:
            pass
        return None

    def _ground_objects_vlm(
        self,
        front_rgb: np.ndarray,
        targets: list[str],
        zone_hint: str | None = None,
        refine: bool = True,
    ) -> dict[str, tuple[float, float]]:
        """Open-vocabulary 2D visual grounding with zone-consistency guard and coarse-to-fine refinement."""
        keys = sorted({t.lower().strip() for t in targets if t})
        if not keys:
            return {}

        # Fast path: single target with explicit zone -> directly ground inside 1.8x upscaled zone crop!
        if len(keys) == 1:
            k0 = keys[0]
            zh = zone_hint or self._infer_zone_from_desc(k0)
            if zh is not None:
                # For colored cubes in a known zone, check local zone HSV first + VLM zone crop verification
                pt_z = self._ground_in_zone_crop(front_rgb, k0, zh)
                if pt_z is not None:
                    is_non_cube = not any(k0 == c or f"{c} cube" in k0 for c in ("red", "green", "blue", "yellow"))
                    if refine:
                        pt_z = self._refine_target_local(front_rgb, k0, pt_z, zone_hint=zh, allow_vlm_zoom=is_non_cube)
                    return {k0: pt_z}

        schema_str = ", ".join(f'"{k}": [x1, y1, x2, y2]' for k in keys)
        z_clause = f" Focus inside the {zone_hint.upper()} ZONE." if zone_hint else ""
        user_txt = (
            f"Locate each requested tabletop object in this image: {', '.join(keys)}.{z_clause} "
            f"If an entry is a color name (e.g., red/green/blue/yellow), box that colored cube. "
            f"If an entry describes a cup/container in a zone, box its top graspable handle tightly. "
            f"Return ONLY valid JSON with exact keys: {{{schema_str}}} in 0-1000 normalized coordinates."
        )
        payload, _, _, _ = self.client.chat_vision_json(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_text=user_txt,
            images=[("Front tabletop view with 0-1000 coordinate grid:", draw_vlm_coordinate_grid(front_rgb))],
            max_tokens=360,
            temperature=0.0,
        )
        out: dict[str, tuple[float, float]] = {}
        zb = self._zone_x_bounds(zone_hint)
        for k in keys:
            pt = self._extract_bbox_fuzzy(payload, k, single_target=(len(keys) == 1))
            # Reject cross-zone hallucinations & fall back to zone crop
            if pt is not None and zb is not None and not (zb[0] <= pt[0] <= zb[1]):
                pt = None
            if pt is None and zone_hint is not None:
                pt = self._ground_in_zone_crop(front_rgb, k, zone_hint)
            # Last-resort pure-RGB HSV fallback inside zone for colored cubes so we never return None
            if pt is None:
                mc = next((c for c in ("red", "green", "blue", "yellow") if k == c or f"{c} cube" in k), None)
                if mc is not None:
                    h, w = front_rgb.shape[:2]
                    if zb is not None:
                        masked = np.zeros_like(front_rgb)
                        masked[:, int(zb[0] * w) : int(zb[1] * w)] = front_rgb[:, int(zb[0] * w) : int(zb[1] * w)]
                        pt = find_cube_centroid_hsv(masked, mc)
                    else:
                        pt = find_cube_centroid_hsv(front_rgb, mc)
            if pt is not None:
                if refine:
                    is_non_cube = not any(k == c or f"{c} cube" in k for c in ("red", "green", "blue", "yellow"))
                    pt = self._refine_target_local(front_rgb, k, pt, zone_hint=zone_hint, allow_vlm_zoom=is_non_cube)
                out[k] = pt
        return out

    def _ground_cubes_vlm(self, front_rgb: np.ndarray, colors: list[str]) -> dict[str, tuple[float, float]]:
        """Backward-compatible alias for `_ground_objects_vlm`."""
        return self._ground_objects_vlm(front_rgb, colors)

    def _resolve_target_xy(
        self, obs: dict[str, Any], step: SubgoalStep, force_reground: bool = False
    ) -> tuple[float, float] | None:
        if step.skill == "pick":
            color = (step.object_color or "").lower().strip()
            zh = self._infer_zone_from_desc(color) or self._infer_zone_from_desc(step.subtask_prompt)
            if force_reground or color not in self._cube_boxes_norm:
                grounded = self._ground_objects_vlm(obs["images"]["front"], [color], zone_hint=zh, refine=True)
                self._cube_boxes_norm.update(grounded)
            return self._cube_boxes_norm.get(color)

        if step.skill == "place_on" and step.target_object:
            base_c = step.target_object.lower().strip()
            zh = (step.target_zone or "").lower().strip() or self._infer_zone_from_desc(step.subtask_prompt)
            grounded = self._ground_objects_vlm(obs["images"]["front"], [base_c], zone_hint=zh, refine=True)
            if base_c in grounded:
                self._cube_boxes_norm[base_c] = grounded[base_c]
            return self._cube_boxes_norm.get(base_c)

        # Check if prompt explicitly cites a remembered [x, y] coordinate or "original/starting position"
        import re as _re
        p_low = step.subtask_prompt.lower()
        m_xy = _re.search(r"\[\s*(\d{2,4})\s*,\s*(\d{2,4})\s*\]", step.subtask_prompt)
        if m_xy:
            rx, ry = float(m_xy.group(1)), float(m_xy.group(2))
            if 40.0 <= rx <= 960.0 and 180.0 <= ry <= 840.0:
                return rx / 1000.0, ry / 1000.0
        raw_inst_low = str(obs.get("prompt", "")).lower()
        is_return_to_start = any(kw in p_low for kw in ("original", "starting", "initial", "back to its")) or (
            (step.target_zone or "").lower().strip() == "middle"
            and any(kw in raw_inst_low for kw in ("original", "starting position", "starting spot", "return"))
        )
        if self.working_memory is not None and is_return_to_start:
            c_key = (step.object_color or "").lower().strip()
            init_pt = self.working_memory.initial_object_coords_1000.get(c_key)
            if init_pt and len(init_pt) == 2:
                return float(init_pt[0]) / 1000.0, float(init_pt[1]) / 1000.0

        zone = (step.target_zone or "").lower().strip()
        slot = "front" if "(front)" in p_low else ("back" if "(back)" in p_low else "center")
        canonical = ZONE_NORM_CENTERS.get((zone, slot), ZONE_NORM_CENTERS.get((zone, "center")))

        # Only invoke VLM grid free-space grounding when necessary:
        #   - mode == "always", OR
        #   - mode == "auto" and (no canonical zone, custom relational wording, retry, or canonical slot occupied)
        need_free_place = self.free_place_mode == "always"
        if self.free_place_mode == "auto":
            custom_spatial = any(
                kw in p_low for kw in ("between", "next to", "beside", "empty", "corner", "avoid", "open spot")
            )
            slot_blocked = False
            if canonical is not None:
                held_c = (step.object_color or "").lower().strip()
                for c_name, (cx, cy) in self._cube_boxes_norm.items():
                    if c_name != held_c and ((cx - canonical[0]) ** 2 + (cy - canonical[1]) ** 2) ** 0.5 < 0.075:
                        slot_blocked = True
                        break
            need_free_place = (canonical is None) or custom_spatial or slot_blocked or force_reground

        if need_free_place and self.free_place_mode != "never":
            pt = self._ground_place_point_vlm(obs["images"]["front"], step)
            if pt is not None:
                return pt

        return canonical or ZONE_NORM_CENTERS[("middle", "center")]

    def _ground_place_point_vlm(
        self, front_rgb: np.ndarray, step: SubgoalStep
    ) -> tuple[float, float] | None:
        """Ground a collision-free empty tabletop placement coordinate (nx, ny) using the 0-1000 grid."""
        grid_img = draw_vlm_coordinate_grid(front_rgb)
        zone = (step.target_zone or "middle").lower().strip()
        user_txt = (
            f"Placement subgoal: '{step.subtask_prompt}'. "
            f"Target zone: {zone.upper()} ZONE. "
            f"Choose a collision-free EMPTY tabletop point [x, y] (0-1000) inside the target region, "
            f"avoiding any existing cubes and black tape lines."
        )
        try:
            payload, _, _, _ = self.client.chat_vision_json(
                system_prompt=FREE_PLACE_SYSTEM_PROMPT,
                user_text=user_txt,
                images=[("Front tabletop view with 0-1000 coordinate grid:", grid_img)],
                max_tokens=160,
                temperature=0.0,
            )
            if isinstance(payload, dict):
                pt = payload.get("point")
                if isinstance(pt, list) and len(pt) == 2:
                    x, y = float(pt[0]), float(pt[1])
                    if 40.0 <= x <= 960.0 and 180.0 <= y <= 840.0:
                        return float(x / 1000.0), float(y / 1000.0)
        except Exception:
            pass
        return None

    def _resolved_instruction(self, obs: dict[str, Any]) -> str:
        raw = str(obs.get("prompt", ""))
        if self.working_memory is not None:
            ctx = self.working_memory.to_context_str()
            ci = self.working_memory.concrete_task_instruction.strip()
            if ci and ci != raw.strip():
                return f"Resolved Task: {ci}\nOriginal Request (preserve all counts, order & constraints): {raw}\n\n[Working Memory]\n{ctx}"
            if ctx:
                return f"{raw}\n\n[Working Memory]\n{ctx}"
        return raw

    def _ensure_plan_and_grounding(self, obs: dict[str, Any]) -> None:
        if self.plan is None:
            raw_inst = str(obs.get("prompt", ""))
            if self.enable_memory and self.working_memory is None:
                self.working_memory = extract_working_memory_vlm(self.client, self.kf_memory, raw_inst)
            instruction = self._resolved_instruction(obs)
            self.plan = self.planner.plan(obs["images"]["front"], instruction)
            self.steps = list(self.plan.steps)
            self.step_idx = 0
            all_colors = [s.object_color for s in self.steps if s.object_color]
            self._cube_boxes_norm = self._ground_cubes_vlm(obs["images"]["front"], all_colors)

    def _start_retract(self, arm: str, obs: dict[str, Any]) -> None:
        retract_skill = self.registry.get("retract")
        retract_call = SkillCall(name="retract", arm=arm)
        retract_skill.start(retract_call, obs)
        self._active_skill = retract_skill
        self._active_call = retract_call
        self._retracting = True
        self.steps_in_current = 0
        self.registry.clear_all_caches()

    def _activate_step_skill(self, obs: dict[str, Any], cur: SubgoalStep, force_reground: bool) -> bool:
        """Build `SkillCall`, check preconditions, and start the registered `PhysicalSkill`.

        Returns `True` if started cleanly, or `False` if a precondition failed (triggering replan).
        """
        # Physical precondition: never execute `place_*` with an empty gripper (closed <0.13 or wide open >0.52)
        if cur.skill != "pick" and cur.object_color:
            arm_key = "left_arm" if cur.arm == "left" else "right_arm"
            st = obs.get("state", {})
            if isinstance(st, dict) and arm_key in st:
                g_val = float(st[arm_key][5])
                if g_val < 0.13 or g_val > 0.52:
                    pick_step = SubgoalStep(
                        step_id=cur.step_id,
                        arm=cur.arm,
                        skill="pick",
                        object_color=cur.object_color,
                        subtask_prompt=f"{cur.arm} arm: pick the {cur.object_color} cube",
                    )
                    self.steps.insert(self.step_idx, pick_step)
                    self._cube_boxes_norm.pop(cur.object_color.lower().strip(), None)
                    cur = pick_step
        target_xy = self._resolve_target_xy(obs, cur, force_reground=force_reground)
        skill = self.registry.get(cur.skill)
        call = SkillCall(
            name=skill.name,
            arm=cur.arm,
            target_xy=target_xy,
            prompt=cur.subtask_prompt,
            params={
                "object_color": cur.object_color,
                "target_zone": cur.target_zone,
                "target_object": cur.target_object,
            },
        )
        ok, pre_reason = skill.check_preconditions(call, obs)
        if not ok:
            # General bimanual relay handoff: if `cur.arm` cannot reach `target_xy`, let the reachable
            # opposite arm pick & place the object into the shared middle zone first (avoids replan loops).
            if (
                cur.skill == "pick"
                and cur.object_color
                and target_xy is not None
                and "reach" in pre_reason.lower()
            ):
                other_arm = "left" if cur.arm == "right" else "right"
                handoff_key = (cur.arm, cur.object_color.lower().strip())
                other_call = SkillCall(
                    name=skill.name,
                    arm=other_arm,
                    target_xy=target_xy,
                    prompt=cur.subtask_prompt,
                    params=call.params,
                )
                other_ok, _ = skill.check_preconditions(other_call, obs)
                if other_ok and handoff_key not in self._handoff_done:
                    self._handoff_done.add(handoff_key)
                    relay_pick = SubgoalStep(
                        step_id=cur.step_id,
                        arm=other_arm,
                        skill="pick",
                        object_color=cur.object_color,
                        subtask_prompt=f"{other_arm} arm: pick the {cur.object_color} cube",
                    )
                    relay_place = SubgoalStep(
                        step_id=cur.step_id,
                        arm=other_arm,
                        skill="place_in_zone",
                        object_color=cur.object_color,
                        target_zone="middle",
                        slot=None,
                        subtask_prompt=f"{other_arm} arm: place the {cur.object_color} cube in the middle zone",
                    )
                    self.steps.insert(self.step_idx, relay_place)
                    self.steps.insert(self.step_idx, relay_pick)
                    return self._activate_step_skill(obs, relay_pick, force_reground=False)

            self.skill_log.append(
                SkillResult(
                    call=call,
                    status="precondition_failed",
                    steps_used=0,
                    trigger_event="precondition_guard",
                    verified=False,
                    failure_mode="precondition_failed",
                    reason=pre_reason,
                )
            )
            self._pending_failed_step = cur
            self._pending_replan_reason = pre_reason
            self._start_retract(cur.arm, obs)
            return False

        skill.start(call, obs)
        self._active_skill = skill
        self._active_call = call
        self._active_step_key = (self.step_idx, self.monitor.retries_on_current)
        return True

    def _run_pending_replan(self, obs: dict[str, Any]) -> None:
        failed = self._pending_failed_step
        reason = self._pending_replan_reason
        self._pending_failed_step = None
        self._pending_replan_reason = None
        if failed is not None and reason is not None:
            new_plan = self.planner.replan(
                front_rgb=obs["images"]["front"],
                instruction=self._resolved_instruction(obs),
                completed_steps=self.completed_steps,
                failed_step=failed,
                failure_reason=reason,
            )
            self.steps = list(new_plan.steps)
            self.step_idx = 0
            self.steps_in_current = 0
            self._active_step_key = None
            self._cube_boxes_norm = {}
            self.monitor.reset_subgoal(keep_retries=False)

    def _update_memory_from_mid_episode_motion(self, active_zone: str) -> bool:
        """Detect external object motion outside `active_zone` during skill execution and
        update working-memory coordinates and remaining plan steps (zero-op on static scenes)."""
        frames = self._exec_motion_frames
        self._exec_motion_frames = []
        if (
            not self.enable_memory
            or not self.enable_mid_episode_mot
            or self.working_memory is None
            or len(frames) < 6
            or not self.working_memory.initial_object_coords_1000
        ):
            return False
        if not detect_external_motion(frames, active_zone=active_zone):
            return False

        coords = dict(self.working_memory.initial_object_coords_1000)
        old_zones = {k: _coord_x_to_zone(v[0]) for k, v in coords.items()}
        tracked = track_mid_episode_motion(frames, tracked_coords_1000=coords, active_zone=active_zone)
        if not tracked:
            return False

        moved_zone_map: dict[str, str] = {}
        for k, (nx, ny) in tracked.items():
            nz = _coord_x_to_zone(nx)
            self.working_memory.initial_object_coords_1000[k] = [float(nx), float(ny)]
            oz = old_zones.get(k)
            if oz is not None and nz != oz and oz != active_zone:
                moved_zone_map[oz] = nz
                self.working_memory.event_log.append(f"[MID-MOT] {k}: {oz} -> {nz}")

        if moved_zone_map:
            for rem in self.steps[self.step_idx + 1 :]:
                rem_z = self._infer_zone_from_desc(rem.subtask_prompt) or rem.target_zone
                if rem_z in moved_zone_map:
                    new_z = moved_zone_map[rem_z]
                    if rem.target_zone == rem_z:
                        rem.target_zone = new_z
                    if rem.subtask_prompt and rem_z in rem.subtask_prompt:
                        rem.subtask_prompt = rem.subtask_prompt.replace(rem_z, new_z)
        return bool(moved_zone_map)

    def get_step_action(self, obs: dict[str, Any]) -> np.ndarray:
        """Execute one 20 Hz step of the Embodied Skill Agent."""
        home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

        # 1. If executing deterministic RetractSkill, finish retraction first
        if self._retracting and self._active_skill is not None:
            act = self._active_skill.step(obs)
            self.steps_in_current += 1
            if self._active_skill.check_local_done(obs, self.steps_in_current) is not None:
                self._retracting = False
                self._active_skill = None
                self._active_call = None
                self.steps_in_current = 0
                if self._pending_replan_reason is not None:
                    self._run_pending_replan(obs)
            return act

        if self.enable_memory and self.plan is None:
            self.kf_memory.observe(self._obs_step, obs["images"]["front"])
            if not self.kf_memory.is_scene_settled(self._obs_step, str(obs.get("prompt", ""))):
                self._obs_step += 1
                return home12
        self._obs_step += 1
        self._ensure_plan_and_grounding(obs)
        cur = self.current_step()
        if cur is None:
            return home12

        # 2. Ensure the registered skill for the current step is active (and passes preconditions)
        step_key = (self.step_idx, self.monitor.retries_on_current)
        if self._active_step_key != step_key or self._active_skill is None:
            started = self._activate_step_skill(
                obs, cur, force_reground=(self.monitor.retries_on_current > 0)
            )
            if not started:
                # Precondition failed -> immediately execute first step of retraction
                return self.get_step_action(obs)

        # 2b. Lightweight execution-time frame sampling for external-motion MOT (M6)
        if (
            self.enable_memory
            and self.enable_mid_episode_mot
            and self.working_memory is not None
            and self.working_memory.initial_object_coords_1000
            and (self.steps_in_current % 2 == 0)
        ):
            self._exec_motion_frames.append(obs["images"]["front"].copy())

        # 3. Monitor proprioceptive events and verify Tool Observation via VLM
        decision = self.monitor.observe_step(obs, cur)
        assert self._active_call is not None and self._active_skill is not None

        if decision.action == "advance":
            self.skill_log.append(
                SkillResult(
                    call=self._active_call,
                    status="ok",
                    steps_used=self.steps_in_current,
                    trigger_event=decision.trigger_event,
                    verified=True,
                    failure_mode="none",
                    reason=decision.verification.reason if decision.verification else "",
                )
            )
            self.completed_steps.append(cur)
            if cur.skill != "pick" and cur.object_color:
                self._cube_boxes_norm.pop(cur.object_color.lower().strip(), None)
            if self.working_memory is not None:
                self.working_memory.event_log.append(f"[{len(self.completed_steps)}] {cur.subtask_prompt}")
                active_zone = (self._infer_zone_from_desc(cur.subtask_prompt) or cur.target_zone or ("right" if cur.arm == "right" else "left"))
                self._update_memory_from_mid_episode_motion(active_zone)
            self.step_idx += 1
            self.steps_in_current = 0
            self._active_step_key = None
            self._active_skill = None
            self.monitor.reset_subgoal(keep_retries=False)
            self.registry.clear_all_caches()

            cur = self.current_step()
            if cur is None:
                return home12
            if not self._activate_step_skill(obs, cur, force_reground=False):
                return self.get_step_action(obs)

        elif decision.action == "retry":
            self.skill_log.append(
                SkillResult(
                    call=self._active_call,
                    status="timeout" if decision.trigger_event == "timeout" else "failed",
                    steps_used=self.steps_in_current,
                    trigger_event=decision.trigger_event,
                    verified=False,
                    failure_mode=decision.verification.failure_mode if decision.verification else "retry",
                    reason=decision.verification.reason if decision.verification else "",
                )
            )
            retract_arm = cur.arm
            if (
                cur.skill != "pick"
                and self.step_idx > 0
                and self.steps[self.step_idx - 1].skill == "pick"
                and self.steps[self.step_idx - 1].object_color == cur.object_color
            ):
                self.step_idx -= 1
                if self.completed_steps and self.completed_steps[-1] == self.steps[self.step_idx]:
                    self.completed_steps.pop()
            self._active_step_key = None
            self._active_skill = None
            self._active_call = None
            self.steps_in_current = 0
            self.monitor.reset_subgoal(keep_retries=True)
            self.registry.clear_all_caches()
            if self.retract_on_retry == "always":
                self._start_retract(retract_arm, obs)
            # In "only_when_needed" / "never", re-invoke the skill directly from the current pose!
            return self.get_step_action(obs)

        elif decision.action == "replan":
            reason = decision.verification.reason if decision.verification else "skill verification failed"
            self.skill_log.append(
                SkillResult(
                    call=self._active_call,
                    status="failed",
                    steps_used=self.steps_in_current,
                    trigger_event=decision.trigger_event,
                    verified=False,
                    failure_mode=decision.verification.failure_mode if decision.verification else "replan",
                    reason=reason,
                )
            )
            self._pending_failed_step = cur
            self._pending_replan_reason = reason
            self._active_step_key = None
            self._start_retract(cur.arm, obs)
            return self.get_step_action(obs)

        self.steps_in_current += 1
        return self._active_skill.step(obs)

    def get_action(self, obs: dict[str, Any], horizon: int = 16) -> np.ndarray:
        """Course `dummy_eval.py`-compatible block interface returning `(horizon, 12)` float32."""
        first = self.get_step_action(obs)
        if horizon <= 1 or self._retracting or self._active_skill is None:
            return np.repeat(first[None, :], max(1, horizon), axis=0).astype(np.float32)
        rest = self._active_skill.get_action(obs, horizon=horizon - 1)
        return np.concatenate([first[None, :], np.asarray(rest, dtype=np.float32)], axis=0)
