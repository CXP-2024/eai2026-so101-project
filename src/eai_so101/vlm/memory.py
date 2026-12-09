"""General Episodic Keyframe Memory with Motion-Trail Grounding & Neuro-Symbolic Object Persistence.

Holistic, task-agnostic episodic memory architecture:
  1. `VisualKeyframeMemory`: Segments the opening observation into discrete visual/motion bursts
     using dual-scale ROI patch novelty and kinematic velocity-energy minima. For every sustained
     motion segment, runs a textureless moving-blob centroid tracker with crossing-occlusion
     bridging and renders directional motion trails (`START ● ──▶ END`) onto the burst keyframe.
  2. `resolve_object_persistence`: Deterministic 2D spatial object-persistence rollout enforcing
     physical solid-object exclusivity (bijective swap/permutation conservation + unoccupied
     free-space relocation) so spurious shadow trails and mid-cross occlusions cannot create
     duplicate-slot collisions.
  3. `WorkingMemory`: Structured episodic blackboard storing VLM-extracted cue bindings, ordered
     sequences, initial/tracked 0-1000 object coordinates, and execution history.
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
    "When continuous object motion occurred during a burst, directional colored motion-trail arrows "
    "(circle = START, arrowhead = END) are overlaid directly on that EVENT frame showing the exact path "
    "each moving object took.\n"
    "Analyze ALL visual changes across the keyframes carefully:\n"
    "- Temporary colored cue pads in left/right zones that later disappear.\n"
    "- Cubes highlighted one by one with a bright white-gold halo/beacon in a specific chronological order.\n"
    "- Objects covered by identical cups and moved/swapped: follow the overlaid motion-trail arrows in each "
    "motion EVENT frame step-by-step from initial positions to deduce the exact final zone of the target object.\n"
    "- Initial 0-1000 coordinates of colored objects on the tabletop.\n"
    "Return ONLY concise, valid JSON with keys:\n"
    "{\n"
    '  "summary": "1-sentence factual summary of what changed across frames",\n'
    '  "cue_bindings": {"left_zone": [...], "right_zone": [...]},\n'
    '  "ordered_sequence": ["color1", "color2", ...],\n'
    '  "initial_object_coords_1000": {"red": [x, y], ...},\n'
    '  "final_target_zone": "left" | "middle" | "right" | "",\n'
    '  "concrete_task_instruction": "Concise self-contained instruction resolving ALL visual/memory cues into exact colors, exact order, exact counts, exact final target zone, and/or exact [x, y] coordinates."\n'
    "}"
)


@dataclass
class MotionTrail:
    start_norm: tuple[float, float]
    end_norm: tuple[float, float]
    waypoints_norm: list[tuple[float, float]] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class KeyframeRecord:
    step: int
    rgb: np.ndarray
    patch_diff: float
    motion_trails: list[MotionTrail] = field(default_factory=list)


@dataclass
class WorkingMemory:
    summary: str = ""
    cue_bindings: dict[str, list[str]] = field(default_factory=dict)
    ordered_sequence: list[str] = field(default_factory=list)
    initial_object_coords_1000: dict[str, list[int]] = field(default_factory=dict)
    tracked_object_coords_1000: dict[str, list[int]] = field(default_factory=dict)
    final_target_zone: str = ""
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
        if self.final_target_zone:
            parts.append(f"Tracked Final Target Zone: {self.final_target_zone}")
        if self.tracked_object_coords_1000:
            parts.append(f"Tracked Final Object Coordinates (0-1000): {self.tracked_object_coords_1000}")
        elif self.initial_object_coords_1000:
            parts.append(f"Initial Object Coordinates (0-1000): {self.initial_object_coords_1000}")
        if self.event_log:
            parts.append("Completed Execution History:\n" + "\n".join(f"  - {e}" for e in self.event_log[-10:]))
        return "\n".join(parts)


def _coord_x_to_zone(x_1000: float) -> str:
    if x_1000 < 350.0:
        return "right"
    if x_1000 > 650.0:
        return "left"
    return "middle"


def _dist_aniso(a: tuple[float, float], b: tuple[float, float], y_weight: float = 0.45) -> float:
    return float(np.hypot(a[0] - b[0], y_weight * (a[1] - b[1])))


def resolve_object_persistence(
    initial_coords_1000: dict[str, list[int]],
    keyframes: list[KeyframeRecord],
    match_radius: float = 175.0,
) -> dict[str, list[int]]:
    """Deterministic 2D spatial object-persistence rollout with physical solid-object exclusivity.

    Given initial object positions from t=0 and extracted motion trails for each motion segment:
      1. Identifies bijective pairwise swaps (or k-cycles) supported by either bidirectional trails
         or a full trail plus an opposite-direction occlusion-fragment trail, exchanging exact
         object slot coordinates to prevent cumulative centroid drift.
      2. Allows single-object free-space relocations ONLY when the endpoint is physically
         unoccupied by any other tracked object, rejecting spurious shadow trails that would
         otherwise create impossible duplicate-slot collisions.
    Zero task-specific assumptions: works for any number of objects, swaps, or free slides.
    """
    if not initial_coords_1000:
        return {}
    cur: dict[str, tuple[float, float]] = {
        k: (float(v[0]), float(v[1])) for k, v in initial_coords_1000.items() if len(v) == 2
    }
    objs = list(cur.keys())
    end_radius = match_radius * 1.15

    for kf in keyframes:
        if not kf.motion_trails:
            continue
        trails = [
            (
                tr.start_norm[0] * 1000.0,
                tr.start_norm[1] * 1000.0,
                tr.end_norm[0] * 1000.0,
                tr.end_norm[1] * 1000.0,
                max(0.1, float(getattr(tr, "confidence", 1.0))),
            )
            for tr in kf.motion_trails
        ]

        # 1. Score directed object-to-object trail support + opposite-direction occlusion fragments
        direct: dict[tuple[str, str], float] = {}
        partial: dict[tuple[str, str], float] = {}
        for sx, sy, ex, ey, conf in trails:
            dx = ex - sx
            for oi in objs:
                ds = _dist_aniso(cur[oi], (sx, sy))
                for oj in objs:
                    if oi == oj:
                        continue
                    de = _dist_aniso(cur[oj], (ex, ey))
                    if ds <= match_radius and de <= end_radius:
                        sc = conf * (1.0 - 0.5 * (ds / match_radius)) * (1.0 - 0.5 * (de / end_radius))
                        if sc > direct.get((oi, oj), 0.0):
                            direct[(oi, oj)] = sc
            # Opposite-direction partial trail support (bridges mid-cross occlusion on long swaps)
            if abs(dx) >= 80.0:
                for oj in objs:
                    de = _dist_aniso(cur[oj], (ex, ey))
                    if de <= end_radius:
                        for oi in objs:
                            if oi == oj:
                                continue
                            if dx * (cur[oj][0] - cur[oi][0]) > 0.0:
                                sc = 0.45 * conf * (1.0 - 0.5 * (de / end_radius))
                                if sc > partial.get((oi, oj), 0.0):
                                    partial[(oi, oj)] = sc
                for oi in objs:
                    ds = _dist_aniso(cur[oi], (sx, sy))
                    if ds <= match_radius:
                        for oj in objs:
                            if oi == oj:
                                continue
                            if dx * (cur[oj][0] - cur[oi][0]) > 0.0:
                                sc = 0.45 * conf * (1.0 - 0.5 * (ds / match_radius))
                                if sc > partial.get((oi, oj), 0.0):
                                    partial[(oi, oj)] = sc

        # 2. Match disjoint bijective swaps (mutual evidence in both directions)
        swap_cands: list[tuple[float, str, str]] = []
        for idx_a in range(len(objs)):
            for idx_b in range(idx_a + 1, len(objs)):
                oa, ob = objs[idx_a], objs[idx_b]
                fwd = direct.get((oa, ob), 0.0)
                rev = direct.get((ob, oa), 0.0)
                fwd_p = partial.get((oa, ob), 0.0)
                rev_p = partial.get((ob, oa), 0.0)
                if fwd > 0.0 and rev > 0.0:
                    swap_cands.append((2.0 * (fwd + rev), oa, ob))
                elif fwd > 0.0 and rev_p > 0.0:
                    swap_cands.append((fwd + 0.8 * rev_p, oa, ob))
                elif rev > 0.0 and fwd_p > 0.0:
                    swap_cands.append((rev + 0.8 * fwd_p, oa, ob))

        swap_cands.sort(key=lambda x: x[0], reverse=True)
        used_objs: set[str] = set()
        new_cur = dict(cur)
        for _, oa, ob in swap_cands:
            if oa in used_objs or ob in used_objs:
                continue
            new_cur[oa], new_cur[ob] = cur[ob], cur[oa]
            used_objs.add(oa)
            used_objs.add(ob)

        # 3. Allow free-space single-object relocations ONLY to physically unoccupied spots
        #    (skip if a swap already explained this burst, or if endpoint collides with another object)
        if not used_objs:
            free_cands: list[tuple[float, str, float, float]] = []
            for sx, sy, ex, ey, conf in trails:
                if abs(ex - sx) < 90.0:
                    continue
                for oi in objs:
                    # Require tighter 2D proximity to avoid matching far-away table-rim shadows
                    d2d = float(np.hypot(cur[oi][0] - sx, cur[oi][1] - sy))
                    if d2d > 185.0:
                        continue
                    occupied = any(
                        _dist_aniso(new_cur[other], (ex, ey)) <= 160.0
                        for other in objs
                        if other != oi
                    )
                    if not occupied:
                        free_cands.append((conf / max(20.0, d2d), oi, ex, ey))
            free_cands.sort(key=lambda x: x[0], reverse=True)
            for _, oi, ex, ey in free_cands:
                if oi in used_objs:
                    continue
                if any(_dist_aniso(new_cur[other], (ex, ey)) <= 160.0 for other in objs if other != oi):
                    continue
                new_cur[oi] = (ex, ey)
                used_objs.add(oi)

        cur = new_cur

    return {k: [int(round(x)), int(round(y))] for k, (x, y) in cur.items()}


def _extract_motion_trails(frames_rgb: list[np.ndarray], min_disp_px: float = 55.0) -> list[MotionTrail]:
    """General moving-object blob centroid tracker over a motion segment (works on textureless objects).

    Uses centered temporal differencing inside the tabletop ROI, connected-component blob detection,
    velocity-predicted nearest-neighbor association with crossing-occlusion bridging, directional
    straightness filtering, and duplicate-trail suppression.
    """
    if len(frames_rgb) < 6:
        return []
    idxs = np.linspace(0, len(frames_rgb) - 1, min(14, len(frames_rgb))).round().astype(int)
    seq = [frames_rgb[i] for i in idxs]
    h, w = seq[0].shape[:2]
    y0, y1, x0, x1 = int(0.18 * h), int(0.86 * h), int(0.04 * w), int(0.96 * w)
    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (7, 7), 1.5) for f in seq]

    per_frame_blobs: list[list[tuple[float, float, int]]] = []
    kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    for k in range(1, len(grays) - 1):
        diff = cv2.absdiff(grays[k + 1], grays[k - 1])
        mask = np.zeros((h, w), dtype=np.uint8)
        roi = (diff[y0:y1, x0:x1] > 14).astype(np.uint8) * 255
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kern_open)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kern_close)
        mask[y0:y1, x0:x1] = roi
        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = []
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= 600:
                blobs.append((float(centroids[lbl][0]), float(centroids[lbl][1]), area))
        blobs.sort(key=lambda b: b[2], reverse=True)
        per_frame_blobs.append(blobs[:4])

    if not per_frame_blobs:
        return []

    tracks: list[list[tuple[int, float, float, int]]] = []
    for t_idx, blobs in enumerate(per_frame_blobs):
        used_b: set[int] = set()
        cand_pairs: list[tuple[float, int, int]] = []
        for tr_i, tr in enumerate(tracks):
            dt = t_idx - tr[-1][0]
            if dt > 3:
                continue
            if len(tr) >= 2:
                step_dt = max(1, tr[-1][0] - tr[-2][0])
                vx = (tr[-1][1] - tr[-2][1]) / step_dt
                vy = (tr[-1][2] - tr[-2][2]) / step_dt
                px = tr[-1][1] + vx * dt
                py = tr[-1][2] + vy * dt
            else:
                px, py = tr[-1][1], tr[-1][2]
            for b_i, (bx, by, _) in enumerate(blobs):
                d = float(np.hypot(bx - px, by - py))
                if d < 120.0 * max(1.0, 0.7 * dt):
                    cand_pairs.append((d, tr_i, b_i))
        cand_pairs.sort(key=lambda x: x[0])
        used_t: set[int] = set()
        for _, tr_i, b_i in cand_pairs:
            if tr_i in used_t or b_i in used_b:
                continue
            tracks[tr_i].append((t_idx, blobs[b_i][0], blobs[b_i][1], blobs[b_i][2]))
            used_t.add(tr_i)
            used_b.add(b_i)
        for b_i, (bx, by, area) in enumerate(blobs):
            if b_i not in used_b:
                tracks.append([(t_idx, bx, by, area)])

    min_len = max(4, len(per_frame_blobs) // 2)
    raw_trails: list[MotionTrail] = []
    for tr in tracks:
        if len(tr) < min_len:
            continue
        dx = abs(tr[-1][1] - tr[0][1])
        dy = abs(tr[-1][2] - tr[0][2])
        disp = float(np.hypot(dx, dy))
        if disp < min_disp_px:
            continue
        # Ignore purely vertical in-place cover/appearance motion (tiny horizontal shift)
        if dx / w < 0.08 and dy / h < 0.28:
            continue
        path_len = sum(
            float(np.hypot(p1[1] - p0[1], p1[2] - p0[2]))
            for p0, p1 in zip(tr[:-1], tr[1:])
        )
        if path_len > 1e-3 and (disp / path_len) < 0.40:
            continue
        mean_area = float(np.mean([p[3] for p in tr]))
        coverage = float(len(tr)) / max(1.0, float(len(per_frame_blobs)))
        conf = (mean_area / 1000.0) * coverage
        wps = [(p[1] / w, p[2] / h) for p in tr]
        raw_trails.append(MotionTrail(start_norm=wps[0], end_norm=wps[-1], waypoints_norm=wps, confidence=conf))

    # Suppress duplicate same-direction trails (e.g. cup body + top/shadow) keeping strongest confidence
    raw_trails.sort(key=lambda t: t.confidence, reverse=True)
    trails: list[MotionTrail] = []
    for tr in raw_trails:
        dup = any(
            abs(tr.start_norm[0] - k.start_norm[0]) < 0.13 and abs(tr.end_norm[0] - k.end_norm[0]) < 0.13
            for k in trails
        )
        if not dup:
            trails.append(tr)
    return trails


class VisualKeyframeMemory:
    """Task-agnostic Motion-Burst & Motion-Trail Episodic Keyframe Buffer."""

    def __init__(
        self,
        patch_diff_thresh: float = 15.0,
        motion_thresh: float = 1.9,
        settle_steps: int = 20,
        max_keyframes: int = 8,
        max_observe_steps: int = 155,
    ) -> None:
        self.patch_diff_thresh = patch_diff_thresh
        self.motion_thresh = motion_thresh
        self.settle_steps = settle_steps
        self.max_keyframes = max_keyframes
        self.max_observe_steps = max_observe_steps
        self.reset()

    def reset(self) -> None:
        self.keyframes: list[KeyframeRecord] = []
        self._last_kf_roi: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._prev_rgb: np.ndarray | None = None
        self._last_change_step: int = -1
        self._in_burst: bool = False
        self._burst_start: int = -1
        self._burst_pre_rgb: np.ndarray | None = None
        self._burst_frames: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
        self._still_streak: int = 0
        self._saw_any_motion: bool = False
        self._step_count: int = 0

    @staticmethod
    def _extract_roi(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        roi = rgb[int(0.18 * h) : int(0.86 * h), int(0.04 * w) : int(0.96 * w)]
        small = cv2.resize(roi, (160, 112), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (3, 3), 0.8).astype(np.float32)

    @staticmethod
    def _max_patch_diff(a: np.ndarray, b: np.ndarray) -> float:
        diff = np.abs(a - b).mean(axis=-1)
        patches = diff.reshape(7, 16, 10, 16).mean(axis=(1, 3))
        return float(patches.max())

    @staticmethod
    def _segment_burst_by_velocity_minima(
        frames: list[tuple[int, np.ndarray, np.ndarray, float, float]],
        min_seg_len: int = 16,
    ) -> list[list[tuple[int, np.ndarray, np.ndarray, float, float]]]:
        """General kinematic segmentation: split a long continuous motion burst at velocity-energy minima."""
        n = len(frames)
        if n < 32:
            return [frames]
        energies = np.array([f[4] for f in frames], dtype=np.float32)
        kernel = np.ones(5, dtype=np.float32) / 5.0
        smooth = np.convolve(energies, kernel, mode="same")

        candidates: list[tuple[int, float]] = []
        for i in range(12, n - 12):
            win = smooth[max(0, i - 6) : min(n, i + 7)]
            if smooth[i] <= float(win.min()) + 1e-5:
                left_peak = float(smooth[max(0, i - 20) : i].max())
                right_peak = float(smooth[i + 1 : min(n, i + 21)].max())
                if smooth[i] < 0.65 * min(left_peak, right_peak):
                    candidates.append((i, float(smooth[i])))

        # Deduplicate close minima, keeping the deepest dip within min_seg_len
        splits: list[int] = []
        for idx, val in candidates:
            if not splits or (idx - splits[-1]) >= min_seg_len:
                splits.append(idx)
            elif val < float(smooth[splits[-1]]):
                splits[-1] = idx

        if not splits:
            return [frames]

        bounds = [0] + splits + [n]
        return [frames[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if (b - a) >= 4]

    def _commit_burst(self, settled_step: int, settled_rgb: np.ndarray, settled_roi: np.ndarray) -> bool:
        added = False
        if not self._burst_frames:
            return False

        segments = self._segment_burst_by_velocity_minima(self._burst_frames)
        multi_seg = len(segments) > 1

        for seg_idx, seg in enumerate(segments):
            seg_len = seg[-1][0] - seg[0][0] + 1
            if seg_len >= 10:
                if not multi_seg and self._burst_pre_rgb is not None:
                    flow_seq = [self._burst_pre_rgb] + [f[1] for f in seg] + [settled_rgb]
                else:
                    end_rgb = settled_rgb if seg_idx == len(segments) - 1 else segments[seg_idx + 1][0][1]
                    flow_seq = [f[1] for f in seg] + [end_rgb]
                trails = _extract_motion_trails(flow_seq)
                mid_rec = seg[len(seg) // 2]
                if trails or mid_rec[3] >= self.patch_diff_thresh:
                    self.keyframes.append(
                        KeyframeRecord(step=mid_rec[0], rgb=mid_rec[1].copy(), patch_diff=mid_rec[3], motion_trails=trails)
                    )
                    self._last_kf_roi = mid_rec[2]
                    added = True

        # Store crisp settled post-burst frame if visually distinct from last keyframe
        kf_diff = self._max_patch_diff(settled_roi, self._last_kf_roi) if self._last_kf_roi is not None else 99.0
        if kf_diff >= self.patch_diff_thresh * 0.75:
            self.keyframes.append(KeyframeRecord(step=settled_step, rgb=settled_rgb.copy(), patch_diff=kf_diff))
            self._last_kf_roi = settled_roi
            added = True

        self._burst_frames = []
        self._burst_pre_rgb = None
        return added

    def observe(self, step: int, front_rgb: np.ndarray) -> bool:
        self._step_count = step
        roi = self._extract_roi(front_rgb)

        if self._last_kf_roi is None:
            self.keyframes.append(KeyframeRecord(step=step, rgb=front_rgb.copy(), patch_diff=0.0))
            self._last_kf_roi = roi
            self._prev_roi = roi
            self._prev_rgb = front_rgb.copy()
            self._last_change_step = step
            return True

        step_diff = self._max_patch_diff(roi, self._prev_roi) if self._prev_roi is not None else 0.0
        kf_diff = self._max_patch_diff(roi, self._last_kf_roi)

        if step_diff >= self.motion_thresh:
            self._saw_any_motion = True
            self._last_change_step = step
            self._still_streak = 0
            if not self._in_burst:
                self._in_burst = True
                self._burst_start = step
                self._burst_pre_rgb = self._prev_rgb.copy() if self._prev_rgb is not None else front_rgb.copy()
                self._burst_frames = []
            self._burst_frames.append((step, front_rgb.copy(), roi, kf_diff, step_diff))
            self._prev_roi = roi
            self._prev_rgb = front_rgb.copy()
            return False

        self._prev_roi = roi
        self._prev_rgb = front_rgb.copy()
        self._still_streak += 1
        if self._in_burst and self._still_streak >= 4:
            self._in_burst = False
            return self._commit_burst(step, front_rgb, roi)
        return False

    def is_scene_settled(self, current_step: int, instruction: str) -> bool:
        """Perception-driven settling: probes initial steps; waits until observed motion/cues settle."""
        low = instruction.lower()
        expects_delayed_cue = any(
            kw in low for kw in ("observe", "watch", "cue", "highlight", "flash", "start of the episode", "disappear", "shuffle", "swap")
        )
        if not self._saw_any_motion and not expects_delayed_cue:
            # Fast 4-step perception probe (~0.2s) in case an unannounced visual change starts immediately
            return current_step >= 4
        if current_step >= self.max_observe_steps:
            # Guarantee bounded observation even under continuous rendering noise
            if self._in_burst and self._prev_rgb is not None and self._prev_roi is not None:
                self._in_burst = False
                self._commit_burst(current_step, self._prev_rgb, self._prev_roi)
            return True
        min_wait = 32 if expects_delayed_cue else 12
        return (current_step >= min_wait) and ((current_step - self._last_change_step) >= self.settle_steps)

    def select_keyframes(self) -> list[KeyframeRecord]:
        kfs = self.keyframes
        if len(kfs) <= self.max_keyframes:
            return list(kfs)
        idxs = np.linspace(0, len(kfs) - 1, self.max_keyframes).round().astype(int).tolist()
        seen: list[int] = []
        for i in idxs:
            if i not in seen:
                seen.append(i)
        return [kfs[i] for i in seen]

    def render_annotated_keyframes(self) -> list[tuple[str, np.ndarray]]:
        """Stamp chronological EVENT badges, 0-1000 grid, and optical-flow motion trails."""
        trail_colors = [(0, 255, 128), (255, 140, 0), (255, 60, 200), (0, 220, 255)]
        out: list[tuple[str, np.ndarray]] = []
        for idx, kf in enumerate(self.select_keyframes()):
            img = draw_vlm_coordinate_grid(kf.rgb)
            h, w = img.shape[:2]
            trail_desc = []
            for t_i, tr in enumerate(kf.motion_trails):
                col = trail_colors[t_i % len(trail_colors)]
                pts = [(int(round(x * w)), int(round(y * h))) for x, y in tr.waypoints_norm]
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    cv2.line(img, p0, p1, col, 3, cv2.LINE_AA)
                if len(pts) >= 2:
                    cv2.circle(img, pts[0], 6, col, -1, lineType=cv2.LINE_AA)
                    cv2.arrowedLine(img, pts[-2], pts[-1], col, 3, tipLength=0.35, line_type=cv2.LINE_AA)
                sx, sy = int(round(tr.start_norm[0] * 1000)), int(round(tr.start_norm[1] * 1000))
                ex, ey = int(round(tr.end_norm[0] * 1000)), int(round(tr.end_norm[1] * 1000))
                trail_desc.append(f"({sx},{sy})->({ex},{ey})")

            badge = f"EVENT #{idx + 1} (t={kf.step})"
            cv2.rectangle(img, (8, 28), (225, 56), (0, 0, 0), -1)
            cv2.putText(img, badge, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
            label = f"{badge} [motion trails: {', '.join(trail_desc)}]:" if trail_desc else f"{badge}:"
            out.append((label, img))
        return out


def extract_working_memory_vlm(
    client: ParateraVLMClient,
    kf_memory: VisualKeyframeMemory,
    instruction: str,
) -> WorkingMemory:
    """Single general VLM call converting chronological keyframes + motion trails into WorkingMemory."""
    images = kf_memory.render_annotated_keyframes()
    user_txt = (
        f"Original Task Instruction: {instruction}\n"
        f"Captured episodic keyframes: {len(images)} (strict chronological order EVENT #1 .. EVENT #{len(images)}).\n"
        f"If motion-trail arrows are overlaid on an EVENT frame (and listed in its caption as (x_start,y_start)->(x_end,y_end)), "
        f"use those exact start->end displacements to track every moving object accurately across bursts.\n"
        f"Remember: RIGHT ZONE = image-left (x < 350), MIDDLE ZONE = center (350 <= x <= 650), LEFT ZONE = image-right (x > 650).\n"
        f"Always fill `initial_object_coords_1000` from EVENT #1 (t=0) accurately, along with `final_target_zone`, "
        f"`ordered_sequence`, `cue_bindings`, and a concise `concrete_task_instruction`."
    )
    payload, _, _, _ = client.chat_vision_json(
        system_prompt=MEMORY_EXTRACT_SYSTEM_PROMPT,
        user_text=user_txt,
        images=images,
        max_tokens=1024,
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
        ftz = payload.get("final_target_zone")
        if isinstance(ftz, str):
            wm.final_target_zone = ftz.lower().strip()
        ci = payload.get("concrete_task_instruction")
        # Preserve exact original instruction verbatim when no temporal cues/motion occurred (static t=0 scene)
        if isinstance(ci, str) and ci.strip() and len(kf_memory.keyframes) > 1:
            wm.concrete_task_instruction = ci.strip()

    # Deterministic Neuro-Symbolic Spatial Object Persistence:
    # Roll forward t=0 semantic object coordinates across all extracted tabletop motion trails.
    if wm.initial_object_coords_1000 and any(kf.motion_trails for kf in kf_memory.keyframes):
        tracked = resolve_object_persistence(wm.initial_object_coords_1000, kf_memory.keyframes)
        moved = {
            k: v
            for k, v in tracked.items()
            if k in wm.initial_object_coords_1000
            and np.hypot(v[0] - wm.initial_object_coords_1000[k][0], v[1] - wm.initial_object_coords_1000[k][1]) >= 100.0
        }
        if moved:
            wm.tracked_object_coords_1000 = tracked
            inst_low = instruction.lower()
            zone_map = {k: _coord_x_to_zone(v[0]) for k, v in tracked.items()}
            # If the instruction explicitly names one of the tracked objects, ground its verified final zone!
            import re as _re
            mentioned = [k for k in tracked if _re.search(rf"\b{_re.escape(k)}\b", inst_low)]
            if len(mentioned) == 1:
                t_obj = mentioned[0]
                t_zone = zone_map[t_obj]
                wm.final_target_zone = t_zone
                pos_summary = ", ".join(f"{k}->{z.upper()} ZONE" for k, z in zone_map.items())
                arm_hint = "left" if t_zone == "left" else "right"
                wm.concrete_task_instruction = (
                    f"VERIFIED TARGET LOCATION: '{t_obj}' is now in the {t_zone.upper()} ZONE "
                    f"(tracked map: {pos_summary}). Use the {arm_hint} arm to lift the target object in the {t_zone} zone. "
                    f"(Original request: {instruction})"
                )
    return wm
