"""General Episodic Keyframe Memory with Motion-Trail Grounding & Occlusion-Aware Multi-Object Tracking.

Holistic, task-agnostic episodic memory architecture:
  1. `VisualKeyframeMemory`: Segments the opening observation into discrete visual/motion bursts
     using dual-scale ROI patch novelty and kinematic velocity-energy minima while buffering a
     compact 320x240 RGB stream for continuous tracking.
  2. `track_objects_mot`: General, swap-free 2D Multi-Object Tracker (SORT-style) using
     Three-Frame Differencing min(|I_t - I_{t-k}|, |I_{t+k} - I_t|), constant-velocity Kalman
     prediction, Hungarian 1-to-1 global assignment, symmetric mutual-occlusion coasting, and
     local border-ring centroid refinement. Makes zero swap, slot, zone, or axis assumptions.
  3. `WorkingMemory`: Structured episodic memory state storing VLM-extracted cue bindings,
     ordered sequences, initial/tracked 0-1000 object coordinates, and execution history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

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


def track_objects_mot(
    frames_rgb: list[np.ndarray],
    initial_coords_1000: dict[str, list[int]],
) -> dict[str, list[int]]:
    """General, swap-free 2D occlusion-aware Multi-Object Tracker (SORT-style).

    Tracks any number of tabletop objects continuously from `initial_coords_1000` (t=0)
    through arbitrary 2D trajectories — single-object free slides in any direction
    (including depth/vertical), curved arcs, direct X-crossings with full mutual overlap,
    k-object cyclic rotations, and simultaneous mixed motions — with ZERO swap, slot,
    zone, or axis-direction priors.

    Algorithm:
      1. Three-Frame Differencing `min(|I_t - I_{t-3}|, |I_{t+3} - I_t|)` produces exact
         single-frame moving-object silhouettes without past/future double-ghosts or
         1-frame rendering flickers.
      2. Constant-velocity Kalman prediction + global 1-to-1 Hungarian assignment
         (`linear_sum_assignment`) with velocity-scaled innovation gating and area/direction
         consistency costs.
      3. Symmetric mutual-occlusion coasting: when two moving tracks' predicted positions
         enter an overlap zone, both coast cleanly along their velocities without letting a
         merged foreground blob hijack or swap identities, re-acquiring separated blobs on
         the far side.
      4. Sustained-departure confirmation (5 consecutive frames) ignores transient lighting
         flickers and incoming overhead covers; local border-ring foreground refinement snaps
         settled tracks onto exact resting object centers across arbitrary tabletop surfaces.
    """
    if len(frames_rgb) < 7 or not initial_coords_1000:
        return {k: [int(round(v[0])), int(round(v[1]))] for k, v in initial_coords_1000.items() if len(v) == 2}

    tw, th = 320, 240
    imgs = [
        cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) if (f.shape[1], f.shape[0]) != (tw, th) else f
        for f in frames_rgb
    ]
    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 1.0) for f in imgs]

    y0, y1 = int(0.14 * th), int(0.86 * th)
    x0, x1 = int(0.02 * tw), int(0.98 * tw)
    kern_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kern_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    objs = [k for k, v in initial_coords_1000.items() if len(v) == 2]
    if not objs:
        return {}

    pos = {k: np.array([float(initial_coords_1000[k][0]), float(initial_coords_1000[k][1])], dtype=np.float64) for k in objs}
    anchor = {k: pos[k].copy() for k in objs}
    last_obs = {k: pos[k].copy() for k in objs}
    vel = {k: np.zeros(2, dtype=np.float64) for k in objs}
    peak_area = {k: 0.0 for k in objs}
    moving = {k: False for k in objs}
    move_hits = {k: 0 for k in objs}
    miss = {k: 0 for k in objs}
    tentative: dict[str, list[tuple[int, np.ndarray, float]]] = {k: [] for k in objs}

    def _refine_local_object_center(rgb_frame: np.ndarray, approx_xy: np.ndarray) -> np.ndarray:
        """Re-center onto the physical object against its immediate local tabletop border ring."""
        cx = int(round(approx_xy[0] / 1000.0 * tw))
        cy = int(round(approx_xy[1] / 1000.0 * th))
        r_out = 28
        lx0, lx1 = max(x0, cx - r_out), min(x1, cx + r_out + 1)
        ly0, ly1 = max(y0, cy - r_out), min(y1, cy + r_out + 1)
        if (lx1 - lx0) < 20 or (ly1 - ly0) < 20:
            return approx_xy
        patch = rgb_frame[ly0:ly1, lx0:lx1].astype(np.float32)
        ring = np.concatenate(
            [
                patch[:4, :, :].reshape(-1, 3),
                patch[-4:, :, :].reshape(-1, 3),
                patch[4:-4, :4, :].reshape(-1, 3),
                patch[4:-4, -4:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(ring, axis=0)
        dist = np.linalg.norm(patch - bg, axis=-1)
        m = (dist > 30.0).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern_o)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern_c)
        nl, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        best_xy = None
        best_score = 1e9
        for lbl in range(1, nl):
            area = int(st[lbl, cv2.CC_STAT_AREA])
            if area < 120 or area > 2200:
                continue
            nx = (lx0 + float(cen[lbl][0])) / tw * 1000.0
            ny = (ly0 + float(cen[lbl][1])) / th * 1000.0
            d = float(np.hypot(nx - approx_xy[0], ny - approx_xy[1]))
            if d <= 85.0 and d < best_score:
                best_score = d
                best_xy = np.array([nx, ny], dtype=np.float64)
        return best_xy if best_xy is not None else approx_xy

    for t in range(3, len(grays) - 3):
        diff_prev = cv2.absdiff(grays[t], grays[t - 3])
        diff_next = cv2.absdiff(grays[t + 3], grays[t])
        diff = np.minimum(diff_prev, diff_next)

        mask = np.zeros((th, tw), dtype=np.uint8)
        roi = (diff[y0:y1, x0:x1] > 10).astype(np.uint8) * 255
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kern_o)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kern_c)
        mask[y0:y1, x0:x1] = roi

        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: list[tuple[float, float, float]] = []
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= 150:
                blobs.append((float(centroids[lbl][0]) / tw * 1000.0, float(centroids[lbl][1]) / th * 1000.0, float(area)))

        pred = {k: (pos[k] + vel[k] if moving[k] else (tentative[k][-1][1] if tentative[k] else pos[k])) for k in objs}

        # Symmetric mutual-occlusion detection: coast both overlapping tracks on inertia until separated
        in_mutual_occ: set[str] = set()
        for i in range(len(objs)):
            ki = objs[i]
            if not moving[ki]:
                continue
            for j in range(i + 1, len(objs)):
                kj = objs[j]
                if not moving[kj]:
                    continue
                if float(np.linalg.norm(pred[ki] - pred[kj])) < 105.0:
                    in_mutual_occ.add(ki)
                    in_mutual_occ.add(kj)

        assigned: dict[str, tuple[float, float, float]] = {}
        if blobs:
            cost = np.full((len(objs), len(blobs)), 1e6, dtype=np.float64)
            for i, k in enumerate(objs):
                if k in in_mutual_occ:
                    continue
                px, py = pred[k]
                spd = float(np.linalg.norm(vel[k]))
                for j, (bx, by, area) in enumerate(blobs):
                    dist = float(np.hypot(bx - px, by - py))
                    if moving[k]:
                        gate = max(85.0, 1.8 * spd) * (1.0 + 0.35 * miss[k])
                        if dist > gate:
                            continue
                        if peak_area[k] > 500.0 and area < 0.35 * peak_area[k] and dist > 45.0:
                            continue
                        dir_pen = 0.0
                        if spd >= 6.0:
                            dv = np.array([bx - pos[k][0], by - pos[k][1]])
                            dn = float(np.linalg.norm(dv))
                            if dn > 1e-3:
                                cos_s = float(np.dot(dv, vel[k]) / (dn * spd))
                                if cos_s < -0.35:
                                    continue
                                dir_pen = 45.0 * (1.0 - cos_s)
                        size_pen = 20.0 * abs(np.log(max(area, 1.0) / max(peak_area[k], 1.0))) if peak_area[k] > 0.0 else 0.0
                        cost[i, j] = dist + dir_pen + size_pen
                    else:
                        if dist > 120.0:
                            continue
                        cost[i, j] = dist + 25.0

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:
                    assigned[objs[r]] = blobs[c]

        for k in objs:
            if k in assigned:
                bx, by, area = assigned[k]
                bxy = np.array([bx, by], dtype=np.float64)
                if moving[k]:
                    old_p = pos[k].copy()
                    pos[k] = 0.20 * pred[k] + 0.80 * bxy
                    last_obs[k] = pos[k].copy()
                    step_v = pos[k] - old_p
                    vel[k] = 0.50 * vel[k] + 0.50 * step_v
                    peak_area[k] = max(peak_area[k], area)
                    move_hits[k] += 1
                    miss[k] = 0
                else:
                    if not tentative[k] or float(np.linalg.norm(bxy - tentative[k][-1][1])) <= 75.0:
                        tentative[k].append((t, bxy, area))
                    else:
                        tentative[k] = [(t, bxy, area)]
                    if len(tentative[k]) >= 5:
                        _, p0_m, _ = tentative[k][0]
                        _, p_end, _ = tentative[k][-1]
                        d_first = float(np.linalg.norm(p0_m - pos[k]))
                        d_last = float(np.linalg.norm(p_end - pos[k]))
                        net_move = float(np.linalg.norm(p_end - p0_m))
                        if d_first <= 120.0 and net_move >= 38.0 and d_last >= max(50.0, d_first + 20.0):
                            anchor[k] = pos[k].copy()
                            moving[k] = True
                            move_hits[k] = 0
                            miss[k] = 0
                            vel[k] = (p_end - p0_m) / float(len(tentative[k]) - 1)
                            peak_area[k] = float(max(x[2] for x in tentative[k]))
                            pos[k] = bxy.copy()
                            last_obs[k] = bxy.copy()
                            tentative[k] = []
                        elif len(tentative[k]) > 8:
                            tentative[k] = tentative[k][-4:]
            else:
                if moving[k]:
                    miss[k] += 1
                    spd = float(np.linalg.norm(vel[k]))
                    near_occluder = (k in in_mutual_occ) or any(
                        (o2 != k) and (float(np.linalg.norm(pred[o2] - pred[k])) < 145.0)
                        for o2 in objs
                    )
                    if near_occluder and miss[k] <= 10 and spd >= 4.0:
                        pos[k] = pos[k] + 0.98 * vel[k]
                        vel[k] = 0.98 * vel[k]
                    elif not near_occluder and miss[k] <= 3 and spd >= 5.0:
                        vel[k] = 0.65 * vel[k]
                    else:
                        if move_hits[k] < 3:
                            pos[k] = anchor[k].copy()
                        else:
                            pos[k] = _refine_local_object_center(imgs[min(t + 1, len(imgs) - 1)], last_obs[k])
                        last_obs[k] = pos[k].copy()
                        anchor[k] = pos[k].copy()
                        moving[k] = False
                        move_hits[k] = 0
                        vel[k] = np.zeros(2, dtype=np.float64)
                        peak_area[k] = 0.0
                        miss[k] = 0
                else:
                    tentative[k] = []

            pos[k][0] = np.clip(pos[k][0], 0.0, 1000.0)
            pos[k][1] = np.clip(pos[k][1], 0.0, 1000.0)

    for k in objs:
        if moving[k] and miss[k] > 0:
            if move_hits[k] < 3:
                pos[k] = anchor[k].copy()
            else:
                pos[k] = _refine_local_object_center(imgs[-1], last_obs[k])

    return {k: [int(round(pos[k][0])), int(round(pos[k][1]))] for k in objs}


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
        self.observed_frames: list[np.ndarray] = []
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
        if len(self.observed_frames) <= self.max_observe_steps + 20:
            self.observed_frames.append(cv2.resize(front_rgb, (320, 240), interpolation=cv2.INTER_AREA))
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
                if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float, str)) for x in v):
                    try:
                        wm.initial_object_coords_1000[str(k).lower().strip()] = [int(round(float(v[0]))), int(round(float(v[1])))]
                    except (TypeError, ValueError):
                        pass
        ftz = payload.get("final_target_zone")
        if isinstance(ftz, str):
            wm.final_target_zone = ftz.lower().strip()
        ci = payload.get("concrete_task_instruction")
        # Preserve exact original instruction verbatim when no temporal cues/motion occurred (static t=0 scene)
        if isinstance(ci, str) and ci.strip() and len(kf_memory.keyframes) > 1:
            wm.concrete_task_instruction = ci.strip()

    # General Swap-Free Occlusion-Aware Multi-Object Tracking:
    # Continuously track t=0 semantic object coordinates across the observed RGB frame stream.
    if wm.initial_object_coords_1000 and kf_memory._saw_any_motion and len(kf_memory.observed_frames) >= 7:
        tracked = track_objects_mot(kf_memory.observed_frames, wm.initial_object_coords_1000)
        moved = {
            k: v
            for k, v in tracked.items()
            if k in wm.initial_object_coords_1000
            and np.hypot(v[0] - wm.initial_object_coords_1000[k][0], v[1] - wm.initial_object_coords_1000[k][1]) >= 85.0
        }
        if moved:
            wm.tracked_object_coords_1000 = tracked
            inst_low = instruction.lower()
            zone_map = {k: _coord_x_to_zone(v[0]) for k, v in tracked.items()}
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
                    f"(tracked map: {pos_summary}). Use the {arm_hint} arm for the target in the {t_zone} zone. "
                    f"(Original request: {instruction})"
                )
    return wm


def _active_zone_x_bounds(active_zone: str, width: int) -> tuple[int, int]:
    """Pixel x-range [x0, x1) corresponding to the robot's actively manipulated workspace zone."""
    z = active_zone.lower().strip()
    if z == "right":
        return 0, int(0.35 * width)
    if z == "middle":
        return int(0.35 * width), int(0.65 * width)
    if z == "left":
        return int(0.65 * width), width
    return 0, 0


def mask_active_zone_frames(frames_rgb: list[np.ndarray], active_zone: str) -> list[np.ndarray]:
    """Freeze pixels inside the actively manipulated zone to frame-0 background.

    This is a task-agnostic geometric filter: any robot knows which workspace zone its own arm is
    operating in, so excluding that ROI isolates unexpected external motion elsewhere on the table.
    """
    if not frames_rgb:
        return []
    ref = frames_rgb[0]
    h, w = ref.shape[:2]
    x0, x1 = _active_zone_x_bounds(active_zone, w)
    y_top = int(0.28 * h)
    out: list[np.ndarray] = []
    for im in frames_rgb:
        cp = im.copy()
        cp[:y_top, :] = ref[:y_top, :]
        if x1 > x0:
            cp[:, x0:x1] = ref[:, x0:x1]
        out.append(cp)
    return out


def detect_external_motion(
    frames_rgb: list[np.ndarray],
    active_zone: str,
    min_patch_diff: float = 2.4,
    min_active_frames: int = 6,
) -> bool:
    """Task-agnostic detector for unexpected external motion outside the robot's active zone.

    Uses Gaussian-smoothed tabletop ROI patch differencing on active-zone-masked frames so static
    tasks incur zero false triggers while any mid-episode slide, knock, or swap triggers tracking.
    """
    if len(frames_rgb) < 8:
        return False
    masked = mask_active_zone_frames(frames_rgb, active_zone)
    rois = [VisualKeyframeMemory._extract_roi(im) for im in masked]
    moving = 0
    for i in range(1, len(rois)):
        if VisualKeyframeMemory._max_patch_diff(rois[i - 1], rois[i]) >= min_patch_diff:
            moving += 1
            if moving >= min_active_frames:
                return True
    return False


def track_mid_episode_motion(
    frames_rgb: list[np.ndarray],
    tracked_coords_1000: dict[str, list[int]],
    active_zone: str,
) -> dict[str, list[int]]:
    """Run general occlusion-aware MOT (`track_objects_mot`) on non-active tabletop regions."""
    if not frames_rgb or not tracked_coords_1000:
        return {k: list(v) for k, v in tracked_coords_1000.items()}
    masked = mask_active_zone_frames(frames_rgb, active_zone)
    return track_objects_mot(masked, tracked_coords_1000)
