"""Visual-prompting reticle utilities for VLM-grounded ACT execution.

Draws a high-contrast magenta target reticle `(255, 0, 255)` directly on the
front RGB image at the VLM-grounded (or training-time `seg_start`) 2D target
pixel `(cx, cy)`. Because magenta is orthogonal to red/green/blue/yellow cubes,
white tabletop, and black tape, pretrained 3-channel ResNet encoders immediately
attend to the target without architectural changes.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np


# Canonical normalized (x, y) in [0, 1] for target zones on the 640x480 distorted front view.
# Note: Image-LEFT = robot RIGHT zone; Image-RIGHT = robot LEFT zone.
ZONE_NORM_CENTERS: dict[tuple[str, str], tuple[float, float]] = {
    ("right", "center"): (0.185, 0.500),
    ("right", "front"): (0.185, 0.610),
    ("right", "back"): (0.185, 0.390),
    ("middle", "center"): (0.500, 0.500),
    ("middle", "front"): (0.500, 0.610),
    ("middle", "back"): (0.500, 0.390),
    ("left", "center"): (0.815, 0.500),
    ("left", "front"): (0.815, 0.610),
    ("left", "back"): (0.815, 0.390),
}


def find_cube_centroid_hsv(front_rgb: np.ndarray, color: str) -> tuple[float, float] | None:
    """Return normalized (nx, ny) in [0, 1] for a colored cube in the front RGB image."""
    h, w = front_rgb.shape[:2]
    hsv = cv2.cvtColor(front_rgb, cv2.COLOR_RGB2HSV)
    # Restrict search to the tabletop region (exclude robot bases at very top and table border at bottom)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[int(0.20 * h) : int(0.82 * h), int(0.05 * w) : int(0.95 * w)] = 255

    c = color.lower().strip()
    if c == "red":
        m1 = cv2.inRange(hsv, np.array([0, 75, 70]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 75, 70]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif c == "green":
        mask = cv2.inRange(hsv, np.array([38, 65, 60]), np.array([88, 255, 255]))
    elif c == "blue":
        mask = cv2.inRange(hsv, np.array([92, 65, 60]), np.array([138, 255, 255]))
    elif c == "yellow":
        mask = cv2.inRange(hsv, np.array([18, 70, 80]), np.array([37, 255, 255]))
    else:
        return None

    mask = cv2.bitwise_and(mask, roi_mask)
    ys, xs = np.nonzero(mask)
    if len(xs) < 25:
        return None
    return float(np.mean(xs)) / float(w), float(np.mean(ys)) / float(h)


def parse_subtask_target_norm(front_rgb: np.ndarray, subtask: str) -> tuple[float, float] | None:
    """Compute normalized (nx, ny) target coordinate for an atomic subtask from `front_rgb`."""
    s = subtask.lower().strip()
    # 1. Pick a colored cube
    m_pick = re.search(r"pick (?:the )?(red|green|blue|yellow) cube", s)
    if m_pick:
        return find_cube_centroid_hsv(front_rgb, m_pick.group(1))

    # 2. Place on top of a base cube
    m_on = re.search(r"on (?:the )?(red|green|blue|yellow) cube", s)
    if m_on:
        return find_cube_centroid_hsv(front_rgb, m_on.group(1))

    # 3. Place in a named zone (with optional front/back slot)
    m_zone = re.search(r"in (?:the )?(left|right|middle) zone", s)
    if m_zone:
        zone = m_zone.group(1)
        slot = "front" if "(front)" in s else ("back" if "(back)" in s else "center")
        return ZONE_NORM_CENTERS.get((zone, slot), ZONE_NORM_CENTERS[(zone, "center")])

    return None


def draw_target_reticle(
    front_rgb: np.ndarray,
    target_norm: tuple[float, float] | None,
    jitter_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw a high-contrast magenta target ring + crosshair on a copy of `front_rgb`."""
    if target_norm is None:
        return front_rgb
    out = front_rgb.copy()
    h, w = out.shape[:2]
    cx = target_norm[0] * w
    cy = target_norm[1] * h
    if jitter_px > 0.0 and rng is not None:
        cx += float(rng.uniform(-jitter_px, jitter_px))
        cy += float(rng.uniform(-jitter_px, jitter_px))
    ix = int(np.clip(round(cx), 4, w - 5))
    iy = int(np.clip(round(cy), 4, h - 5))

    scale = max(1.0, min(w, h) / 360.0)
    radius = int(round(16 * scale))
    arm = int(round(9 * scale))
    thick = max(2, int(round(2 * scale)))

    # Bright magenta (RGB = 255, 0, 255) ring + crosshair, orthogonal to all tabletop colors
    magenta = (255, 0, 255)
    cv2.circle(out, (ix, iy), radius, magenta, thick, lineType=cv2.LINE_AA)
    cv2.line(out, (ix - arm, iy), (ix + arm, iy), magenta, thick, lineType=cv2.LINE_AA)
    cv2.line(out, (ix, iy - arm), (ix, iy + arm), magenta, thick, lineType=cv2.LINE_AA)
    return out


def draw_vlm_coordinate_grid(front_rgb: np.ndarray, step: int = 100) -> np.ndarray:
    """Overlay a semi-transparent 0-1000 coordinate grid + zone headers for VLM-only spatial grounding.

    Never pass this annotated image to neural motor policies (which only receive the clean image +
    magenta target reticle). Because the grid is drawn in exact 0-1000 normalized image coordinates
    directly on the distorted front view, every grid point [x, y] read by the VLM maps 1-to-1 to
    `target_xy = (x / 1000.0, y / 1000.0)` used by `PickSkill` and `PlaceSkill`.
    """
    h, w = front_rgb.shape[:2]
    overlay = front_rgb.copy()

    grid_color = (40, 180, 255)
    for gx in range(step, 1000, step):
        px = int(round(gx / 1000.0 * w))
        cv2.line(overlay, (px, int(0.16 * h)), (px, int(0.88 * h)), grid_color, 1, cv2.LINE_AA)
    for gy in range(200, 900, step):
        py = int(round(gy / 1000.0 * h))
        cv2.line(overlay, (int(0.04 * w), py), (int(0.96 * w), py), grid_color, 1, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, 0.42, front_rgb, 0.58, 0.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for gx in range(step, 1000, step):
        px = int(round(gx / 1000.0 * w))
        lbl = str(gx)
        cv2.putText(out, lbl, (px - 12, int(0.15 * h)), font, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (px - 12, int(0.15 * h)), font, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, lbl, (px - 12, int(0.92 * h)), font, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (px - 12, int(0.92 * h)), font, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    for gy in range(200, 900, step):
        py = int(round(gy / 1000.0 * h))
        lbl = str(gy)
        cv2.putText(out, lbl, (4, py + 4), font, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (4, py + 4), font, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    for gx in range(step, 1000, step):
        px = int(round(gx / 1000.0 * w))
        for gy in range(200, 900, step):
            py = int(round(gy / 1000.0 * h))
            cv2.circle(out, (px, py), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    headers = [
        ("RIGHT ZONE (right arm)", int(0.08 * w)),
        ("MIDDLE ZONE (both arms)", int(0.39 * w)),
        ("LEFT ZONE (left arm)", int(0.71 * w)),
    ]
    for txt, tx in headers:
        cv2.putText(out, txt, (tx, 20), font, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, 20), font, 0.44, (255, 235, 60), 1, cv2.LINE_AA)

    return out
