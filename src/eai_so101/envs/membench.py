"""SO101-MemBench: Memory-Intensive Tabletop Manipulation Benchmark for Dual-Arm SO-101.

Inspired by MIKASA, RoboMME, RMBench, and RoboMemArena, this module implements 4 strictly
non-Markovian tasks where memoryless (single-frame) policies are bounded by random chance:
  - M1 (`FlashCueSortEnv`): Object/Reference memory — temporary zone color cues disappear at t=30.
  - M3 (`OccludedReturnEnv`): Spatial/Layout memory — clear middle zone, then return cube to its
    exact unmarked initial (x, y) coordinate.
  - M4 (`CountAndStopEnv`): Temporal/Counting memory — transfer red cube back and forth for
    exactly N in {2, 3} visits to the right zone, then stop (identical states across cycles).
  - M5 (`SimonSaysSequenceEnv`): Sequential/Working memory — observe 3 cubes highlighted one-by-one
    during t=0..74, then move them to outer zones in the exact highlighted order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CUBE_HALF_SIZE,
    LEFT_ZONE_Y_MAX,
    LEFT_ZONE_Y_MIN,
    MID_ZONE_Y_MAX,
    MID_ZONE_Y_MIN,
    RIGHT_ZONE_Y_MAX,
    RIGHT_ZONE_Y_MIN,
    ZONE_X_MAX,
    ZONE_X_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv


MEM_CUBE_SPECS: list[tuple[str, str, tuple[float, float, float, float]]] = [
    ("red_cube", "red", (0.85, 0.14, 0.14, 1.0)),
    ("green_cube", "green", (0.14, 0.72, 0.22, 1.0)),
    ("blue_cube", "blue", (0.14, 0.36, 0.88, 1.0)),
    ("yellow_cube", "yellow", (0.94, 0.80, 0.10, 1.0)),
]
COLOR_RGBA = {col: rgba for _, col, rgba in MEM_CUBE_SPECS}
COLOR_TO_NAME = {col: name for name, col, _ in MEM_CUBE_SPECS}


def _in_zone(pos: np.ndarray, zone: str, margin: float = 0.008) -> bool:
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    if not (ZONE_X_MIN - margin <= x <= ZONE_X_MAX + margin and z <= 0.032):
        return False
    if zone == "left":
        return LEFT_ZONE_Y_MIN - margin <= y <= LEFT_ZONE_Y_MAX + margin
    if zone == "right":
        return RIGHT_ZONE_Y_MIN - margin <= y <= RIGHT_ZONE_Y_MAX + margin
    if zone == "middle":
        return MID_ZONE_Y_MIN - margin <= y <= MID_ZONE_Y_MAX + margin
    return False


def _in_outer_zone(pos: np.ndarray, margin: float = 0.008) -> bool:
    return _in_zone(pos, "left", margin) or _in_zone(pos, "right", margin)


def _sample_mid_positions(rng: np.random.Generator, n: int, min_sep: float = 0.056) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for _ in range(400):
        if len(pts) >= n:
            break
        x = float(rng.uniform(0.186, 0.304))
        y = float(rng.uniform(-0.054, 0.054))
        if all(np.hypot(x - ox, y - oy) >= min_sep for ox, oy in pts):
            pts.append((x, y))
    if len(pts) < n:
        # Fallback deterministic grid in middle zone
        fallback = [(0.205, -0.035), (0.205, 0.035), (0.285, -0.035), (0.285, 0.035)]
        pts = fallback[:n]
    return pts


class _MemBenchBaseEnv(SO101TabletopBaseEnv):
    """Shared base for SO101-MemBench dual-arm tasks."""

    def __init__(self, prompt: str, max_steps: int = 900, cue_steps: int = 0, **kwargs: Any) -> None:
        self.cue_steps = cue_steps
        self._cue_actors: list[sapien.Entity] = []
        super().__init__(mode="dual_arm", prompt=prompt, max_steps=max_steps, **kwargs)

    def _create_task_objects(self) -> None:
        for name, _, rgba in MEM_CUBE_SPECS:
            self.cubes[name] = self._add_cube(name, rgba)

    def _add_visual_box(
        self,
        name: str,
        half_size: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
        pos: tuple[float, float, float],
    ) -> sapien.Entity:
        mat = sapien.render.RenderMaterial()
        mat.base_color = np.array(rgba, dtype=np.float32)
        mat.roughness = 0.3
        mat.specular = 0.2
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(half_size=list(half_size), material=mat)
        actor = builder.build_static(name=name)
        actor.set_pose(sapien.Pose(list(pos)))
        return actor

    def _hide_actor(self, actor: sapien.Entity) -> None:
        actor.set_pose(sapien.Pose([0.0, 0.0, -5.0]))

    def _spawn_cubes_mid(self, rng: np.random.Generator) -> None:
        pts = _sample_mid_positions(rng, len(MEM_CUBE_SPECS))
        for (name, _, _), (x, y) in zip(MEM_CUBE_SPECS, pts):
            yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
            self.cubes[name].set_pose(sapien.Pose([x, y, CUBE_HALF_SIZE + 0.001], quat))

    def step(self, action: np.ndarray):
        # During the initial visual cue phase (t < cue_steps), hold arms at home so the cue is unobstructed
        if self.step_count < self.cue_steps:
            home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
            action = home12
        self._update_cue_visuals(self.step_count)
        obs, reward, terminated, truncated, info = super().step(action)
        self._update_cue_visuals(self.step_count)
        info["cue_active"] = bool(self.step_count < self.cue_steps)
        return obs, reward, terminated, truncated, info

    def _update_cue_visuals(self, step_idx: int) -> None:
        pass


class FlashCueSortEnv(_MemBenchBaseEnv):
    """M1 (Object/Reference Memory): Temporary colored zone pads vanish after t=30."""

    SPLITS: list[tuple[tuple[str, str], tuple[str, str]]] = [
        (("red", "green"), ("blue", "yellow")),
        (("red", "blue"), ("green", "yellow")),
        (("red", "yellow"), ("green", "blue")),
        (("green", "blue"), ("red", "yellow")),
        (("green", "yellow"), ("red", "blue")),
        (("blue", "yellow"), ("red", "green")),
    ]

    def __init__(self, **kwargs: Any) -> None:
        self.left_colors: tuple[str, str] = ("green", "blue")
        self.right_colors: tuple[str, str] = ("red", "yellow")
        self._pad_actors: dict[str, sapien.Entity] = {}
        super().__init__(
            prompt=(
                "Observe the temporary colored cue pads in the left and right zones at the start of the episode. "
                "After they disappear, sort all four cubes into the left and right zones matching those initial cues."
            ),
            max_steps=kwargs.pop("max_steps", 900),
            cue_steps=30,
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        super()._create_task_objects()
        # Create one reusable visual cue pad per color (hidden below table when inactive)
        for col, rgba in COLOR_RGBA.items():
            self._pad_actors[col] = self._add_visual_box(
                f"cue_pad_{col}",
                half_size=(0.022, 0.022, 0.002),
                rgba=rgba,
                pos=(0.0, 0.0, -5.0),
            )

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        idx = int(rng.integers(0, len(self.SPLITS)))
        self.left_colors, self.right_colors = self.SPLITS[idx]
        self._spawn_cubes_mid(rng)
        self._update_cue_visuals(0)

    def _update_cue_visuals(self, step_idx: int) -> None:
        if step_idx < self.cue_steps:
            # Show 2 colored pads inside LEFT zone (y>0) and 2 inside RIGHT zone (y<0)
            left_slots = [(0.312, 0.145, 0.0025), (0.312, 0.215, 0.0025)]
            right_slots = [(0.312, -0.145, 0.0025), (0.312, -0.215, 0.0025)]
            for col, pos in zip(self.left_colors, left_slots):
                self._pad_actors[col].set_pose(sapien.Pose(list(pos)))
            for col, pos in zip(self.right_colors, right_slots):
                self._pad_actors[col].set_pose(sapien.Pose(list(pos)))
        else:
            for act in self._pad_actors.values():
                self._hide_actor(act)

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        if self.step_count < self.cue_steps:
            return False, {"cue_active": True, "left_colors": self.left_colors, "right_colors": self.right_colors}
        l_ok = all(_in_zone(self.get_cube_pose(COLOR_TO_NAME[c])[0], "left") for c in self.left_colors)
        r_ok = all(_in_zone(self.get_cube_pose(COLOR_TO_NAME[c])[0], "right") for c in self.right_colors)
        return bool(l_ok and r_ok), {
            "left_colors": self.left_colors,
            "right_colors": self.right_colors,
            "left_ok": l_ok,
            "right_ok": r_ok,
        }


class OccludedReturnEnv(_MemBenchBaseEnv):
    """M3 (Spatial/Layout Memory): Clear red & green cubes to outer zones, then return red to exact unmarked start."""

    def __init__(self, **kwargs: Any) -> None:
        self.red_init_xy: tuple[float, float] = (0.24, -0.02)
        self.cleared_once: bool = False
        super().__init__(
            prompt=(
                "First remember the red cube's exact starting spot in the middle zone. "
                "Move the red cube to the right zone and the green cube to the left zone to clear the middle zone; "
                "then return the red cube back to its exact original starting position in the middle zone."
            ),
            max_steps=kwargs.pop("max_steps", 900),
            cue_steps=0,
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        # Only spawn red and green cubes for clean spatial return test
        for name, _, rgba in MEM_CUBE_SPECS[:2]:
            self.cubes[name] = self._add_cube(name, rgba)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self.cleared_once = False
        pts = _sample_mid_positions(rng, 2, min_sep=0.062)
        # Ensure red cube is reachable by right arm (y <= 0.04) and green by left arm (y >= -0.04)
        p_red = (float(rng.uniform(0.195, 0.295)), float(rng.uniform(-0.050, 0.020)))
        for _ in range(100):
            p_grn = (float(rng.uniform(0.195, 0.295)), float(rng.uniform(-0.020, 0.050)))
            if np.hypot(p_red[0] - p_grn[0], p_red[1] - p_grn[1]) >= 0.062:
                break
        else:
            p_red, p_grn = pts[0], pts[1]

        self.red_init_xy = p_red
        for name, (x, y) in [("red_cube", p_red), ("green_cube", p_grn)]:
            yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
            self.cubes[name].set_pose(sapien.Pose([x, y, CUBE_HALF_SIZE + 0.001], quat))

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        p_red = self.get_cube_pose("red_cube")[0]
        p_grn = self.get_cube_pose("green_cube")[0]
        if not self.cleared_once:
            if _in_zone(p_red, "right") and _in_zone(p_grn, "left"):
                self.cleared_once = True

        dist_init = float(np.hypot(p_red[0] - self.red_init_xy[0], p_red[1] - self.red_init_xy[1]))
        returned = bool(self.cleared_once and dist_init < 0.038 and p_red[2] < 0.028 and _in_zone(p_grn, "left"))
        return returned, {
            "cleared_once": self.cleared_once,
            "red_init_xy": self.red_init_xy,
            "red_dist_to_init": round(dist_init, 4),
        }


class CountAndStopEnv(_MemBenchBaseEnv):
    """M4 (Temporal/Counting Memory): Transfer red cube middle <-> right for exactly N in {2, 3} visits to right."""

    def __init__(self, target_count: int | None = None, **kwargs: Any) -> None:
        self._fixed_target_count = target_count
        self.target_count: int = target_count or 2
        self.right_visits: int = 0
        self._last_zone: str = "middle"
        self._stable_in_right_steps: int = 0
        self.overcounted: bool = False
        super().__init__(
            prompt=(
                "Transfer the red cube back and forth between the middle zone and the right zone "
                "for exactly 2 visits to the right zone (middle -> right -> middle -> right), "
                "then leave it resting stably in the right zone and stop."
            ),
            max_steps=kwargs.pop("max_steps", 950),
            cue_steps=0,
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        # Red target cube + blue distractor in left zone
        for name, _, rgba in [MEM_CUBE_SPECS[0], MEM_CUBE_SPECS[2]]:
            self.cubes[name] = self._add_cube(name, rgba)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self.target_count = int(self._fixed_target_count) if self._fixed_target_count is not None else int(rng.choice([2, 3]))
        self.prompt = (
            f"Transfer the red cube back and forth between the middle zone and the right zone "
            f"for exactly {self.target_count} visits to the right zone "
            f"({' -> '.join(['middle', 'right'] * self.target_count)}), "
            f"then leave the red cube resting stably in the right zone and stop."
        )
        self.right_visits = 0
        self._last_zone = "middle"
        self._stable_in_right_steps = 0
        self.overcounted = False

        x_r = float(rng.uniform(0.205, 0.285))
        y_r = float(rng.uniform(-0.042, 0.020))
        self.cubes["red_cube"].set_pose(sapien.Pose([x_r, y_r, CUBE_HALF_SIZE + 0.001]))
        self.cubes["blue_cube"].set_pose(sapien.Pose([0.245, 0.175, CUBE_HALF_SIZE + 0.001]))

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        p_red = self.get_cube_pose("red_cube")[0]
        r_grip = float(self.right_robot.get_qpos()[5])
        resting = bool(p_red[2] < 0.025 and r_grip > 0.35)

        if resting:
            if _in_zone(p_red, "right") and self._last_zone == "middle":
                self.right_visits += 1
                self._last_zone = "right"
                self._stable_in_right_steps = 0
                if self.right_visits > self.target_count:
                    self.overcounted = True
            elif _in_zone(p_red, "middle") and self._last_zone == "right":
                self._last_zone = "middle"
                self._stable_in_right_steps = 0

        if self.right_visits == self.target_count and _in_zone(p_red, "right") and p_red[2] < 0.025:
            # Check right arm retracted/settled near home or clear above table
            ee_z = float(self.right_kin.fk_world(self.right_robot.get_qpos())[2, 3])
            if ee_z > 0.085 or r_grip > 0.35:
                self._stable_in_right_steps += 1
        else:
            self._stable_in_right_steps = 0

        ok = bool((not self.overcounted) and self.right_visits == self.target_count and self._stable_in_right_steps >= 18)
        return ok, {
            "target_count": self.target_count,
            "right_visits": self.right_visits,
            "last_zone": self._last_zone,
            "overcounted": self.overcounted,
        }


class SimonSaysSequenceEnv(_MemBenchBaseEnv):
    """M5 (Sequential/Working Memory): 3 cubes highlight sequentially during t=0..74; move them in exact order."""

    def __init__(self, **kwargs: Any) -> None:
        self.target_seq: list[str] = ["blue", "red", "yellow"]
        self.moved_order: list[str] = []
        self.order_violated: bool = False
        self._halo_parts: list[sapien.Entity] = []
        super().__init__(
            prompt=(
                "Watch carefully at the start of the episode: three cubes will be highlighted one by one with a bright "
                "white-gold beacon. After the cues finish, move those exact three cubes into the left or right outer "
                "zones in the EXACT same order they were highlighted."
            ),
            max_steps=kwargs.pop("max_steps", 950),
            cue_steps=75,
            **kwargs,
        )

    def _create_task_objects(self) -> None:
        super()._create_task_objects()
        # Bright glowing white-gold square frame + overhead beacon around the currently highlighted cube
        rgba_ring = (1.0, 0.98, 0.25, 1.0)
        rgba_beacon = (1.0, 1.0, 1.0, 1.0)
        self._halo_parts = [
            self._add_visual_box("halo_base", (0.028, 0.028, 0.002), rgba_ring, (0.0, 0.0, -5.0)),
            self._add_visual_box("halo_pillar", (0.008, 0.008, 0.032), rgba_beacon, (0.0, 0.0, -5.0)),
        ]

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        cols = [col for _, col, _ in MEM_CUBE_SPECS]
        rng.shuffle(cols)
        self.target_seq = list(cols[:3])
        self.moved_order = []
        self.order_violated = False
        self._spawn_cubes_mid(rng)
        self._update_cue_visuals(0)

    def _place_halo_on(self, color: str | None) -> None:
        if color is None:
            for part in self._halo_parts:
                self._hide_actor(part)
            return
        pos = self.get_cube_pose(COLOR_TO_NAME[color])[0]
        self._halo_parts[0].set_pose(sapien.Pose([float(pos[0]), float(pos[1]), 0.0025]))
        self._halo_parts[1].set_pose(sapien.Pose([float(pos[0]), float(pos[1]), 0.068]))

    def _update_cue_visuals(self, step_idx: int) -> None:
        # Windows: 11..28 -> seq[0], 34..51 -> seq[1], 57..74 -> seq[2], else off
        if 11 <= step_idx <= 28:
            self._place_halo_on(self.target_seq[0])
        elif 34 <= step_idx <= 51:
            self._place_halo_on(self.target_seq[1])
        elif 57 <= step_idx <= 74:
            self._place_halo_on(self.target_seq[2])
        else:
            self._place_halo_on(None)

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        if self.step_count < self.cue_steps:
            return False, {"cue_active": True, "target_seq": self.target_seq}

        for _, col, _ in MEM_CUBE_SPECS:
            if col in self.moved_order:
                continue
            pos = self.get_cube_pose(COLOR_TO_NAME[col])[0]
            if _in_outer_zone(pos) and pos[2] < 0.025:
                self.moved_order.append(col)
                idx = len(self.moved_order) - 1
                if idx >= len(self.target_seq) or self.target_seq[idx] != col:
                    self.order_violated = True

        ok = bool((not self.order_violated) and self.moved_order == self.target_seq)
        return ok, {
            "target_seq": self.target_seq,
            "moved_order": list(self.moved_order),
            "order_violated": self.order_violated,
        }
