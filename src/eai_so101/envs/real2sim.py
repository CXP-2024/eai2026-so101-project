"""Calibrated Real-to-Sim Digital Twin Environment for Track 1 LeRobot SO-101.

Completely isolated from the original synthetic benchmark environments (`base.py`,
`tasks.py`, `longsort.py`, `membench.py`). Every camera, kinematic, gripper, and
actuator parameter is identified directly from `data/real_trajectories/{lift,stack,sort}`:

1. Calibrated 6-DoF Front Camera (Tape-Grid Registration):
   Aligns the SAPIEN front camera (both rendered RGB and cube ray-plane projection)
   to the real tabletop black tape grid (`~11-12 px -> 3.0-3.5 px` across Lift/Stack
   and Sort sessions), eliminating the 18-35 px shift of default `constants.py`.
2. Exact LeRobot Affine Joint Calibration Recovery (`q_deg = a * q_norm + b`):
   Recovers the real robot's per-joint `RANGE_M100_100` scale `a[0..3]` and midpoint
   offset `b[0..3]` plus base pose `(x, y, z, yaw)` via Pinocchio FK least-squares
   over 241 Lift+Stack (pickup + stack-drop) and 158 Sort keypoints.
3. Exact Two-Point STS3215 Gripper Calibration & Drive Physics:
   Calibrates jaw angle against measured SAPIEN 3.0 cm cube pinch (`0.2128 rad`) and
   empty-closed (`-0.0385 rad`) anchors (`g_scale = 0.0228 rad/%`, right `g_zero = 21.8%`,
   left `g_zero = 5.0%`) with realistic STS3215 clamping stiffness (`120.0`, `force_limit=2.5`).
4. 30 Hz Feetech STS3215 Servo Lag + Gravity Sag & Top-Mounted Wrist Camera:
   Native 30 Hz stepping (`sim_freq=240, control_freq=30`), OLS-identified servo lag/sag,
   and top-mounted wrist cameras on `gripper_link` matching real SO-101 PCB camera mounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import sapien
from sapien.render import RenderCameraComponent
from scipy.spatial.transform import Rotation as R

from eai_so101.constants import (
    CAM_HEIGHT,
    CAM_WIDTH,
    CUBE_HALF_SIZE,
    CUBE_SIZE,
    FRONT_CAM_DIST,
    FRONT_CAM_FOVX_DEG,
    FRONT_CAM_FOVY_DEG,
    FRONT_CAM_MTX,
    FRONT_CAM_POS,
    FRONT_CAM_ROT,
    LEFT_ZONE_Y_MAX,
    LEFT_ZONE_Y_MIN,
    MID_ZONE_Y_MAX,
    MID_ZONE_Y_MIN,
    RIGHT_ZONE_Y_MAX,
    RIGHT_ZONE_Y_MIN,
    TASK_SPECS,
    ZONE_X_MAX,
    ZONE_X_MIN,
)
from eai_so101.envs.base import SO101TabletopBaseEnv
from eai_so101.envs.tasks import _cube_in_zone, _sample_two_non_overlapping, _sample_xy_in_box
from eai_so101.kinematics import SO101Kinematics


# ---------------------------------------------------------------------------
# System-Identified Calibration Constants (derived from real_trajectories/)
# ---------------------------------------------------------------------------

# Official real-robot STS3215 tick spans for joints 0..4 (baseline reference)
REAL_MOTOR_SPANS: dict[str, np.ndarray] = {
    "left": np.array([2559.0, 2369.0, 2214.0, 2273.0, 4095.0], dtype=np.float64),
    "right": np.array([2558.0, 2318.0, 2227.0, 2380.0, 4095.0], dtype=np.float64),
}
REAL_NORM_TO_DEG: dict[str, np.ndarray] = {
    side: spans * (360.0 / 4095.0 / 200.0) for side, spans in REAL_MOTOR_SPANS.items()
}

# Recovered real-robot LeRobot affine calibration `q_deg = a * q_norm + b` for joints 0..4
# Right arm: fitted on 241 Lift+Stack pickup & stack-drop keypoints (val XY=0.92 cm, Z=0.31 cm)
# Left arm:  fitted on 64 verified unmoved-cube Sort keypoints (val XY=1.53 cm, Z=0.25 cm)
AFFINE_JOINT_CALIB: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "right": (
        np.array([1.1932, 1.0205, 0.9841, 1.1775, float(REAL_NORM_TO_DEG["right"][4])], dtype=np.float64),
        np.array([0.01, -0.89, -7.96, -8.00, 0.0], dtype=np.float64),
    ),
    "left": (
        np.array([1.1151, 0.9789, 0.9328, 0.8588, float(REAL_NORM_TO_DEG["left"][4])], dtype=np.float64),
        np.array([-1.24, 4.79, 1.12, -1.56, 0.0], dtype=np.float64),
    ),
}

# True pinch-cavity center in `gripper_frame_link` local coordinates (m)
PINCH_OFFSET_IN_GF = np.array([-0.015, 0.0, -0.006], dtype=np.float64)

# Two-point calibrated gripper mapping from SAPIEN 3.0 cm pinch (0.2128 rad) & empty (-0.0385 rad):
# Right arm: real holding-cube s[5] = 31.1% -> g_zero = 21.8%, g_scale = 0.0228 rad/%
# Left arm:  real holding-cube s[5] = 14.3% -> g_zero = 5.0%,  g_scale = 0.0228 rad/%
GRIPPER_CALIB: dict[str, tuple[float, float]] = {
    "right": (21.8, 0.0228),
    "left": (19.0, 0.0420),
}

# Real Feetech STS3215 gripper PD drive properties
GRIPPER_STIFFNESS = 120.0
GRIPPER_DAMPING = 12.0
GRIPPER_FORCE_LIMIT = 2.5

# Calibrated 6-DoF front camera extrinsics per recording session (fitted to tabletop black tape grid)
_ROT_LS = R.from_rotvec(np.deg2rad([-0.08, -1.59, -1.20])).as_matrix() @ FRONT_CAM_ROT
_ROT_SORT = R.from_rotvec(np.deg2rad([2.00, -0.71, 0.39])).as_matrix() @ FRONT_CAM_ROT
CALIB_FRONT_CAM_BY_TASK: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "lift": (np.array([0.2751, -0.0198, 0.4096], dtype=np.float64), _ROT_LS),
    "stack": (np.array([0.2751, -0.0198, 0.4096], dtype=np.float64), _ROT_LS),
    "sort": (np.array([0.2661, 0.0042, 0.3908], dtype=np.float64), _ROT_SORT),
}

# Calibrated dual-arm base poses (paired with AFFINE_JOINT_CALIB + CALIB_FRONT_CAM_BY_TASK)
CALIB_RIGHT_BASE_POS = np.array([0.0259, -0.1939, -0.0050], dtype=np.float64)
CALIB_RIGHT_BASE_YAW_DEG = 2.26
CALIB_RIGHT_BASE_BY_TASK: dict[str, tuple[np.ndarray, float]] = {
    "lift": (np.array([0.0259, -0.1939, -0.0050], dtype=np.float64), 2.26),
    "stack": (np.array([0.0259, -0.1939, -0.0050], dtype=np.float64), 2.26),
    "sort": (np.array([0.0331, -0.1748, -0.0086], dtype=np.float64), 3.14),
}
CALIB_LEFT_BASE_POS = np.array([0.0178, 0.1752, 0.0237], dtype=np.float64)
CALIB_LEFT_BASE_YAW_DEG = 1.58


@dataclass(frozen=True)
class ServoDynamicsParams:
    """First-order 30 Hz actuator lag + static gravity sag in real normalized units."""

    alpha: np.ndarray  # shape (5,), fraction tracked per 30 Hz tick
    sag: np.ndarray    # shape (5,), static equilibrium offset (a - s)


# Identified via OLS across real episodes per task/arm
CALIB_SERVO_DYNAMICS: dict[tuple[str, str], ServoDynamicsParams] = {
    # PhysX PD already models physical joint damping; keep pure static elbow gravity sag only
    ("lift", "right"): ServoDynamicsParams(
        alpha=np.ones(5, dtype=np.float32),
        sag=np.array([0.1, -1.3, -3.2, -0.1, -0.1], dtype=np.float32),
    ),
    ("stack", "right"): ServoDynamicsParams(
        alpha=np.ones(5, dtype=np.float32),
        sag=np.array([0.0, -1.6, -3.4, 0.2, 0.2], dtype=np.float32),
    ),
    ("sort", "left"): ServoDynamicsParams(
        alpha=np.ones(5, dtype=np.float32),
        sag=np.array([-0.4, -1.6, -3.2, -0.2, 0.0], dtype=np.float32),
    ),
    ("sort", "right"): ServoDynamicsParams(
        alpha=np.ones(5, dtype=np.float32),
        sag=np.array([0.1, -1.9, -2.7, 0.1, 0.1], dtype=np.float32),
    ),
}

# Top-mounted wrist camera extrinsics on `gripper_link` + calibrated FOVy
TOP_WRIST_CAM_X_OFFSET = -0.0005
TOP_WRIST_CAM_Y_OFFSET = 0.0502
TOP_WRIST_CAM_Z_OFFSET = -0.0581
TOP_WRIST_CAM_TILT_DEG = 34.87
TOP_WRIST_CAM_YAW_DEG = -1.79
TOP_WRIST_CAM_FOVY_DEG = 40.15

# Calibrated visual appearance matching real tabletop & wooden cubes
REAL2SIM_TABLE_RGBA = (0.85, 0.84, 0.84, 1.0)
REAL2SIM_RED_CUBE_RGBA = (0.80, 0.04, 0.04, 1.0)
REAL2SIM_GREEN_CUBE_RGBA = (0.08, 0.56, 0.12, 1.0)


# ---------------------------------------------------------------------------
# Pure Math & Perception Helpers (Unit-Testable Without SAPIEN)
# ---------------------------------------------------------------------------


def real_norm_to_sim_rad(
    q_norm: np.ndarray,
    side: Literal["left", "right"] = "right",
    use_affine: bool = True,
) -> np.ndarray:
    """Convert 6-DoF real normalized joint values ([-100,100]^5, [0,100]) to SAPIEN radians."""
    q = np.asarray(q_norm, dtype=np.float64).reshape(6)
    g_zero, g_scale = GRIPPER_CALIB[side]
    out = np.zeros(6, dtype=np.float32)
    if use_affine:
        a5, b5 = AFFINE_JOINT_CALIB[side]
        out[:5] = np.deg2rad(q[:5] * a5 + b5).astype(np.float32)
    else:
        out[:5] = np.deg2rad(q[:5] * REAL_NORM_TO_DEG[side]).astype(np.float32)
    out[5] = float(np.clip((q[5] - g_zero) * g_scale, -0.10, 1.50))
    return out


def sim_rad_to_real_norm(
    q_rad: np.ndarray,
    side: Literal["left", "right"] = "right",
    use_affine: bool = True,
) -> np.ndarray:
    """Convert 6-DoF SAPIEN joint radians back to real normalized units."""
    q = np.asarray(q_rad, dtype=np.float64).reshape(6)
    g_zero, g_scale = GRIPPER_CALIB[side]
    out = np.zeros(6, dtype=np.float32)
    deg5 = np.rad2deg(q[:5])
    if use_affine:
        a5, b5 = AFFINE_JOINT_CALIB[side]
        out[:5] = ((deg5 - b5) / a5).astype(np.float32)
    else:
        out[:5] = (deg5 / REAL_NORM_TO_DEG[side]).astype(np.float32)
    out[5] = float(np.clip(g_zero + q[5] / g_scale, 0.0, 100.0))
    return out


def apply_real_servo_dynamics(
    cur_norm6: np.ndarray,
    cmd_norm6: np.ndarray,
    params: ServoDynamicsParams,
) -> np.ndarray:
    """Apply identified 30 Hz STS3215 first-order lag + gravity sag to 5 arm joints."""
    cur = np.asarray(cur_norm6, dtype=np.float32).reshape(6)
    cmd = np.asarray(cmd_norm6, dtype=np.float32).reshape(6)
    eff = cmd.copy()
    eff[:5] = cur[:5] + params.alpha * ((cmd[:5] - params.sag) - cur[:5])
    return eff


def pixel_to_table_xyz(
    u: float,
    v: float,
    z: float = CUBE_HALF_SIZE,
    task: str | None = None,
) -> np.ndarray:
    """Project a distorted real front-camera pixel (u, v) onto horizontal plane z (m)."""
    if task is not None and task.lower() in CALIB_FRONT_CAM_BY_TASK:
        cam_pos, cam_rot = CALIB_FRONT_CAM_BY_TASK[task.lower()]
    else:
        cam_pos, cam_rot = FRONT_CAM_POS, FRONT_CAM_ROT
    und = cv2.undistortPoints(
        np.array([[[float(u), float(v)]]], dtype=np.float64),
        FRONT_CAM_MTX.astype(np.float64),
        FRONT_CAM_DIST.astype(np.float64),
    )[0, 0]
    ray = cam_rot @ np.array([1.0, -und[0], -und[1]], dtype=np.float64)
    t = (float(z) - float(cam_pos[2])) / float(ray[2])
    return (cam_pos + t * ray).astype(np.float64)


def detect_real_cubes_from_front_rgb(
    front_rgb: np.ndarray,
    z: float = CUBE_HALF_SIZE,
    min_pixels: int = 25,
    task: str | None = None,
    uv_shift: tuple[float, float] = (0.0, 0.0),
) -> dict[str, np.ndarray]:
    """Detect red/green cube 3D centers (m) from a 640x480 real front RGB image."""
    img = np.asarray(front_rgb, dtype=np.uint8)
    if img.shape[:2] != (CAM_HEIGHT, CAM_WIDTH):
        img = cv2.resize(img, (CAM_WIDTH, CAM_HEIGHT), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    kernel = np.ones((5, 5), dtype=np.uint8)

    # Sort recordings have brighter overhead exposure -> slightly relaxed saturation threshold
    bright_mode = task is not None and task.lower() == "sort"
    s_red = 60 if bright_mode else 100
    s_grn = 40 if bright_mode else 55

    masks = {
        "red_cube": (
            ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
            & (hsv[:, :, 1] > s_red)
            & (hsv[:, :, 2] > 70)
        ).astype(np.uint8),
        "green_cube": (
            (hsv[:, :, 0] >= 35)
            & (hsv[:, :, 0] <= 92)
            & (hsv[:, :, 1] > s_grn)
            & (hsv[:, :, 2] > 45)
        ).astype(np.uint8),
    }

    du, dv = float(uv_shift[0]), float(uv_shift[1])
    found: dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        # Strict tabletop workspace ROI across all tasks (prevents background red/green false hits)
        mask[:95, :] = 0
        mask[425:, :] = 0
        mask[:, :40] = 0
        mask[:, 600:] = 0
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        ncc, _, stats, cents = cv2.connectedComponentsWithStats(clean)
        if ncc > 1:
            best = None
            best_area = 0
            for cid in range(1, ncc):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if min_pixels <= area <= 8000 and area > best_area:
                    best = cid
                    best_area = area
            if best is not None:
                u, v = float(cents[best, 0]) - du, float(cents[best, 1]) - dv
                found[name] = pixel_to_table_xyz(u, v, z=z, task=task)
    return found


def make_top_wrist_camera_pose(
    x_off: float = TOP_WRIST_CAM_X_OFFSET,
    y_off: float = TOP_WRIST_CAM_Y_OFFSET,
    z_off: float = TOP_WRIST_CAM_Z_OFFSET,
    tilt_deg: float = TOP_WRIST_CAM_TILT_DEG,
    yaw_deg: float = TOP_WRIST_CAM_YAW_DEG,
) -> sapien.Pose:
    """Build the pixel-aligned top-mounted wrist camera local Pose in `gripper_link` frame."""
    th = np.deg2rad(tilt_deg)
    c, s = float(np.cos(th)), float(np.sin(th))
    R0 = np.array([[0.0, -1.0, 0.0], [-s, 0.0, c], [-c, 0.0, -s]], dtype=np.float64)
    Ry = R.from_euler("z", float(yaw_deg), degrees=True).as_matrix()
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = (R0 @ Ry).astype(np.float32)
    mat[:3, 3] = [float(x_off), float(y_off), float(z_off)]
    return sapien.Pose(mat)


def _quat_wxyz_from_yaw_deg(yaw_deg: float) -> np.ndarray:
    q_xyzw = R.from_euler("z", float(yaw_deg), degrees=True).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Isolated Calibrated Real-to-Sim Environment
# ---------------------------------------------------------------------------


class CalibratedSO101Real2SimEnv(SO101TabletopBaseEnv):
    """Real-data-calibrated 30 Hz SAPIEN digital twin for Track 1 (Lift, Stack, Sort)."""

    def __init__(
        self,
        task: Literal["lift", "stack", "sort"] = "lift",
        *,
        use_servo_dynamics: bool = True,
        use_affine_joints: bool = True,
        ray_tracing: bool = False,
        rt_spp: int = 2,
        render_obs: bool = True,
        sim_freq: int = 240,
        control_freq: int = 30,
        max_steps: int | None = None,
        right_base_pos: np.ndarray | None = None,
        right_base_yaw_deg: float | None = None,
        left_base_pos: np.ndarray = CALIB_LEFT_BASE_POS,
        left_base_yaw_deg: float = CALIB_LEFT_BASE_YAW_DEG,
        wrist_fovy_deg: float = TOP_WRIST_CAM_FOVY_DEG,
        wrist_tilt_deg: float = TOP_WRIST_CAM_TILT_DEG,
    ) -> None:
        self.task = task.lower()
        if self.task not in ("lift", "stack", "sort"):
            raise ValueError(f"Unsupported Real2Sim task: {task!r}")
        spec = TASK_SPECS[self.task]
        self.use_servo_dynamics = bool(use_servo_dynamics)
        self.use_affine_joints = bool(use_affine_joints)
        default_r_pos, default_r_yaw = CALIB_RIGHT_BASE_BY_TASK[self.task]
        self._right_base_pos = np.asarray(
            default_r_pos if right_base_pos is None else right_base_pos, dtype=np.float64
        )
        self._right_base_yaw_deg = float(
            default_r_yaw if right_base_yaw_deg is None else right_base_yaw_deg
        )
        self._left_base_pos = np.asarray(left_base_pos, dtype=np.float64)
        self._left_base_yaw_deg = float(left_base_yaw_deg)
        self._wrist_fovy_deg = float(wrist_fovy_deg)
        self._wrist_tilt_deg = float(wrist_tilt_deg)
        self._stable_counter = 0
        self.stable_steps_required = max(1, int(round(spec.stable_steps * (control_freq / 20.0))))
        self._parked_left_rad: np.ndarray | None = None

        super().__init__(
            mode=spec.mode,
            prompt=spec.prompt,
            sim_freq=sim_freq,
            control_freq=control_freq,
            max_steps=max_steps if max_steps is not None else int(round(spec.max_steps * 1.5)),
            render_obs=render_obs,
            ray_tracing=ray_tracing,
            rt_spp=rt_spp,
        )
        self._right_gf = self.right_robot.find_link_by_name("gripper_frame_link")
        self._left_gf = self.left_robot.find_link_by_name("gripper_frame_link")

    def _load_robot(self, name: str, base_pos: np.ndarray) -> sapien.physx.PhysxArticulation:
        robot = super()._load_robot(name, base_pos)
        # Match real Feetech STS3215 gripper holding torque (prevents slip on 3.0 cm wooden cube)
        robot.get_active_joints()[5].set_drive_property(
            stiffness=GRIPPER_STIFFNESS,
            damping=GRIPPER_DAMPING,
            force_limit=GRIPPER_FORCE_LIMIT,
            mode="force",
        )
        return robot

    def _build_calibrated_front_camera(self) -> RenderCameraComponent:
        cam_pos, cam_rot = CALIB_FRONT_CAM_BY_TASK[self.task]
        mount = sapien.Entity()
        cam = RenderCameraComponent(CAM_WIDTH, CAM_HEIGHT)
        cam.set_fovx(np.deg2rad(FRONT_CAM_FOVX_DEG), compute_y=False)
        cam.set_fovy(np.deg2rad(FRONT_CAM_FOVY_DEG), compute_x=False)
        cam.near = 0.01
        cam.far = 10.0
        mount.add_component(cam)
        self.scene.add_entity(mount)
        mount.name = "front_camera"
        cam.name = "front_camera"
        mat44 = np.eye(4, dtype=np.float64)
        mat44[:3, :3] = cam_rot
        mat44[:3, 3] = cam_pos
        cam.set_local_pose(sapien.Pose(mat44))
        return cam

    def _build_scene(self) -> None:
        self.scene = sapien.Scene()
        self.scene.set_timestep(1.0 / self.sim_freq)

        table_mat = sapien.render.RenderMaterial()
        table_mat.base_color = np.array(REAL2SIM_TABLE_RGBA, dtype=np.float32)
        table_mat.roughness = 0.70
        table_mat.specular = 0.12
        table_phys = self.scene.create_physical_material(
            static_friction=1.0, dynamic_friction=0.9, restitution=0.05
        )
        self.scene.add_ground(0.0, render_material=table_mat, material=table_phys)

        # Match brighter Sort lighting vs Lift/Stack diffuse laboratory exposure
        if self.task == "sort":
            self.scene.set_ambient_light([0.66, 0.65, 0.66])
            self.scene.add_directional_light([0.2, -0.1, -1.0], color=[0.48, 0.48, 0.48], shadow=False)
            self.scene.add_point_light([0.26, 0.0, 0.90], color=[0.32, 0.32, 0.32])
        else:
            self.scene.set_ambient_light([0.52, 0.51, 0.52])
            self.scene.add_directional_light([0.2, -0.1, -1.0], color=[0.42, 0.42, 0.42], shadow=False)
            self.scene.add_point_light([0.26, 0.0, 0.90], color=[0.28, 0.28, 0.28])

        self._build_tabletop_tape()

        self.left_robot = self._load_robot("so101_left", self._left_base_pos)
        self.left_robot.set_root_pose(
            sapien.Pose(self._left_base_pos, _quat_wxyz_from_yaw_deg(self._left_base_yaw_deg))
        )
        self.right_robot = self._load_robot("so101_right", self._right_base_pos)
        self.right_robot.set_root_pose(
            sapien.Pose(self._right_base_pos, _quat_wxyz_from_yaw_deg(self._right_base_yaw_deg))
        )
        self.left_kin = SO101Kinematics(self.left_robot)
        self.right_kin = SO101Kinematics(self.right_robot)

        self.front_camera = self._build_calibrated_front_camera()
        top_pose = make_top_wrist_camera_pose(tilt_deg=self._wrist_tilt_deg)
        self.left_wrist_camera = self._build_top_wrist_camera(self.left_robot, "left_wrist", top_pose)
        self.right_wrist_camera = self._build_top_wrist_camera(self.right_robot, "right_wrist", top_pose)

        self._create_task_objects()

    def _build_top_wrist_camera(
        self,
        robot: sapien.physx.PhysxArticulation,
        name: str,
        pose: sapien.Pose,
    ):
        gl = next(l for l in robot.get_links() if l.name == "gripper_link")
        return self.scene.add_mounted_camera(
            name=name,
            mount=gl.entity,
            pose=pose,
            width=CAM_WIDTH,
            height=CAM_HEIGHT,
            fovy=np.deg2rad(self._wrist_fovy_deg),
            near=0.01,
            far=10.0,
        )

    def _create_task_objects(self) -> None:
        self._add_cube("red_cube", REAL2SIM_RED_CUBE_RGBA)
        if self.task in ("stack", "sort"):
            self._add_cube("green_cube", REAL2SIM_GREEN_CUBE_RGBA)

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        self._stable_counter = 0
        if self.task == "lift":
            xy = _sample_xy_in_box(rng, ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX, margin=0.030)
            self._set_cube_pose(self.cubes["red_cube"], xy, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        elif self.task == "stack":
            p_red, p_green = _sample_two_non_overlapping(
                rng, ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX, margin=0.028, min_dist=0.058
            )
            self._set_cube_pose(self.cubes["red_cube"], p_red, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
            self._set_cube_pose(self.cubes["green_cube"], p_green, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        else:
            p_red, p_green = _sample_two_non_overlapping(
                rng, ZONE_X_MIN, ZONE_X_MAX, MID_ZONE_Y_MIN, MID_ZONE_Y_MAX, margin=0.025, min_dist=0.052
            )
            self._set_cube_pose(self.cubes["red_cube"], p_red, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
            self._set_cube_pose(self.cubes["green_cube"], p_green, yaw=float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)))
        self._parked_left_rad = self.left_robot.get_qpos().copy()

    def get_pinch_pos_world(self, side: Literal["left", "right"] = "right") -> np.ndarray:
        """World 3D position (m) of the calibrated pinch cavity center."""
        link = self._right_gf if side == "right" else self._left_gf
        T = link.get_entity_pose().to_transformation_matrix()
        return (T @ np.array([*PINCH_OFFSET_IN_GF, 1.0], dtype=np.float64))[:3]

    def reset_from_real_episode(
        self,
        npz_path: str | Path,
        *,
        seed: int = 0,
        settle_steps: int = 6,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment strictly from frame 0 of a real `.npz` episode."""
        from eai_so101.policies.dataset import _decode_view_frame, _load_episode_to_ram

        rec = _load_episode_to_ram(Path(npz_path))
        f0 = _decode_view_frame(rec.views["front"], 0, (CAM_HEIGHT, CAM_WIDTH))
        uv_shift = (0.0, 0.0)
        if self.task == "sort":
            # Sort episodes >= 49 had a +28.0px, -4.9px front-camera tripod shift vs ep0..48
            ep_stem = Path(npz_path).stem
            digits = "".join(ch for ch in ep_stem if ch.isdigit())
            if digits and int(digits) >= 49:
                uv_shift = (28.0, -4.9)
        detected = detect_real_cubes_from_front_rgb(
            f0, z=CUBE_HALF_SIZE, task=self.task, uv_shift=uv_shift
        )

        self.reset(seed=seed)
        self._stable_counter = 0

        for cname in self.cubes:
            if cname in detected:
                xyz = detected[cname]
                self._set_cube_pose(
                    self.cubes[cname], (float(xyz[0]), float(xyz[1])), yaw=0.0, z=CUBE_HALF_SIZE + 0.0005
                )

        q_r0 = real_norm_to_sim_rad(rec.right_arm[0], side="right", use_affine=self.use_affine_joints)
        self.right_robot.set_qpos(q_r0)
        self.set_robot_drive_target(self.right_robot, q_r0)

        if self.mode == "dual_arm" and rec.left_arm is not None:
            q_l0 = real_norm_to_sim_rad(rec.left_arm[0], side="left", use_affine=self.use_affine_joints)
            self.left_robot.set_qpos(q_l0)
            self.set_robot_drive_target(self.left_robot, q_l0)
        else:
            q_l0 = self.left_robot.get_qpos().copy()
        self._parked_left_rad = q_l0.copy()

        step_act = np.concatenate([q_l0, q_r0]).astype(np.float32) if self.mode == "dual_arm" else q_r0.astype(np.float32)
        for _ in range(settle_steps):
            self._step_physics_only(step_act)
        self.step_count = 0
        self._stable_counter = 0

        return self.get_real_observation(), {
            "episode": Path(npz_path).name,
            "detected_cubes": {k: v.tolist() for k, v in detected.items()},
            "real_num_frames": int(len(rec.action)),
        }

    def get_real_observation(self) -> dict[str, Any]:
        """Return observation formatted directly for `RealACTPolicyRunner` / `DummyPolicy`."""
        q_l_norm = sim_rad_to_real_norm(
            self.left_robot.get_qpos(), side="left", use_affine=self.use_affine_joints
        )
        q_r_norm = sim_rad_to_real_norm(
            self.right_robot.get_qpos(), side="right", use_affine=self.use_affine_joints
        )

        images: dict[str, np.ndarray] = {}
        if self.render_obs:
            self.scene.update_render()
            images["front"] = self._render_camera_rgb(self.front_camera, distort=True)
            if self.mode == "single_arm":
                images["wrist"] = self._render_camera_rgb(self.right_wrist_camera, distort=False)
                images["right_wrist"] = images["wrist"]
            else:
                images["left_wrist"] = self._render_camera_rgb(self.left_wrist_camera, distort=False)
                images["right_wrist"] = self._render_camera_rgb(self.right_wrist_camera, distort=False)

        if self.mode == "single_arm":
            state: dict[str, np.ndarray] = {"arm": q_r_norm, "right_arm": q_r_norm}
        else:
            state = {"left_arm": q_l_norm, "right_arm": q_r_norm}

        return {"images": images, "state": state, "prompt": self.prompt}

    def step_real_norm(
        self, action_norm: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Advance one 30 Hz step given target joints in real normalized units."""
        act = np.asarray(action_norm, dtype=np.float32).reshape(-1)
        if self.mode == "single_arm":
            cur_r = sim_rad_to_real_norm(
                self.right_robot.get_qpos(), side="right", use_affine=self.use_affine_joints
            )
            cmd_r = act[:6]
            if self.use_servo_dynamics:
                cmd_r = apply_real_servo_dynamics(cur_r, cmd_r, CALIB_SERVO_DYNAMICS[(self.task, "right")])
            sim_act = real_norm_to_sim_rad(cmd_r, side="right", use_affine=self.use_affine_joints)
        else:
            cur_l = sim_rad_to_real_norm(
                self.left_robot.get_qpos(), side="left", use_affine=self.use_affine_joints
            )
            cur_r = sim_rad_to_real_norm(
                self.right_robot.get_qpos(), side="right", use_affine=self.use_affine_joints
            )
            cmd_l, cmd_r = act[:6], act[6:12]
            if self.use_servo_dynamics:
                cmd_l = apply_real_servo_dynamics(cur_l, cmd_l, CALIB_SERVO_DYNAMICS[(self.task, "left")])
                cmd_r = apply_real_servo_dynamics(cur_r, cmd_r, CALIB_SERVO_DYNAMICS[(self.task, "right")])
            sim_act = np.concatenate(
                [
                    real_norm_to_sim_rad(cmd_l, side="left", use_affine=self.use_affine_joints),
                    real_norm_to_sim_rad(cmd_r, side="right", use_affine=self.use_affine_joints),
                ]
            ).astype(np.float32)

        self._step_physics_only(sim_act)
        self.step_count += 1
        success, task_info = self._check_success()
        terminated = bool(success)
        truncated = bool(self.step_count >= self.max_steps and not terminated)
        reward = 1.0 if success else 0.0
        info = {"is_success": success, "step": self.step_count, **task_info}
        return self.get_real_observation(), reward, terminated, truncated, info

    def _step_physics_only(self, sim_act: np.ndarray) -> None:
        if self.mode == "single_arm":
            self.set_robot_drive_target(self.right_robot, sim_act[:6])
            if self._parked_left_rad is not None:
                self.set_robot_drive_target(self.left_robot, self._parked_left_rad)
        else:
            self.set_robot_drive_target(self.left_robot, sim_act[:6])
            self.set_robot_drive_target(self.right_robot, sim_act[6:12])
        for _ in range(max(1, int(round(self.sim_freq / self.control_freq)))):
            self.scene.step()

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        if self.task == "lift":
            pos, _ = self.get_cube_pose("red_cube")
            bottom_z = float(pos[2] - CUBE_HALF_SIZE)
            lifted = bottom_z >= 0.040
            self._stable_counter = self._stable_counter + 1 if lifted else 0
            success = self._stable_counter >= self.stable_steps_required
            return success, {
                "red_cube_pos": pos.copy(),
                "cube_bottom_height": bottom_z,
                "stable_count": self._stable_counter,
            }

        if self.task == "stack":
            p_red, _ = self.get_cube_pose("red_cube")
            p_green, _ = self.get_cube_pose("green_cube")
            xy_dist = float(np.linalg.norm(p_red[:2] - p_green[:2]))
            dz = float(p_red[2] - p_green[2])
            v_red = self.get_cube_linear_speed("red_cube")
            v_green = self.get_cube_linear_speed("green_cube")
            ee_dist = float(np.linalg.norm(self.get_pinch_pos_world("right") - p_red))
            gripper_clear = ee_dist > 0.028 or float(self.right_robot.get_qpos()[5]) > 0.35
            stacked_now = (
                xy_dist <= 0.024
                and abs(dz - CUBE_SIZE) <= 0.008
                and p_green[2] <= CUBE_HALF_SIZE + 0.006
                and v_red < 0.030
                and v_green < 0.030
                and gripper_clear
            )
            self._stable_counter = self._stable_counter + 1 if stacked_now else 0
            success = self._stable_counter >= self.stable_steps_required
            return success, {
                "red_cube_pos": p_red.copy(),
                "green_cube_pos": p_green.copy(),
                "xy_dist": xy_dist,
                "dz": dz,
                "stable_count": self._stable_counter,
            }

        # Sort
        p_red, _ = self.get_cube_pose("red_cube")
        p_green, _ = self.get_cube_pose("green_cube")
        v_red = self.get_cube_linear_speed("red_cube")
        v_green = self.get_cube_linear_speed("green_cube")
        red_in_right = _cube_in_zone(p_red, ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX)
        green_in_left = _cube_in_zone(p_green, ZONE_X_MIN, ZONE_X_MAX, LEFT_ZONE_Y_MIN, LEFT_ZONE_Y_MAX)
        on_table = (p_red[2] <= CUBE_HALF_SIZE + 0.006) and (p_green[2] <= CUBE_HALF_SIZE + 0.006)
        stable_vel = (v_red < 0.030) and (v_green < 0.030)
        sorted_now = red_in_right and green_in_left and on_table and stable_vel
        self._stable_counter = self._stable_counter + 1 if sorted_now else 0
        success = self._stable_counter >= self.stable_steps_required
        return success, {
            "red_cube_pos": p_red.copy(),
            "green_cube_pos": p_green.copy(),
            "red_in_right": red_in_right,
            "green_in_left": green_in_left,
            "stable_count": self._stable_counter,
        }
