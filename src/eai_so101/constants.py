"""Physical layout, camera parameters, and SO-101 robot constants.

Coordinate convention (right-handed, meters):
- Origin (0, 0, 0): tabletop surface at front-center of the 60 cm workspace.
- +X: away from robot bases toward the far edge of the table (0.0 to 0.60 m).
- +Y: to the robot's LEFT (+0.30 m is outer-left table edge; -0.30 m is the
      central black seam dividing the table into 60.0 cm / 58.2 cm halves).
- +Z: vertically upward from the tabletop.

All dimensions match Figure 2 and Section 3 of `track1_realworld_details.pdf`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
REF_SCRIPTS_DIR = REPO_ROOT / "course_materials" / "track1_reference_scripts"
SO101_URDF_PATH = REF_SCRIPTS_DIR / "assets" / "SO101" / "so101.urdf"
SO101_SRDF_PATH = REF_SCRIPTS_DIR / "assets" / "SO101" / "so101.srdf"
REAL_FRONT_IMAGE_PATH = REF_SCRIPTS_DIR / "examples" / "front_camera.png"

# --- Tabletop geometry (meters) ---
TAPE_WIDTH = 0.018
TAPE_HEIGHT = 0.0006  # thin visual tape, no collision

ZONE_X_MIN = 0.168  # 15.0 cm front margin + 1.8 cm near tape
ZONE_X_MAX = 0.332  # ZONE_X_MIN + 16.4 cm zone height

# Y bounds (robot's left is +Y, robot's right is -Y)
# Derived from Figure 2: 2.0 cm outer margin, 1.8 cm tapes, 16.6 / 15.6 / 16.6 cm zones
LEFT_ZONE_Y_MIN = 0.096
LEFT_ZONE_Y_MAX = 0.262

MID_ZONE_Y_MIN = -0.078
MID_ZONE_Y_MAX = 0.078

RIGHT_ZONE_Y_MIN = -0.262
RIGHT_ZONE_Y_MAX = -0.096

ZONES: dict[str, tuple[float, float, float, float]] = {
    "left": (ZONE_X_MIN, ZONE_X_MAX, LEFT_ZONE_Y_MIN, LEFT_ZONE_Y_MAX),
    "middle": (ZONE_X_MIN, ZONE_X_MAX, MID_ZONE_Y_MIN, MID_ZONE_Y_MAX),
    "right": (ZONE_X_MIN, ZONE_X_MAX, RIGHT_ZONE_Y_MIN, RIGHT_ZONE_Y_MAX),
}

# Tape center lines
NEAR_TAPE_X = 0.159
FAR_TAPE_X = 0.341
OUTER_LEFT_TAPE_Y = 0.271
MID_LEFT_TAPE_Y = 0.087
MID_RIGHT_TAPE_Y = -0.087
OUTER_RIGHT_TAPE_Y = -0.271
TABLE_SEAM_Y = -0.300

# --- Robot base poses (meters) ---
# Figure 2: base box width 11.0 cm, 6.4 cm from each outer edge -> center at +/- 0.181 m.
# Base URDF extends x in [-0.031, +0.0644], z_min = -0.0024.
# Placing base at x = 0.045 keeps it well inside the 15.0 cm front margin.
ROBOT_BASE_X = 0.045
ROBOT_BASE_Z = 0.0024
LEFT_ARM_BASE_POS = np.array([ROBOT_BASE_X, 0.181, ROBOT_BASE_Z], dtype=np.float64)
RIGHT_ARM_BASE_POS = np.array([ROBOT_BASE_X, -0.181, ROBOT_BASE_Z], dtype=np.float64)
ROBOT_BASE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # facing +X

# --- Cube geometry ---
CUBE_SIZE = 0.030
CUBE_HALF_SIZE = CUBE_SIZE / 2.0
CUBE_MASS = 0.020  # ~20 g wooden 3 cm block

# --- SO-101 joints ---
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

JOINT_LOWER = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385, -0.174533], dtype=np.float64)
JOINT_UPPER = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121, 1.74533], dtype=np.float64)

# Safe tucked resting posture (visible at top corners of front camera, clear of zones)
ARM_HOME_QPOS = np.array([0.0, -1.05, 1.15, 1.15, 0.0, 0.0], dtype=np.float64)

# Gripper angles (radians)
# Measured jaw gap in URDF: g=0.00 -> 1.58 cm, g=0.40 -> 4.62 cm (3.0 cm cube ~ 0.19 rad)
GRIPPER_OPEN = 0.65
GRIPPER_WIDE_OPEN = 0.90
GRIPPER_CLOSED = 0.08

# --- Camera calibration (from track1_realworld_details.pdf Section 3.3 & distort.py) ---
CAM_WIDTH = 640
CAM_HEIGHT = 480
WRIST_CAM_FOVY_DEG = 50.0

FRONT_CAM_FOVX_DEG = 117.12
FRONT_CAM_FOVY_DEG = 73.63
# Figure 2: x = 26.0 cm from front edge, 31.6 cm from left edge -> y = 0.300 - 0.316 = -0.016 m
FRONT_CAM_POS = np.array([0.260, -0.016, 0.407], dtype=np.float64)
# SAPIEN camera local frame: +X forward (optical axis), +Y left, +Z up.
# Looking straight down (-Z_world) with robot arms at top of image (+Z_cam = -X_world)
# and table seam (y = -0.30) on left of image (+Y_cam = -Y_world), matching examples/front_camera.png.
FRONT_CAM_ROT = np.array(
    [
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

FRONT_CAM_MTX = np.array(
    [
        [570.21740069, 0.0, 327.45975405],
        [0.0, 570.1797441, 260.83642155],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
FRONT_CAM_DIST = np.array(
    [-0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312],
    dtype=np.float64,
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    mode: str  # "single_arm" or "dual_arm"
    prompt: str
    max_steps: int
    stable_steps: int


TASK_SPECS: dict[str, TaskSpec] = {
    "lift": TaskSpec(
        name="lift",
        mode="single_arm",
        prompt="Lift the red cube at least 5 cm above the tabletop using the right arm.",
        max_steps=160,
        stable_steps=5,
    ),
    "stack": TaskSpec(
        name="stack",
        mode="single_arm",
        prompt="Stack the red cube squarely on top of the green cube using the right arm.",
        max_steps=260,
        stable_steps=10,
    ),
    "sort": TaskSpec(
        name="sort",
        mode="dual_arm",
        prompt="Sort the red cube into the right zone and the green cube into the left zone.",
        max_steps=380,
        stable_steps=10,
    ),
}
