"""Base Gymnasium SAPIEN environment reproducing the Track 1 SO-101 tabletop setup.

Features:
- Dual SO-101 arms loaded from the official URDF at Figure 2 base positions.
- Exact tabletop layout: 3 taped zones (16.6 / 15.6 / 16.6 cm x 16.4 cm), 1.8 cm black tape,
  and the central table dividing seam.
- Headless Vulkan rendering (supports ray-tracing with automatic OptiX denoising when available,
  as well as default rasterization when `ray_tracing=False`).
- Calibrated front camera at 40.7 cm with precomputed OpenCV barrel distortion remap, plus
  mounted wrist cameras (640x480, FOVy=50 deg) on each arm's `camera_link`.
- Target joint position control matching real-robot control constraints.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import cv2
import gymnasium as gym
import numpy as np
import sapien
from sapien.pysapien.render import RenderCameraComponent

from eai_so101.constants import (
    ARM_HOME_QPOS,
    CAM_HEIGHT,
    CAM_WIDTH,
    CUBE_HALF_SIZE,
    CUBE_MASS,
    FAR_TAPE_X,
    FRONT_CAM_DIST,
    FRONT_CAM_FOVX_DEG,
    FRONT_CAM_FOVY_DEG,
    FRONT_CAM_MTX,
    FRONT_CAM_POS,
    FRONT_CAM_ROT,
    JOINT_LOWER,
    JOINT_UPPER,
    LEFT_ARM_BASE_POS,
    MID_LEFT_TAPE_Y,
    MID_RIGHT_TAPE_Y,
    NEAR_TAPE_X,
    OUTER_LEFT_TAPE_Y,
    OUTER_RIGHT_TAPE_Y,
    RIGHT_ARM_BASE_POS,
    ROBOT_BASE_QUAT,
    SO101_URDF_PATH,
    TABLE_SEAM_Y,
    TAPE_HEIGHT,
    TAPE_WIDTH,
    WRIST_CAM_FOVY_DEG,
)
from eai_so101.kinematics import SO101Kinematics


_SHADER_CONFIGURED = False


def _configure_sapien_renderer(ray_tracing: bool = True, spp: int = 8, denoiser: str = "optix") -> None:
    global _SHADER_CONFIGURED
    if _SHADER_CONFIGURED:
        return
    if ray_tracing:
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(spp)
        sapien.render.set_ray_tracing_path_depth(3)
        if denoiser and denoiser != "none":
            try:
                sapien.render.set_ray_tracing_denoiser(denoiser)
            except Exception:
                pass
    _SHADER_CONFIGURED = True


def _build_distortion_maps(
    width: int, height: int, mtx: np.ndarray, dist: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute inverse-distortion remap arrays (identical math to scripts/distort.py)."""
    image_size = (width, height)
    new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, image_size, 1.0, image_size)
    new_mtx[0, 2] = width / 2.0
    new_mtx[1, 2] = height / 2.0

    xs = np.arange(width)
    ys = np.arange(height)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32).reshape(-1, 1, 2)
    undistorted_pts = cv2.undistortPoints(points, cameraMatrix=mtx, distCoeffs=dist, R=None, P=new_mtx)
    map_xy = undistorted_pts.reshape(height, width, 2)
    return map_xy[:, :, 0].astype(np.float32), map_xy[:, :, 1].astype(np.float32)


class SO101TabletopBaseEnv(gym.Env):
    """Shared SAPIEN dual-arm tabletop base environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        mode: Literal["single_arm", "dual_arm"] = "single_arm",
        prompt: str = "",
        max_steps: int = 200,
        sim_freq: int = 240,
        control_freq: int = 20,
        render_obs: bool = True,
        apply_distortion: bool = True,
        ray_tracing: bool = True,
        rt_spp: int = 8,
        rt_denoiser: str = "optix",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.prompt = prompt
        self.max_steps = max_steps
        self.sim_freq = sim_freq
        self.control_freq = control_freq
        self.sim_steps_per_action = max(1, sim_freq // control_freq)
        self.render_obs = render_obs
        self.apply_distortion = apply_distortion

        # Ensure NVIDIA Vulkan ICD is used on headless Linux hosts when present
        if "VK_ICD_FILENAMES" not in os.environ and os.path.exists("/etc/vulkan/icd.d/nvidia_icd.json"):
            os.environ["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"

        _configure_sapien_renderer(ray_tracing=ray_tracing, spp=rt_spp, denoiser=rt_denoiser)

        self._mapx, self._mapy = _build_distortion_maps(CAM_WIDTH, CAM_HEIGHT, FRONT_CAM_MTX, FRONT_CAM_DIST)

        # Define Gymnasium spaces aligned with dummy_eval.py
        if self.mode == "single_arm":
            self.action_space = gym.spaces.Box(
                low=JOINT_LOWER.astype(np.float32),
                high=JOINT_UPPER.astype(np.float32),
                dtype=np.float32,
            )
            img_spaces = {
                "front": gym.spaces.Box(0, 255, (CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8),
                "wrist": gym.spaces.Box(0, 255, (CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8),
            }
        elif self.mode == "dual_arm":
            low12 = np.concatenate([JOINT_LOWER, JOINT_LOWER]).astype(np.float32)
            high12 = np.concatenate([JOINT_UPPER, JOINT_UPPER]).astype(np.float32)
            self.action_space = gym.spaces.Box(low=low12, high=high12, dtype=np.float32)
            img_spaces = {
                "front": gym.spaces.Box(0, 255, (CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8),
                "left_wrist": gym.spaces.Box(0, 255, (CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8),
                "right_wrist": gym.spaces.Box(0, 255, (CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8),
            }
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        self.observation_space = gym.spaces.Dict(
            {
                "images": gym.spaces.Dict(img_spaces),
                "state": gym.spaces.Dict(
                    {
                        "left_arm": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
                        "right_arm": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
                    }
                ),
            }
        )

        self.step_count = 0
        self.cubes: dict[str, sapien.Entity] = {}
        self._build_scene()

    def _build_scene(self) -> None:
        self.scene = sapien.Scene()
        self.scene.set_timestep(1.0 / self.sim_freq)

        # Clean light-gray tabletop matching Figure 1 & examples/front_camera.png
        table_mat = sapien.render.RenderMaterial()
        table_mat.base_color = np.array([0.78, 0.78, 0.77, 1.0], dtype=np.float32)
        table_mat.roughness = 0.75
        table_mat.specular = 0.15
        table_phys = self.scene.create_physical_material(
            static_friction=1.0, dynamic_friction=0.9, restitution=0.05
        )
        self.scene.add_ground(0.0, render_material=table_mat, material=table_phys)

        # Balanced laboratory lighting (avoids washing out white table and colored cubes)
        self.scene.set_ambient_light([0.32, 0.32, 0.32])
        self.scene.add_directional_light(
            [0.35, -0.15, -1.0],
            color=[1.15, 1.15, 1.15],
            shadow=True,
            shadow_scale=1.5,
            shadow_map_size=2048,
        )
        self.scene.add_point_light([0.26, 0.0, 0.85], color=[0.35, 0.35, 0.35])

        # Visual-only black electrical tape boundaries (no collision so objects never snag)
        self._build_tabletop_tape()

        # Load both SO-101 arms (always present in the real-world dual-arm cell)
        self.left_robot = self._load_robot("so101_left", LEFT_ARM_BASE_POS)
        self.right_robot = self._load_robot("so101_right", RIGHT_ARM_BASE_POS)
        self.left_kin = SO101Kinematics(self.left_robot)
        self.right_kin = SO101Kinematics(self.right_robot)

        # Build cameras
        self.front_camera = self._build_front_camera()
        self.left_wrist_camera = self._build_wrist_camera(self.left_robot, "left_wrist")
        self.right_wrist_camera = self._build_wrist_camera(self.right_robot, "right_wrist")

        # Subclasses create task-specific cubes
        self._create_task_objects()

    def _add_tape_strip(self, name: str, center_xy: tuple[float, float], size_xy: tuple[float, float]) -> None:
        tape_mat = sapien.render.RenderMaterial()
        tape_mat.base_color = np.array([0.05, 0.05, 0.05, 1.0], dtype=np.float32)
        tape_mat.roughness = 0.8
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[size_xy[0] / 2.0, size_xy[1] / 2.0, TAPE_HEIGHT / 2.0],
            material=tape_mat,
        )
        actor = builder.build_static(name=name)
        actor.set_pose(sapien.Pose([center_xy[0], center_xy[1], TAPE_HEIGHT / 2.0]))

    def _build_tabletop_tape(self) -> None:
        # 2 horizontal zone borders: x = 0.159, x = 0.341, spanning outer-left to outer-right
        horiz_len = (OUTER_LEFT_TAPE_Y - OUTER_RIGHT_TAPE_Y) + TAPE_WIDTH
        self._add_tape_strip("tape_horiz_near", (NEAR_TAPE_X, 0.0), (TAPE_WIDTH, horiz_len))
        self._add_tape_strip("tape_horiz_far", (FAR_TAPE_X, 0.0), (TAPE_WIDTH, horiz_len))

        # 2 outer vertical zone borders (x in [0.150, 0.350])
        outer_v_len = (FAR_TAPE_X - NEAR_TAPE_X) + TAPE_WIDTH
        outer_v_cx = 0.5 * (NEAR_TAPE_X + FAR_TAPE_X)
        self._add_tape_strip("tape_vert_outer_left", (outer_v_cx, OUTER_LEFT_TAPE_Y), (outer_v_len, TAPE_WIDTH))
        self._add_tape_strip("tape_vert_outer_right", (outer_v_cx, OUTER_RIGHT_TAPE_Y), (outer_v_len, TAPE_WIDTH))

        # 2 inner vertical borders (extend down to front edge x=0.0, matching Figure 2 & front_camera.png)
        inner_v_x_max = FAR_TAPE_X + TAPE_WIDTH / 2.0
        self._add_tape_strip(
            "tape_vert_inner_left",
            (inner_v_x_max / 2.0, MID_LEFT_TAPE_Y),
            (inner_v_x_max, TAPE_WIDTH),
        )
        self._add_tape_strip(
            "tape_vert_inner_right",
            (inner_v_x_max / 2.0, MID_RIGHT_TAPE_Y),
            (inner_v_x_max, TAPE_WIDTH),
        )

        # Central table dividing seam at y = -0.300 (visible at left edge of real front_camera.png)
        self._add_tape_strip("tape_table_seam", (0.30, TABLE_SEAM_Y), (0.70, TAPE_WIDTH))

    def _load_robot(self, name: str, base_pos: np.ndarray) -> sapien.physx.PhysxArticulation:
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        robot = loader.load(str(SO101_URDF_PATH))
        robot.set_name(name)
        robot.set_root_pose(sapien.Pose(base_pos, ROBOT_BASE_QUAT))

        # High-friction gripper jaws so 3 cm cubes do not slip out of the 3D-printed jaws
        jaw_phys = self.scene.create_physical_material(
            static_friction=2.0, dynamic_friction=1.8, restitution=0.02
        )
        # Decompose non-convex `Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl` collision on
        # `gripper_link`: SAPIEN's single convex hull bridges across the open jaw cavity.
        # Replace shape 1 with exact fixed-jaw + upper-housing boxes measured from raw STL.
        robot.set_qpos(np.zeros(6, dtype=np.float64))
        gf_link = next(l for l in robot.get_links() if l.name == "gripper_frame_link")
        gl_link = next(l for l in robot.get_links() if l.name == "gripper_link")
        T_gf_in_gl = (
            np.linalg.inv(gl_link.get_entity_pose().to_transformation_matrix())
            @ gf_link.get_entity_pose().to_transformation_matrix()
        )
        gl_shapes = gl_link.get_collision_shapes()
        if len(gl_shapes) > 1:
            gl_shapes[1].set_collision_groups([0, 0, 0, 0])
            for x0, x1, y0, y1, z0, z1 in (
                # Fixed jaw finger: flat inner surface at x_gf = 0.000, tip at z_gf = +0.006
                (0.000, 0.014, -0.008, 0.008, -0.056, 0.006),
                # Upper gripper body + camera mount above the open jaw cavity
                (-0.038, 0.027, -0.089, 0.024, -0.114, -0.060),
            ):
                t_box = np.eye(4, dtype=np.float64)
                t_box[:3, 3] = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0]
                box_shape = sapien.physx.PhysxCollisionShapeBox(
                    [(x1 - x0) / 2.0, (y1 - y0) / 2.0, (z1 - z0) / 2.0], jaw_phys
                )
                box_shape.set_local_pose(sapien.Pose(T_gf_in_gl @ t_box))
                box_shape.set_collision_groups([1, 1, 0, 0])
                gl_link.attach(box_shape)

        for link in robot.get_links():
            if link.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                for shape in link.get_collision_shapes():
                    shape.set_physical_material(jaw_phys)
                    if hasattr(shape, "set_patch_radius"):
                        shape.set_patch_radius(0.01)
                    if hasattr(shape, "set_min_patch_radius"):
                        shape.set_min_patch_radius(0.005)

        # High solver iterations eliminate closed-loop grasp constraint leakage into wrist_flex
        if hasattr(robot, "set_solver_position_iterations"):
            robot.set_solver_position_iterations(32)
        if hasattr(robot, "set_solver_velocity_iterations"):
            robot.set_solver_velocity_iterations(8)

        # Configure joint position PD drives (stiff position-controlled arm, compliant gripper)
        for i, joint in enumerate(robot.get_active_joints()):
            if i < 5:
                joint.set_drive_property(stiffness=1500.0, damping=80.0, force_limit=50.0, mode="force")
            else:
                joint.set_drive_property(stiffness=30.0, damping=5.0, force_limit=1.0, mode="force")

        robot.set_qpos(ARM_HOME_QPOS)
        self.set_robot_drive_target(robot, ARM_HOME_QPOS)
        return robot

    @staticmethod
    def set_robot_drive_target(robot: sapien.physx.PhysxArticulation, qpos: np.ndarray) -> None:
        for joint, target in zip(robot.get_active_joints(), qpos):
            joint.set_drive_target(float(target))

    def _build_front_camera(self) -> RenderCameraComponent:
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
        mat44[:3, :3] = FRONT_CAM_ROT
        mat44[:3, 3] = FRONT_CAM_POS
        cam.set_local_pose(sapien.Pose(mat44))
        return cam

    def _build_wrist_camera(
        self, robot: sapien.physx.PhysxArticulation, name: str
    ) -> RenderCameraComponent:
        cam_link = next(l for l in robot.get_links() if l.name == "camera_link")
        return self.scene.add_mounted_camera(
            name=name,
            mount=cam_link.entity,
            pose=sapien.Pose(np.eye(4)),
            width=CAM_WIDTH,
            height=CAM_HEIGHT,
            fovy=np.deg2rad(WRIST_CAM_FOVY_DEG),
            near=0.01,
            far=10.0,
        )

    def _add_cube(self, name: str, rgba: tuple[float, float, float, float]) -> sapien.Entity:
        mat = sapien.render.RenderMaterial()
        mat.base_color = np.array(rgba, dtype=np.float32)
        mat.roughness = 0.55
        mat.specular = 0.2
        phys = self.scene.create_physical_material(
            static_friction=2.0, dynamic_friction=1.8, restitution=0.02
        )
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(half_size=[CUBE_HALF_SIZE] * 3, material=mat)
        builder.add_box_collision(half_size=[CUBE_HALF_SIZE] * 3, material=phys, density=CUBE_MASS / (0.03 ** 3))
        cube = builder.build(name=name)
        for comp in cube.components:
            if hasattr(comp, "collision_shapes"):
                for shape in comp.collision_shapes:
                    if hasattr(shape, "set_patch_radius"):
                        shape.set_patch_radius(0.01)
                    if hasattr(shape, "set_min_patch_radius"):
                        shape.set_min_patch_radius(0.005)
        self.cubes[name] = cube
        return cube

    def _create_task_objects(self) -> None:
        raise NotImplementedError

    def _reset_task_objects(self, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def _check_success(self) -> tuple[bool, dict[str, Any]]:
        raise NotImplementedError

    def _set_cube_pose(self, cube: sapien.Entity, xy: tuple[float, float], yaw: float = 0.0, z: float = CUBE_HALF_SIZE) -> None:
        q = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
        cube.set_pose(sapien.Pose([xy[0], xy[1], z], q))
        for comp in cube.components:
            if hasattr(comp, "set_linear_velocity"):
                comp.set_linear_velocity(np.zeros(3))
            if hasattr(comp, "set_angular_velocity"):
                comp.set_angular_velocity(np.zeros(3))

    def get_cube_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        p = self.cubes[name].get_pose()
        return np.asarray(p.p, dtype=np.float64), np.asarray(p.q, dtype=np.float64)

    def get_cube_linear_speed(self, name: str) -> float:
        for comp in self.cubes[name].components:
            if hasattr(comp, "get_linear_velocity"):
                return float(np.linalg.norm(comp.get_linear_velocity()))
        return 0.0

    def _render_camera_rgb(self, cam: RenderCameraComponent, distort: bool = False) -> np.ndarray:
        cam.take_picture()
        rgba = cam.get_picture("Color")
        rgb = np.clip(rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
        if distort:
            rgb = cv2.remap(
                rgb,
                self._mapx,
                self._mapy,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        return rgb

    def render_all_views(self) -> dict[str, np.ndarray]:
        """Render undistorted front, distorted front, left wrist, and right wrist RGB images."""
        self.scene.update_render()
        front_raw = self._render_camera_rgb(self.front_camera, distort=False)
        front_dist = cv2.remap(
            front_raw,
            self._mapx,
            self._mapy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return {
            "front_raw": front_raw,
            "front": front_dist,
            "left_wrist": self._render_camera_rgb(self.left_wrist_camera, distort=False),
            "right_wrist": self._render_camera_rgb(self.right_wrist_camera, distort=False),
        }

    def get_observation(self) -> dict[str, Any]:
        left_q = self.left_robot.get_qpos().astype(np.float32)
        right_q = self.right_robot.get_qpos().astype(np.float32)

        images: dict[str, np.ndarray] = {}
        if self.render_obs:
            self.scene.update_render()
            images["front"] = self._render_camera_rgb(self.front_camera, distort=self.apply_distortion)
            if self.mode == "single_arm":
                images["wrist"] = self._render_camera_rgb(self.right_wrist_camera, distort=False)
            else:
                images["left_wrist"] = self._render_camera_rgb(self.left_wrist_camera, distort=False)
                images["right_wrist"] = self._render_camera_rgb(self.right_wrist_camera, distort=False)
        else:
            blank = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
            if self.mode == "single_arm":
                images = {"front": blank, "wrist": blank}
            else:
                images = {"front": blank, "left_wrist": blank, "right_wrist": blank}

        return {
            "images": images,
            "state": {
                "left_arm": left_q,
                "right_arm": right_q,
            },
            "prompt": self.prompt,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0

        for robot in (self.left_robot, self.right_robot):
            robot.set_qpos(ARM_HOME_QPOS)
            robot.set_qvel(np.zeros(6, dtype=np.float64))
            self.set_robot_drive_target(robot, ARM_HOME_QPOS)

        self._reset_task_objects(self.np_random)

        # Settle physics for a few substeps so cubes rest squarely on tabletop
        for _ in range(20):
            self._balance_passive_forces()
            self.scene.step()

        obs = self.get_observation()
        _, info = self._check_success()
        info["step"] = 0
        return obs, info

    def _balance_passive_forces(self) -> None:
        for robot in (self.left_robot, self.right_robot):
            qf = robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
            robot.set_qf(qf)

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        if self.mode == "single_arm":
            assert action.shape == (6,), f"Expected action shape (6,), got {action.shape}"
            target_right = np.clip(action, JOINT_LOWER, JOINT_UPPER)
            self.set_robot_drive_target(self.left_robot, ARM_HOME_QPOS)
            self.set_robot_drive_target(self.right_robot, target_right)
        else:
            assert action.shape == (12,), f"Expected action shape (12,), got {action.shape}"
            target_left = np.clip(action[:6], JOINT_LOWER, JOINT_UPPER)
            target_right = np.clip(action[6:], JOINT_LOWER, JOINT_UPPER)
            self.set_robot_drive_target(self.left_robot, target_left)
            self.set_robot_drive_target(self.right_robot, target_right)

        for _ in range(self.sim_steps_per_action):
            self._balance_passive_forces()
            self.scene.step()

        self.step_count += 1
        success, info = self._check_success()
        terminated = bool(success)
        truncated = bool(self.step_count >= self.max_steps and not terminated)
        reward = 1.0 if terminated else 0.0
        info["success"] = bool(success)
        info["step"] = self.step_count
        return self.get_observation(), reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        self.scene.update_render()
        return self._render_camera_rgb(self.front_camera, distort=self.apply_distortion)
