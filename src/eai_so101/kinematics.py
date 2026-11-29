"""5-DoF top-down inverse kinematics for SO-101 using SAPIEN's Pinocchio model.

Because SO-101 has 5 arm joints (shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll), a generic 6-DoF IK target can easily be infeasible.
For top-down manipulation, however, constraining:
  1. TCP position p = (x, y, z)                    [3 DoF]
  2. Gripper approach axis gf_z = (0, 0, -1)       [2 DoF]
  3. (Optional) Jaw yaw around world Z             [+1 DoF via wrist_roll]
is naturally matched to the 5-DoF kinematic chain (pan sets the arm plane,
lift/elbow/wrist_flex set (r, z, pitch), and wrist_roll sets jaw yaw).
"""

from __future__ import annotations

import numpy as np
import sapien

from eai_so101.constants import JOINT_LOWER, JOINT_UPPER


class SO101Kinematics:
    """Fast Pinocchio-backed FK and 5-DoF top-down IK for a single SO-101 arm."""

    def __init__(
        self,
        robot: sapien.physx.PhysxArticulation,
        ee_link_name: str = "gripper_frame_link",
    ) -> None:
        self.robot = robot
        self.pm = robot.create_pinocchio_model()
        links = robot.get_links()
        self.ee_link_idx = next(i for i, l in enumerate(links) if l.name == ee_link_name)
        self.base_pose = robot.get_root_pose()
        self.base_mat = self.base_pose.to_transformation_matrix()
        self.base_mat_inv = np.linalg.inv(self.base_mat)
        self.q_lower = JOINT_LOWER[:5].copy()
        self.q_upper = JOINT_UPPER[:5].copy()

    def _world_to_base_pos(self, pos_world: np.ndarray) -> np.ndarray:
        p = np.asarray(pos_world, dtype=np.float64)
        return (self.base_mat_inv[:3, :3] @ p) + self.base_mat_inv[:3, 3]

    def _base_to_world_mat(self, T_base: np.ndarray) -> np.ndarray:
        return self.base_mat @ T_base

    def fk_world(self, qpos: np.ndarray) -> np.ndarray:
        """Return 4x4 world transform of `gripper_frame_link`."""
        q6 = np.zeros(6, dtype=np.float64)
        q6[: len(qpos)] = qpos
        self.pm.compute_forward_kinematics(q6)
        T_base = self.pm.get_link_pose(self.ee_link_idx).to_transformation_matrix()
        return self._base_to_world_mat(T_base)

    def solve_top_down_ik(
        self,
        target_pos_world: np.ndarray,
        jaw_yaw_world: float | None = None,
        q_init: np.ndarray | None = None,
        pitch_tilt_rad: float = 0.0,
        max_iters: int = 80,
        pos_tol: float = 1e-3,
        ori_tol: float = 2e-2,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Solve 5-DoF top-down IK in world coordinates.

        Args:
            target_pos_world: Desired 3D position of `gripper_frame_link` in world frame.
            jaw_yaw_world: Optional desired world yaw (rad) for the gripper's local +Y axis
                (the jaw-closing plane normal). If None, wrist_roll stays near q_init[4] (0).
            q_init: Optional 5- or 6-element initial guess.
            pitch_tilt_rad: Optional slight tilt away from vertical (rad) if reaching far points.
            max_iters: Maximum damped least-squares iterations.

        Returns:
            (q5, success, pos_err_m, axis_err_rad)
        """
        p_des_base = self._world_to_base_pos(target_pos_world)

        # Desired approach direction (gripper_frame_link +Z) in base frame: straight down -Z
        # If pitch_tilt_rad != 0, tilt outward along arm azimuth in base frame.
        az = float(np.arctan2(p_des_base[1], max(p_des_base[0], 1e-4)))
        z_des_base = np.array(
            [
                np.sin(pitch_tilt_rad) * np.cos(az),
                np.sin(pitch_tilt_rad) * np.sin(az),
                -np.cos(pitch_tilt_rad),
            ],
            dtype=np.float64,
        )
        z_des_base /= np.linalg.norm(z_des_base)

        # Build smart seed list: user q_init (if given) + analytic azimuth seed
        pan_seed = np.clip(-az, self.q_lower[0], self.q_upper[0])
        seeds: list[np.ndarray] = []
        if q_init is not None:
            seeds.append(np.clip(np.asarray(q_init[:5], dtype=np.float64), self.q_lower, self.q_upper))
        seeds.append(np.clip(np.array([pan_seed, 0.2, 0.6, 0.8, 0.0]), self.q_lower, self.q_upper))
        seeds.append(np.clip(np.array([pan_seed, -0.3, 1.0, 0.9, 0.0]), self.q_lower, self.q_upper))
        seeds.append(np.clip(np.array([pan_seed, 0.7, 0.2, 0.7, 0.0]), self.q_lower, self.q_upper))

        best_q = seeds[0].copy()
        best_cost = np.inf
        best_perr = np.inf
        best_oerr = np.inf

        for seed in seeds:
            q6 = np.zeros(6, dtype=np.float64)
            q6[:5] = seed
            lam = 1e-3

            for _ in range(max_iters):
                self.pm.compute_forward_kinematics(q6)
                T = self.pm.get_link_pose(self.ee_link_idx).to_transformation_matrix()
                p_cur = T[:3, 3]
                z_cur = T[:3, 2]

                ep = p_des_base - p_cur
                # Angular error aligning z_cur -> z_des_base (pure 2-DoF axis alignment)
                cross_z = np.cross(z_cur, z_des_base)
                dot_z = float(np.clip(np.dot(z_cur, z_des_base), -1.0, 1.0))
                axis_angle = float(np.arccos(dot_z))
                if np.linalg.norm(cross_z) > 1e-9:
                    ew = cross_z / np.linalg.norm(cross_z) * axis_angle
                else:
                    ew = np.zeros(3)

                perr = float(np.linalg.norm(ep))
                oerr = axis_angle

                # Geometric Jacobian of the link origin expressed in base frame (LOCAL_WORLD_ALIGNED):
                # Pinocchio's local=True gives exact link-origin linear & angular vel in link frame;
                # rotating both blocks by R gives exact dp/dq and d(theta)/dq in base frame.
                self.pm.compute_full_jacobian(q6)
                J_local = self.pm.get_link_jacobian(self.ee_link_idx, local=True)[:, :5]
                R_ee = T[:3, :3]
                J_full = np.vstack([R_ee @ J_local[:3, :], R_ee @ J_local[3:, :]])

                if jaw_yaw_world is not None:
                    # Also align gripper_frame_link +X projected onto XY with desired yaw
                    # Convert desired yaw direction to base frame
                    x_des_world = np.array([np.cos(jaw_yaw_world), np.sin(jaw_yaw_world), 0.0])
                    x_des_base = self.base_mat_inv[:3, :3] @ x_des_world
                    # Remove component along z_des_base
                    x_des_base = x_des_base - np.dot(x_des_base, z_des_base) * z_des_base
                    norm_x = np.linalg.norm(x_des_base)
                    if norm_x > 1e-6:
                        x_des_base /= norm_x
                        x_cur = T[:3, 0]
                        x_cur_proj = x_cur - np.dot(x_cur, z_cur) * z_cur
                        if np.linalg.norm(x_cur_proj) > 1e-6:
                            x_cur_proj /= np.linalg.norm(x_cur_proj)
                            sin_yaw = float(np.dot(np.cross(x_cur_proj, x_des_base), z_cur))
                            cos_yaw = float(np.clip(np.dot(x_cur_proj, x_des_base), -1.0, 1.0))
                            yaw_err = float(np.arctan2(sin_yaw, cos_yaw))
                            ew = ew + yaw_err * z_cur

                if perr < pos_tol and oerr < ori_tol and (jaw_yaw_world is None or np.linalg.norm(ew) < ori_tol):
                    break

                # Weighted DLS step (prioritize exact position, then vertical axis)
                W = np.diag([10.0, 10.0, 10.0, 1.5, 1.5, 1.5])
                err = np.concatenate([ep, ew])
                Jw = W @ J_full
                ew_vec = W @ err
                H = Jw.T @ Jw + (lam ** 2) * np.eye(5)
                dq = np.linalg.solve(H, Jw.T @ ew_vec)

                # Step-size cap for stability
                max_step = 0.25
                nrm = float(np.linalg.norm(dq))
                if nrm > max_step:
                    dq = dq * (max_step / nrm)

                q6[:5] = np.clip(q6[:5] + dq, self.q_lower, self.q_upper)

            self.pm.compute_forward_kinematics(q6)
            T = self.pm.get_link_pose(self.ee_link_idx).to_transformation_matrix()
            perr = float(np.linalg.norm(p_des_base - T[:3, 3]))
            oerr = float(np.arccos(np.clip(np.dot(T[:3, 2], z_des_base), -1.0, 1.0)))
            cost = perr * 100.0 + oerr
            if cost < best_cost:
                best_cost = cost
                best_q = q6[:5].copy()
                best_perr = perr
                best_oerr = oerr

            if best_perr < pos_tol and best_oerr < ori_tol:
                break

        success = (best_perr <= max(pos_tol * 3.0, 0.004)) and (best_oerr <= max(ori_tol * 3.0, 0.08))
        return best_q, success, best_perr, best_oerr
