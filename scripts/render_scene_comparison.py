"""Render publication-quality comparison figures of the simulated scene vs real setup.

Produces:
- Individual PNGs (sim front raw, sim front distorted, sim right wrist, sim Sort initial)
- Composite 2x2 figure suitable for Figure 1 of the mid-term report:
  (a) Real front camera (`examples/front_camera.png`)
  (b) Simulated front camera with lens distortion (single cube in middle, matching real photo)
  (c) Simulated right wrist camera (facing red cube in right zone)
  (d) Simulated Sort task initial state (distorted front camera)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tyro

from eai_so101.constants import REAL_FRONT_IMAGE_PATH
from eai_so101.envs.tasks import LiftEnv, SortEnv


def main(
    out_dir: str = "outputs/figures",
    rt_spp: int = 32,
    seed: int = 0,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load real front camera reference photo
    real_front = np.asarray(Image.open(REAL_FRONT_IMAGE_PATH).convert("RGB"))

    # 2. Render Lift env (also place red cube at middle center once to match real photo directly)
    lift_env = LiftEnv(render_obs=True, rt_spp=rt_spp)
    lift_env.reset(seed=seed)

    # Pose matching examples/front_camera.png: single red cube in middle zone center
    lift_env._set_cube_pose(lift_env.cubes["red_cube"], (0.250, 0.000), yaw=0.0)
    for _ in range(10):
        lift_env._balance_passive_forces()
        lift_env.scene.step()
    views_match = lift_env.render_all_views()

    # Reset back to Lift initial state (red cube in right zone) and capture wrist camera
    # at a genuine pre-grasp hover posture directly above the red cube (z = 0.145 m).
    lift_env.reset(seed=seed)
    lift_env._set_cube_pose(lift_env.cubes["red_cube"], (0.260, -0.175), yaw=0.2)
    q_look, ok, _, _ = lift_env.right_kin.solve_top_down_ik(
        np.array([0.237, -0.175, 0.145]),
        jaw_yaw_world=np.pi,
        pitch_tilt_rad=0.0,
        q_init=lift_env.right_robot.get_qpos(),
    )
    if ok:
        q6 = np.concatenate([q_look, [0.65]])
        lift_env.right_robot.set_qpos(q6)
        lift_env.set_robot_drive_target(lift_env.right_robot, q6)
        lift_env.scene.step()
        lift_env.scene.update_render()
        # Project red cube and nudge it to exact wrist-camera center (u=320, v=240)
        K = lift_env.right_wrist_camera.get_intrinsic_matrix()
        ext = lift_env.right_wrist_camera.get_extrinsic_matrix()
        T_c2w = np.linalg.inv(np.vstack([ext, [0.0, 0.0, 0.0, 1.0]]))
        # Ray through optical center in OpenCV camera coords (+Z forward)
        p_cam = T_c2w[:3, 3]
        d_cam = T_c2w[:3, 2]
        if abs(d_cam[2]) > 1e-3:
            t_hit = (0.015 - p_cam[2]) / d_cam[2]
            if t_hit > 0:
                hit = p_cam + t_hit * d_cam
                lift_env._set_cube_pose(lift_env.cubes["red_cube"], (float(hit[0]), float(hit[1])), yaw=0.2)
                lift_env.scene.step()
    views_lift = lift_env.render_all_views()

    # 3. Render Sort initial state (two cubes in middle zone, both arms at home)
    sort_env = SortEnv(render_obs=True, rt_spp=rt_spp)
    sort_env.reset(seed=seed)
    views_sort = sort_env.render_all_views()

    # Save individual images
    Image.fromarray(views_match["front"]).save(out_path / "sim_front_distorted.png")
    Image.fromarray(views_match["front_raw"]).save(out_path / "sim_front_raw.png")
    Image.fromarray(views_lift["right_wrist"]).save(out_path / "sim_right_wrist.png")
    Image.fromarray(views_sort["front"]).save(out_path / "sim_sort_initial.png")

    # Build clean 1x4 horizontal figure for 2-page NeurIPS report (compact height!)
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.8), dpi=220)
    panels = [
        (real_front, "(a) Real front camera"),
        (views_match["front"], "(b) Sim front (distorted)"),
        (views_lift["right_wrist"], "(c) Sim right wrist"),
        (views_sort["front"], "(d) Sim Sort initial"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, pad=4)
        ax.axis("off")

    plt.tight_layout(pad=0.4, w_pad=0.5)
    composite_path = out_path / "scene_comparison.png"
    fig.savefig(composite_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved scene comparison figure to {composite_path}")


if __name__ == "__main__":
    tyro.cli(main)
