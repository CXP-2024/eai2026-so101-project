"""Reproducible Real-to-Sim System Identification from `data/real_trajectories/`.

Fits and validates on held-out 80/20 splits:
  1. Per-session right-arm base poses `(x, y, z, yaw)` for Lift, Stack, and Sort
     (capturing ~6-8 mm, 2-4 deg clamp drift between real lab recording sessions),
     plus pooled right-arm and unmoved-cube left-arm base poses via Pinocchio FK.
  2. Per-task, per-arm 30 Hz STS3215 first-order servo tracking `alpha` and static
     gravity `sag` via OLS on `s[t+1] - s[t] = alpha * ((a[t] - sag) - s[t])`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from eai_so101.constants import CAM_HEIGHT, CAM_WIDTH, LEFT_ARM_BASE_POS, RIGHT_ARM_BASE_POS
from eai_so101.envs.longsort import LongSortL1Env
from eai_so101.envs.real2sim import (
    PINCH_OFFSET_IN_GF,
    REAL_NORM_TO_DEG,
    detect_real_cubes_from_front_rgb,
)
from eai_so101.policies.dataset import _decode_view_frame, _load_episode_to_ram

EXCLUDED = {
    "stack": {"episode_0019.npz", "episode_0063.npz"},
    "sort": {"episode_0004.npz", "episode_0029.npz"},
}


def find_first_grasp_t(state: np.ndarray) -> int | None:
    g = state[:, 5]
    open_idx = np.where(g > 32.0)[0]
    if len(open_idx) == 0:
        return None
    for t in range(int(open_idx[0]), len(g) - 10):
        if g[t] > 32.0 and float(np.min(g[t + 1 : t + 18])) < g[t] - 10.0:
            sub = g[t : min(len(g), t + 25)]
            return t + int(np.argmin(sub))
    return None


def fk_pinch_base(kin, q_norm5: np.ndarray, side: str) -> np.ndarray:
    q6 = np.zeros(6, dtype=np.float64)
    q6[:5] = np.deg2rad(q_norm5 * REAL_NORM_TO_DEG[side])
    kin.pm.compute_forward_kinematics(q6)
    T = kin.pm.get_link_pose(kin.ee_link_idx).to_transformation_matrix().astype(np.float64)
    return (T @ np.array([*PINCH_OFFSET_IN_GF, 1.0], dtype=np.float64))[:3]


def fit_base_pose(kin, samples: list[tuple[np.ndarray, np.ndarray]], side: str, init_pos: np.ndarray) -> dict:
    rng = np.random.default_rng(42)
    order = rng.permutation(len(samples))
    samples = [samples[int(i)] for i in order]
    n_tr = int(0.8 * len(samples))
    tr, va = samples[:n_tr], samples[n_tr:]

    def eval_err(p: np.ndarray, data: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        pos, yaw = p[:3], p[3]
        rot = R.from_euler("z", yaw, degrees=True).as_matrix()
        return np.array([pos + rot @ fk_pinch_base(kin, q5, side) - tgt for q5, tgt in data])

    e0 = eval_err(np.concatenate([init_pos, [0.0]]), va)
    res = least_squares(
        lambda p: eval_err(p, tr).ravel(),
        np.concatenate([init_pos, [0.0]]),
        bounds=(
            [init_pos[0] - 0.10, init_pos[1] - 0.10, -0.05, -25.0],
            [init_pos[0] + 0.10, init_pos[1] + 0.10, 0.08, 25.0],
        ),
        diff_step=1e-2,
        loss="soft_l1",
        f_scale=0.01,
    )
    e1 = eval_err(res.x, va)
    return {
        "n_train": n_tr,
        "n_val": len(va),
        "default_val_3d_cm": round(float(np.linalg.norm(e0, axis=1).mean() * 100.0), 2),
        "calib_val_3d_cm": round(float(np.linalg.norm(e1, axis=1).mean() * 100.0), 2),
        "calib_val_xy_cm": round(float(np.linalg.norm(e1[:, :2], axis=1).mean() * 100.0), 2),
        "calib_val_z_cm": round(float(np.abs(e1[:, 2]).mean() * 100.0), 2),
        "base_pos": [round(float(v), 4) for v in res.x[:3]],
        "base_yaw_deg": round(float(res.x[3]), 2),
    }


def fit_servo_dynamics(data_root: Path, max_eps: int = 20) -> dict:
    out: dict = {}
    for task in ("lift", "stack", "sort"):
        eps = [
            p for p in sorted((data_root / task).glob("episode_*.npz"))
            if p.name not in EXCLUDED.get(task, set())
        ][:max_eps]
        sides = ("right",) if task != "sort" else ("left", "right")
        for side in sides:
            alphas, sags, g_mins, g_maxs = [], [], [], []
            for ep in eps:
                rec = _load_episode_to_ram(ep)
                s = (rec.left_arm if side == "left" else rec.right_arm).astype(np.float64)
                a = (rec.action[:, :6] if (task != "sort" or side == "left") else rec.action[:, 6:12]).astype(np.float64)
                g_mins.append(float(a[:, 5].min()))
                g_maxs.append(float(a[:, 5].max()))
                ds = s[1:, :5] - s[:-1, :5]
                err = a[:-1, :5] - s[:-1, :5]
                al, sg = [], []
                for j in range(5):
                    X = np.column_stack([err[:, j], np.ones(len(err))])
                    w, *_ = np.linalg.lstsq(X, ds[:, j], rcond=None)
                    al.append(float(w[0]))
                    sg.append(float(-w[1] / max(w[0], 1e-4)))
                alphas.append(al)
                sags.append(sg)
            out[f"{task}_{side}"] = {
                "alpha": [round(float(x), 3) for x in np.median(alphas, axis=0)],
                "sag": [round(float(x), 2) for x in np.median(sags, axis=0)],
                "grip_cmd_range_pct": [round(float(np.median(g_mins)), 1), round(float(np.median(g_maxs)), 1)],
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Identify Real2Sim kinematic and actuator parameters from real data.")
    ap.add_argument("--data-root", type=Path, default=Path("data/real_trajectories"))
    ap.add_argument("--output-json", type=Path, default=Path("outputs/eval_real2sim/sysid_report.json"))
    args = ap.parse_args()

    env = LongSortL1Env(render_obs=False)
    right_by_task: dict[str, dict] = {}
    for task in ("lift", "stack", "sort"):
        r_samples: list[tuple[np.ndarray, np.ndarray]] = []
        for ep in sorted((args.data_root / task).glob("episode_*.npz")):
            if ep.name in EXCLUDED.get(task, set()):
                continue
            rec = _load_episode_to_ram(ep)
            cubes = detect_real_cubes_from_front_rgb(_decode_view_frame(rec.views["front"], 0, (CAM_HEIGHT, CAM_WIDTH)))
            if "red_cube" not in cubes:
                continue
            tc = find_first_grasp_t(rec.right_arm.astype(np.float64))
            if tc is None:
                continue
            if task == "sort":
                pw = RIGHT_ARM_BASE_POS + fk_pinch_base(env.right_kin, rec.right_arm[tc, :5].astype(np.float64), "right")
                if float(np.linalg.norm(pw[:2] - cubes["red_cube"][:2])) > 0.08:
                    continue
            r_samples.append((rec.right_arm[tc, :5].astype(np.float64), cubes["red_cube"]))
        right_by_task[task] = fit_base_pose(env.right_kin, r_samples, "right", RIGHT_ARM_BASE_POS)

    l_samples: list[tuple[np.ndarray, np.ndarray]] = []
    for ep in sorted((args.data_root / "sort").glob("episode_*.npz")):
        if ep.name in EXCLUDED["sort"]:
            continue
        rec = _load_episode_to_ram(ep)
        sl = rec.left_arm.astype(np.float64)
        tc = find_first_grasp_t(sl)
        if tc is None:
            continue
        c0 = detect_real_cubes_from_front_rgb(_decode_view_frame(rec.views["front"], 0, (CAM_HEIGHT, CAM_WIDTH)))
        cp = detect_real_cubes_from_front_rgb(
            _decode_view_frame(rec.views["front"], max(0, tc - 25), (CAM_HEIGHT, CAM_WIDTH))
        )
        pw0 = LEFT_ARM_BASE_POS + fk_pinch_base(env.left_kin, sl[tc, :5], "left")
        cands = [
            (c0[k], float(np.linalg.norm(pw0[:2] - c0[k][:2])))
            for k in c0
            if k in cp and float(np.linalg.norm(c0[k][:2] - cp[k][:2])) < 0.015
        ]
        if not cands:
            continue
        best_c, best_d = min(cands, key=lambda x: x[1])
        if best_d < 0.08 and pw0[2] < 0.05:
            l_samples.append((sl[tc, :5], best_c))

    report = {
        "right_arm_kinematics_by_task": right_by_task,
        "left_arm_kinematics": fit_base_pose(env.left_kin, l_samples, "left", LEFT_ARM_BASE_POS),
        "servo_dynamics": fit_servo_dynamics(args.data_root),
    }
    env.close()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
