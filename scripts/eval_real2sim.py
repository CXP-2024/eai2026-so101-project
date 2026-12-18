"""Evaluate Real State Replay, Real Action Replay, and Zero-Shot Real Policies in `CalibratedSO101Real2SimEnv`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eai_so101.constants import CUBE_HALF_SIZE
from eai_so101.envs.real2sim import CalibratedSO101Real2SimEnv
from eai_so101.policies.dataset import _load_episode_to_ram
from eai_so101.policies.eval_interface import RealACTPolicyRunner

EXCLUDED = {
    "stack": {"episode_0019.npz", "episode_0063.npz"},
    "sort": {"episode_0004.npz", "episode_0029.npz"},
}

DEFAULT_MAX_STEPS = {"lift": 260, "stack": 360, "sort": 440}


def _discover_v2_checkpoints(task: str, runs_dir: Path) -> list[str]:
    found = sorted(str(p) for p in runs_dir.glob(f"real_act_{task}_v2_full_s*/best.pt"))
    if not found:
        raise FileNotFoundError(f"No v2_full checkpoints found for task={task!r} under {runs_dir}")
    return found


def _evaluate_episode_replay(
    env: CalibratedSO101Real2SimEnv, ep_path: Path, seed: int, use_state: bool = False
) -> dict[str, Any]:
    rec = _load_episode_to_ram(ep_path)
    env.reset_from_real_episode(ep_path, seed=seed)
    max_red_z = float(env.get_cube_pose("red_cube")[0][2])
    min_stack_xy = 9.9
    ever_success = False
    actions = rec.action.astype(np.float32)

    for t in range(len(actions)):
        if use_state:
            if env.task == "sort":
                cmd = np.concatenate([rec.left_arm[t], rec.right_arm[t]]).astype(np.float32)
                cmd[5], cmd[11] = actions[t, 5], actions[t, 11]
            else:
                cmd = rec.right_arm[t].astype(np.float32).copy()
                cmd[5] = actions[t, 5]
        else:
            cmd = actions[t]
        _, _, terminated, _, info = env.step_real_norm(cmd)
        p_red = env.get_cube_pose("red_cube")[0]
        max_red_z = max(max_red_z, float(p_red[2]))
        if env.task == "stack":
            p_green = env.get_cube_pose("green_cube")[0]
            min_stack_xy = min(min_stack_xy, float(np.linalg.norm(p_red[:2] - p_green[:2])))
        if terminated:
            ever_success = True

    # Allow 20 ticks (~0.67 s) at the final pose for released cubes to settle and pass stability count
    for _ in range(20):
        _, _, terminated, _, info = env.step_real_norm(cmd)
        if terminated:
            ever_success = True

    end_red = env.get_cube_pose("red_cube")[0]
    res: dict[str, Any] = {
        "episode": ep_path.name,
        "success": bool(ever_success or info.get("is_success", False)),
        "max_red_z_cm": round(max_red_z * 100.0, 2),
        "end_red_z_cm": round(float(end_red[2]) * 100.0, 2),
        "lifted_any": bool(max_red_z >= CUBE_HALF_SIZE + 0.040),
    }
    if env.task == "stack":
        p_green = env.get_cube_pose("green_cube")[0]
        res["end_xy_cm"] = round(float(np.linalg.norm(end_red[:2] - p_green[:2])) * 100.0, 2)
        res["end_dz_cm"] = round(float(end_red[2] - p_green[2]) * 100.0, 2)
        res["min_stack_xy_cm"] = round(min_stack_xy * 100.0, 2)
    elif env.task == "sort":
        res["red_in_right"] = bool(info.get("red_in_right", False))
        res["green_in_left"] = bool(info.get("green_in_left", False))
    return res


def _evaluate_episode_policy(
    env: CalibratedSO101Real2SimEnv,
    runner: RealACTPolicyRunner,
    ep_path: Path,
    seed: int,
    max_steps: int,
    horizon: int,
    capture_story: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    obs, _ = env.reset_from_real_episode(ep_path, seed=seed)
    runner.reset()

    max_red_z = float(env.get_cube_pose("red_cube")[0][2])
    min_d_red = 9.9
    g_min = 100.0
    ever_success = False
    buf = None
    bidx = 0

    snap_steps = set(np.linspace(0, max_steps - 1, 6, dtype=int).tolist())
    frames: list[np.ndarray] = []

    for st in range(max_steps):
        if buf is None or bidx >= len(buf):
            buf = runner.get_action(obs, horizon=horizon)
            bidx = 0
        act_n = buf[bidx]
        bidx += 1
        g_min = min(g_min, float(act_n[5] if env.mode == "single_arm" else min(act_n[5], act_n[11])))

        obs, _, terminated, _, info = env.step_real_norm(act_n)
        p_red = env.get_cube_pose("red_cube")[0]
        pinch_r = env.get_pinch_pos_world("right")
        d_xy = float(np.linalg.norm(pinch_r[:2] - p_red[:2]))
        min_d_red = min(min_d_red, d_xy)
        max_red_z = max(max_red_z, float(p_red[2]))

        if capture_story and st in snap_steps:
            f = cv2.resize(obs["images"]["front"], (240, 180))
            w_key = "wrist" if env.mode == "single_arm" else "right_wrist"
            w = cv2.resize(obs["images"][w_key], (240, 180))
            cv2.putText(f, f"{env.task} {ep_path.stem[-2:]} t={st} z={p_red[2]*100:.1f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
            cv2.putText(w, f"d={d_xy*100:.1f}cm g={act_n[5]:.0f}%", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
            frames.append(np.concatenate([f, w], axis=0))

        if terminated:
            ever_success = True
            if capture_story and len(frames) < 6:
                f = cv2.resize(obs["images"]["front"], (240, 180))
                w_key = "wrist" if env.mode == "single_arm" else "right_wrist"
                w = cv2.resize(obs["images"][w_key], (240, 180))
                cv2.putText(f, f"SUCCESS t={st} z={p_red[2]*100:.1f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
                cv2.putText(w, f"d={d_xy*100:.1f}cm g={act_n[5]:.0f}%", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
                frames.append(np.concatenate([f, w], axis=0))
            break

    end_red = env.get_cube_pose("red_cube")[0]
    res: dict[str, Any] = {
        "episode": ep_path.name,
        "success": bool(ever_success or info.get("is_success", False)),
        "min_d_red_cm": round(min_d_red * 100.0, 2),
        "g_min_pct": round(g_min, 1),
        "max_red_z_cm": round(max_red_z * 100.0, 2),
        "end_red_z_cm": round(float(end_red[2]) * 100.0, 2),
        "lifted_any": bool(max_red_z >= CUBE_HALF_SIZE + 0.040),
    }
    if env.task == "stack":
        p_green = env.get_cube_pose("green_cube")[0]
        res["end_xy_cm"] = round(float(np.linalg.norm(end_red[:2] - p_green[:2])) * 100.0, 2)
        res["end_dz_cm"] = round(float(end_red[2] - p_green[2]) * 100.0, 2)
    elif env.task == "sort":
        res["red_in_right"] = bool(info.get("red_in_right", False))
        res["green_in_left"] = bool(info.get("green_in_left", False))

    story = np.concatenate(frames, axis=1) if frames else None
    return res, story


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate real replays and closed-loop real policies in CalibratedSO101Real2SimEnv.")
    ap.add_argument("--tasks", nargs="+", default=["lift", "stack", "sort"], choices=["lift", "stack", "sort"])
    ap.add_argument("--mode", choices=["replay", "policy", "both"], default="both")
    ap.add_argument("--num-episodes", type=int, default=10)
    ap.add_argument("--data-root", type=Path, default=Path("data/real_trajectories"))
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eval_real2sim"))
    ap.add_argument("--ensemble-m", type=float, default=0.05)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--no-temporal-ensemble", action="store_true")
    ap.add_argument("--no-servo-dynamics", action="store_true")
    ap.add_argument("--ray-tracing", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "config": {
            "mode": args.mode,
            "num_episodes": args.num_episodes,
            "temporal_ensemble": not args.no_temporal_ensemble,
            "ensemble_m": args.ensemble_m,
            "horizon": args.horizon,
            "use_servo_dynamics": not args.no_servo_dynamics,
            "ray_tracing": args.ray_tracing,
        },
        "tasks": {},
    }

    for task in args.tasks:
        t0 = time.time()
        eps = [
            p for p in sorted((args.data_root / task).glob("episode_*.npz"))
            if p.name not in EXCLUDED.get(task, set())
        ][: args.num_episodes]
        task_out: dict[str, Any] = {}

        if args.mode in ("replay", "both"):
            for rkey, use_state, use_dyn in (
                ("state_replay", True, False),
                ("action_replay", False, not args.no_servo_dynamics),
            ):
                env_rep = CalibratedSO101Real2SimEnv(
                    task=task,
                    use_servo_dynamics=use_dyn,
                    render_obs=False,
                    max_steps=DEFAULT_MAX_STEPS[task] + 300,
                )
                rep_rows = [_evaluate_episode_replay(env_rep, ep, seed=i, use_state=use_state) for i, ep in enumerate(eps)]
                env_rep.close()
                n_ok = sum(int(r["success"]) for r in rep_rows)
                n_lift = sum(int(r["lifted_any"]) for r in rep_rows)
                task_out[rkey] = {
                    "success_count": n_ok,
                    "lifted_count": n_lift,
                    "total": len(rep_rows),
                    "success_rate": round(n_ok / max(len(rep_rows), 1), 4),
                    "episodes": rep_rows,
                }
                print(f"==> {rkey.upper():13s} {task.upper():5s}: {n_ok}/{len(rep_rows)} (lifted={n_lift}/{len(rep_rows)})", flush=True)

        if args.mode in ("policy", "both"):
            ckpts = _discover_v2_checkpoints(task, args.runs_dir)
            runner = RealACTPolicyRunner(
                real_checkpoints={task: ckpts},
                device="cuda",
                temporal_ensemble=not args.no_temporal_ensemble,
                ensemble_m=args.ensemble_m,
            )
            env_pol = CalibratedSO101Real2SimEnv(
                task=task,
                use_servo_dynamics=not args.no_servo_dynamics,
                render_obs=True,
                ray_tracing=args.ray_tracing,
                max_steps=DEFAULT_MAX_STEPS[task],
            )
            pol_rows = []
            saved_story = None
            for i, ep in enumerate(eps):
                row, story = _evaluate_episode_policy(
                    env_pol,
                    runner,
                    ep,
                    seed=i,
                    max_steps=DEFAULT_MAX_STEPS[task],
                    horizon=args.horizon,
                    capture_story=True,
                )
                pol_rows.append(row)
                if story is not None and (row["success"] or saved_story is None):
                    if row["success"] or i == 0:
                        saved_story = story
                print(f"[POLICY {task:5s} #{i:02d}] {row}", flush=True)
            env_pol.close()

            if saved_story is not None:
                story_path = args.out_dir / f"real2sim_policy_{task}_story.jpg"
                cv2.imwrite(str(story_path), cv2.cvtColor(saved_story, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

            n_ok = sum(int(r["success"]) for r in pol_rows)
            n_lift = sum(int(r["lifted_any"]) for r in pol_rows)
            task_out["policy"] = {
                "checkpoints": ckpts,
                "success_count": n_ok,
                "lifted_count": n_lift,
                "total": len(pol_rows),
                "success_rate": round(n_ok / max(len(pol_rows), 1), 4),
                "mean_min_d_red_cm": round(float(np.mean([r["min_d_red_cm"] for r in pol_rows])), 2),
                "episodes": pol_rows,
            }
            print(f"==> POLICY        {task.upper():5s}: {n_ok}/{len(pol_rows)} (lifted={n_lift}/{len(pol_rows)}, mean_d={task_out['policy']['mean_min_d_red_cm']}cm) | {time.time()-t0:.1f}s\n", flush=True)

        summary["tasks"][task] = task_out

    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Real2Sim evaluation summary -> {out_json}")


if __name__ == "__main__":
    main()
