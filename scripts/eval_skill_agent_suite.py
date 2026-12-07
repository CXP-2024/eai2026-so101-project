"""Comprehensive closed-loop evaluation suite for EmbodiedSkillAgent (v2 full-workspace coverage skills).

Runs 4 benchmarks with live GLM-4.5V (0-1000 coordinate grid free-space grounding) and pure neural
PickSkill + PlaceSkill (zero scripted primitives):
  1. `longsort_l2` OOD (5 seeds)
  2. `longsort_l3` OOD (5 seeds)
  3. `drop_recovery_l1` (5 seeds, mid-air drop perturbation)
  4. `targeted_skills` (outer-distortion free-space place + cross-midline reach)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from eai_so101.envs.longsort import LongSortL1Env, LongSortL2Env, LongSortL3Env
from eai_so101.skills.base import SkillCall
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.skill_agent import EmbodiedSkillAgent


def _get_total_calls(client: Any) -> int:
    for attr in ("telemetry", "stats", "usage"):
        obj = getattr(client, attr, None)
        if obj is not None and hasattr(obj, "total_calls"):
            return int(obj.total_calls)
    return int(getattr(client, "total_calls", 0))


def _run_longsort_eval(
    agent: EmbodiedSkillAgent,
    env_cls,
    name: str,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    split: str = "ood",
    max_steps: int = 950,
    drop_perturb: bool = False,
) -> dict[str, Any]:
    env = env_cls(split=split, render_obs=True, rt_spp=4, max_steps=max_steps)
    episodes: list[dict[str, Any]] = []
    succ_cnt = 0
    t0 = time.time()

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        obs["prompt"] = env.prompt
        agent.reset()
        calls_before = _get_total_calls(agent.client)

        dropped_once = False
        steps = 0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        while not (terminated or truncated) and steps < max_steps:
            obs["prompt"] = env.prompt
            action = agent.get_step_action(obs)

            # Optional drop perturbation for drop_recovery_l1: once any cube is lifted > 8 cm, open grippers for 6 steps
            if drop_perturb and not dropped_once and steps > 35:
                lifted = any(env.get_cube_pose(c)[0][2] > 0.085 for c in env.cubes)
                if lifted:
                    dropped_once = True
                    for _ in range(6):
                        a_drop = action.copy()
                        a_drop[5] = 1.15
                        a_drop[11] = 1.15
                        obs, _, terminated, truncated, info = env.step(a_drop)
                        steps += 1
                        if terminated or truncated:
                            break
                    continue

            obs, _, terminated, truncated, info = env.step(action)
            steps += 1

        ok = bool(info.get("success", False))
        succ_cnt += int(ok)
        ep_calls = _get_total_calls(agent.client) - calls_before
        ep_rec = {
            "seed": seed,
            "success": ok,
            "steps": steps,
            "subtasks_completed": len(agent.completed_steps),
            "subtasks_total": len(agent.steps),
            "api_calls": ep_calls,
            "skill_events": len(agent.skill_log),
            "dropped_triggered": dropped_once if drop_perturb else None,
        }
        episodes.append(ep_rec)
        print(
            f"[{name}] seed={seed} success={ok} steps={steps} "
            f"sub={ep_rec['subtasks_completed']}/{ep_rec['subtasks_total']} calls={ep_calls}",
            flush=True,
        )

    env.close()
    mean_sub = float(np.mean([e["subtasks_completed"] for e in episodes])) if episodes else 0.0
    mean_calls = float(np.mean([e["api_calls"] for e in episodes])) if episodes else 0.0
    return {
        "benchmark": name,
        "success_count": succ_cnt,
        "num_episodes": len(episodes),
        "success_rate": succ_cnt / max(len(episodes), 1),
        "mean_subtasks_completed": round(mean_sub, 2),
        "mean_api_calls": round(mean_calls, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "episodes": episodes,
    }


def _run_targeted_skill_tests(agent: EmbodiedSkillAgent) -> dict[str, Any]:
    """Directly test newly trained outer-distortion, free-space VLM grid place, and cross-midline reach."""
    import sapien
    from eai_so101.constants import CUBE_HALF_SIZE

    env = LongSortL2Env(split="train", render_obs=True, rt_spp=4)
    results: list[dict[str, Any]] = []

    def _set_cubes(poses: dict[str, tuple[float, float, float]]) -> dict[str, Any]:
        for cname, (x, y, yaw) in poses.items():
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
            env.cubes[cname].set_pose(sapien.Pose([x, y, CUBE_HALF_SIZE + 0.001], quat))
        for _ in range(15):
            env.scene.step()
        env.scene.update_render()
        return env.get_observation()

    def _run_atomic(skill_name: str, arm: str, target_xy: tuple[float, float], prompt: str, obs: dict[str, Any], n_steps: int) -> dict[str, Any]:
        sk = agent.registry.get(skill_name)
        call = SkillCall(name=skill_name, arm=arm, target_xy=target_xy, prompt=prompt)
        sk.start(call, obs)
        for _ in range(n_steps):
            act = sk.step(obs)
            obs, _, _, _, _ = env.step(act)
        return obs

    # Case 1 & 2: Outer-distortion pick + VLM 0-1000 grid free-space empty-tabletop place
    for idx, (arm, c_name, c_col, poses, zone) in enumerate([
        (
            "left",
            "red_cube",
            "red",
            {"red_cube": (0.285, 0.215, 0.15), "blue_cube": (0.245, 0.145, 0.0), "green_cube": (0.22, -0.16, 0.0), "yellow_cube": (0.29, -0.19, 0.0)},
            "left",
        ),
        (
            "right",
            "yellow_cube",
            "yellow",
            {"yellow_cube": (0.285, -0.215, -0.15), "green_cube": (0.245, -0.145, 0.0), "red_cube": (0.22, 0.16, 0.0), "blue_cube": (0.29, 0.19, 0.0)},
            "right",
        ),
    ]):
        env.reset(seed=900 + idx)
        obs = _set_cubes(poses)
        boxes = agent._ground_cubes_vlm(obs["images"]["front"], [c_col])
        pick_xy = boxes.get(c_col)
        pick_ok = False
        place_ok = False
        place_xy = None
        if pick_xy is not None:
            obs = _run_atomic("pick", arm, pick_xy, f"{arm} arm: pick the {c_col} cube", obs, 92)
            p_after_pick = env.get_cube_pose(c_name)[0]
            pick_ok = bool(p_after_pick[2] > 0.060)
            if pick_ok:
                from eai_so101.vlm.schema import SubgoalStep
                dummy_step = SubgoalStep(
                    step_id=2,
                    arm=arm,
                    skill="place_in_zone",
                    object_color=c_col,
                    target_zone=zone,
                    subtask_prompt=f"{arm} arm: place the {c_col} cube in an empty spot in the {zone} zone",
                )
                place_xy = agent._ground_place_point_vlm(obs["images"]["front"], dummy_step)
                if place_xy is not None:
                    obs = _run_atomic("place", arm, place_xy, f"{arm} arm: place the {c_col} cube in the {zone} zone", obs, 105)
                    p_after_place = env.get_cube_pose(c_name)[0]
                    in_zone = (p_after_place[1] > 0.08) if zone == "left" else (p_after_place[1] < -0.08)
                    place_ok = bool(in_zone and p_after_place[2] < 0.028)
        rec = {
            "case": f"outer_free_place_{arm}",
            "pick_xy": pick_xy,
            "place_xy": place_xy,
            "pick_ok": pick_ok,
            "place_ok": place_ok,
        }
        results.append(rec)
        print(f"[targeted] {rec}", flush=True)

    # Case 3 & 4: Cross-midline pick (right arm into y > +0.035; left arm into y < -0.035)
    for idx, (arm, c_name, c_col, poses) in enumerate([
        ("right", "red_cube", "red", {"red_cube": (0.245, 0.045, 0.0), "blue_cube": (0.22, 0.19, 0.0), "green_cube": (0.27, -0.18, 0.0), "yellow_cube": (0.20, -0.16, 0.0)}),
        ("left", "blue_cube", "blue", {"blue_cube": (0.245, -0.045, 0.0), "red_cube": (0.22, -0.19, 0.0), "green_cube": (0.27, 0.18, 0.0), "yellow_cube": (0.20, 0.16, 0.0)}),
    ]):
        env.reset(seed=910 + idx)
        obs = _set_cubes(poses)
        boxes = agent._ground_cubes_vlm(obs["images"]["front"], [c_col])
        pick_xy = boxes.get(c_col)
        pick_ok = False
        if pick_xy is not None:
            obs = _run_atomic("pick", arm, pick_xy, f"{arm} arm: pick the {c_col} cube", obs, 92)
            p_after = env.get_cube_pose(c_name)[0]
            pick_ok = bool(p_after[2] > 0.060)
        rec = {"case": f"cross_reach_{arm}", "pick_xy": pick_xy, "pick_ok": pick_ok}
        results.append(rec)
        print(f"[targeted] {rec}", flush=True)

    env.close()
    return {"benchmark": "targeted_skills", "cases": results}


def main(
    pick_ckpt: str = "outputs/runs/vp_moe_pick_v2_360x480_d384/best.pt",
    place_ckpt: str = "outputs/runs/vp_moe_place_v2_360x480_d384/best.pt",
    out_dir: str = "outputs/eval/v2_coverage_suite",
    api_key_file: str = "/root/paratera_key",
    only: str = "all",  # "all" | "targeted" | "longsort"
) -> None:
    os.environ["PARATERA_API_KEY"] = Path(api_key_file).read_text(encoding="utf-8").strip()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    client = ParateraVLMClient()
    agent = EmbodiedSkillAgent.from_checkpoints(
        pick_ckpt=pick_ckpt,
        place_ckpt=place_ckpt,
        vlm_client=client,
        device="cuda",
        replan_every=32,
        window_k=2,
        retract_steps=14,
        max_retries_per_step=2,
        enforce_reachability=False,  # allow cross-midline reach learned in v2!
    )

    summary: dict[str, Any] = {"pick_ckpt": pick_ckpt, "place_ckpt": place_ckpt, "benchmarks": {}}

    suite = []
    if only in ("all", "targeted"):
        suite.append(("targeted_skills", lambda: _run_targeted_skill_tests(agent)))
    if only in ("all", "longsort", "l2"):
        suite.append(("l2_ood", lambda: _run_longsort_eval(agent, LongSortL2Env, "l2_ood", split="ood", max_steps=950)))
    if only in ("all", "longsort", "l3_drop"):
        suite.extend([
            ("l3_ood", lambda: _run_longsort_eval(agent, LongSortL3Env, "l3_ood", split="ood", max_steps=1350 if only == "l3_drop" else 950)),
            ("drop_recovery_l1", lambda: _run_longsort_eval(agent, LongSortL1Env, "drop_recovery_l1", split="train", max_steps=650 if only == "l3_drop" else 600, drop_perturb=True)),
        ])

    for bname, fn in suite:
        print(f"\n=== Running {bname} ===", flush=True)
        res = fn()
        summary["benchmarks"][bname] = res
        with open(out_path / f"{bname}.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    with open(out_path / f"summary_{only}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== EVAL_COMPLETE ({only}) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
