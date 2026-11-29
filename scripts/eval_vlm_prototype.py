"""Concurrent offline benchmark and ablation suite for the VLM Planner and Verifier."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from eai_so101.constants import GRIPPER_CLOSED
from eai_so101.envs.longsort import check_atomic_subgoal
from eai_so101.envs.tasks import make_env
from eai_so101.experts.longsort_expert import ZONE_SLOT_XY
from eai_so101.experts.scripted import make_scripted_expert
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.planner import VLMPlanner
from eai_so101.vlm.schema import SubgoalStep
from eai_so101.vlm.verifier import VLMVerifier


def _build_planning_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    specs = [
        ("lift", None, [0, 1]),
        ("stack", None, [0, 1]),
        ("sort", None, [0, 1]),
        ("longsort_l1", "train", [0, 1, 2, 3]),
        ("longsort_l2", "train", [0, 1, 2, 3]),
        ("longsort_l2", "ood", [0, 1]),
        ("longsort_l3", "train", [0, 1]),
        ("longsort_l3", "ood", [0, 1]),
    ]
    for task, split, seeds in specs:
        kwargs: dict[str, Any] = {"render_obs": True, "rt_spp": 2}
        if split is not None:
            kwargs["split"] = split
        env = make_env(task, **kwargs)
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            cases.append(
                {
                    "task": task,
                    "split": split or "default",
                    "seed": seed,
                    "instruction": env.prompt,
                    "front": obs["images"]["front"],
                    "expected_steps": _expected_plan_signature(task, env),
                }
            )
    return cases


def _expected_plan_signature(task: str, env: Any) -> dict[str, Any]:
    if task == "lift":
        return {"num_steps": 1, "steps": [("right", "pick", "red", None, None)], "ordered": True}
    if task == "stack":
        return {
            "num_steps": 2,
            "steps": [
                ("right", "pick", "red", None, None),
                ("right", "place_on", "red", "right", "green"),
            ],
            "ordered": True,
        }
    if task == "sort":
        return {
            "num_steps": 4,
            "steps": [
                ("right", "pick", "red", None, None),
                ("right", "place_in_zone", "red", "right", None),
                ("left", "pick", "green", None, None),
                ("left", "place_in_zone", "green", "left", None),
            ],
            "ordered": False,
        }
    if task in ("longsort_l1", "longsort_l2"):
        steps = []
        for color, zone in env.target_mapping.items():
            steps.append((zone, "pick", color, None, None))
            steps.append((zone, "place_in_zone", color, zone, None))
        return {"num_steps": len(steps), "steps": steps, "ordered": False}
    if task == "longsort_l3":
        steps = []
        for zone, (top_c, bot_c) in (("right", env.right_stack), ("left", env.left_stack)):
            steps.extend(
                [
                    (zone, "pick", bot_c, None, None),
                    (zone, "place_in_zone", bot_c, zone, None),
                    (zone, "pick", top_c, None, None),
                    (zone, "place_on", top_c, zone, bot_c),
                ]
            )
        return {"num_steps": 8, "steps": steps, "ordered": False, "zone_groups": True}
    raise ValueError(task)


def _check_plan_correct(pred_steps: list[SubgoalStep], sig: dict[str, Any]) -> tuple[bool, str]:
    if len(pred_steps) != sig["num_steps"]:
        return False, f"len {len(pred_steps)} != {sig['num_steps']}"

    pred_tuples = [
        (s.arm, s.skill, s.object_color, s.target_zone if s.skill != "pick" else None, s.target_object)
        for s in pred_steps
    ]
    if sig["ordered"]:
        ok = pred_tuples == sig["steps"]
        return ok, "" if ok else f"mismatch {pred_tuples} != {sig['steps']}"

    if Counter(pred_tuples) != Counter(sig["steps"]):
        return False, f"multiset mismatch: {pred_tuples}"

    for i in range(0, len(pred_steps), 2):
        p, pl = pred_steps[i], pred_steps[i + 1]
        if p.skill != "pick" or pl.skill == "pick" or p.object_color != pl.object_color or p.arm != pl.arm:
            return False, f"pair order broken at {i}: {p.subtask_prompt} -> {pl.subtask_prompt}"

    if sig.get("zone_groups"):
        placed_idx: dict[str, int] = {}
        for i, s in enumerate(pred_steps):
            if s.skill == "place_in_zone":
                placed_idx[s.object_color] = i
            elif s.skill == "place_on":
                if s.target_object not in placed_idx or placed_idx[s.target_object] > i:
                    return False, f"stacked {s.object_color} on {s.target_object} before base placed"

    zone_slots: dict[str, list[str | None]] = {"left": [], "right": []}
    for s in pred_steps:
        if s.skill == "place_in_zone" and s.target_zone in zone_slots:
            zone_slots[s.target_zone].append(s.slot)
    for z, slots in zone_slots.items():
        if len(slots) == 2 and (slots[0] == slots[1] or None in slots):
            return False, f"duplicate/missing slots in {z}: {slots}"

    return True, ""


def _subtask_str_to_step(subtask: str, arm: str) -> SubgoalStep | None:
    s = subtask.lower()
    if "pick the " in s:
        for c in ("red", "green", "blue", "yellow"):
            if f" {c} cube" in s:
                return SubgoalStep(0, arm, "pick", c)
    if "place the " in s and " on the " in s:
        parts = s.split("place the ")[1].split(" on the ")
        obj = parts[0].replace(" cube", "").strip()
        tgt = parts[1].replace(" cube", "").strip()
        return SubgoalStep(1, arm, "place_on", obj, target_zone=arm, target_object=tgt)
    if "place the " in s and " in the " in s:
        parts = s.split("place the ")[1].split(" in the ")
        obj = parts[0].replace(" cube", "").strip()
        zone = "left" if "left" in parts[1] else ("right" if "right" in parts[1] else "middle")
        slot = "front" if "front" in parts[1] else ("back" if "back" in parts[1] else "center")
        return SubgoalStep(1, arm, "place_in_zone", obj, target_zone=zone, slot=slot)
    return None


def _build_verification_dataset() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for task, split, seeds in [
        ("sort", None, [0, 1, 2, 3]),
        ("stack", None, [0, 1, 2, 3]),
        ("longsort_l2", "train", [0, 1, 2, 3]),
    ]:
        kw: dict[str, Any] = {"render_obs": True, "rt_spp": 2}
        if split:
            kw["split"] = split
        env = make_env(task, **kw)

        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            expert = make_scripted_expert(task, env)
            expert.reset()

            hist_front: list[np.ndarray] = [obs["images"]["front"]]
            hist_wrist_l: list[np.ndarray] = []
            hist_wrist_r: list[np.ndarray] = []
            step_buf: list[tuple[dict[str, Any], str, str, str]] = []
            terminated = truncated = False
            while not (terminated or truncated):
                action, meta = expert.get_action_and_meta(obs)
                obs, _, terminated, truncated, _ = env.step(action)
                hist_front.append(obs["images"]["front"])
                if env.mode == "single_arm":
                    hist_wrist_r.append(obs["images"]["wrist"])
                else:
                    hist_wrist_l.append(obs["images"]["left_wrist"])
                    hist_wrist_r.append(obs["images"]["right_wrist"])
                step_buf.append((obs, meta["phase"], meta["subtask"], meta["arm"], check_atomic_subgoal(env, _subtask_str_to_step(meta["subtask"], meta["arm"])) if _subtask_str_to_step(meta["subtask"], meta["arm"]) is not None else False))

            for t in range(len(step_buf)):
                ob_t, phase, subtask, arm, actual_gt = step_buf[t]
                is_end = (t == len(step_buf) - 1) or (step_buf[t + 1][2] != subtask)
                is_retreat_done = phase == "retreat" and (t + 1 < len(step_buf) and step_buf[t + 1][1] != "retreat")
                step_obj = _subtask_str_to_step(subtask, arm)
                if step_obj is None:
                    continue

                if step_obj.skill == "pick" and is_end:
                    if not actual_gt:
                        continue  # skip rare scripted failure when building positive samples
                    gt = True
                elif step_obj.skill != "pick" and (is_end or is_retreat_done):
                    if not actual_gt:
                        continue
                    gt = True
                elif phase == "approach" and (t == 0 or step_buf[t - 1][1] != "approach"):
                    gt = False
                elif phase == "transport" and (t % 30 == 10):
                    if actual_gt:
                        continue
                    gt = False
                else:
                    continue

                w_seq = hist_wrist_r if arm == "right" else hist_wrist_l
                f_idx = min(t + 1, len(hist_front) - 1)
                f_win = [hist_front[max(0, f_idx - 10)], hist_front[f_idx]]
                w_win = [w_seq[max(0, min(t, len(w_seq) - 1))]] if w_seq else None
                samples.append(
                    {
                        "source": f"{task}_s{seed}_{phase}_{t}",
                        "step": step_obj,
                        "front_frames": f_win,
                        "wrist_frames": w_win,
                        "left_qpos": ob_t["state"]["left_arm"],
                        "right_qpos": ob_t["state"]["right_arm"],
                        "gt_satisfied": gt,
                        "category": ("pos_" + step_obj.skill) if gt else f"neg_{step_obj.skill}_{phase}",
                    }
                )

    sort_env = make_env("sort", render_obs=True, rt_spp=2)
    for seed in [10, 11]:
        obs0, _ = sort_env.reset(seed=seed)
        q_lift_empty = np.array([0.0, -0.3, 0.7, 0.9, 0.0, GRIPPER_CLOSED], dtype=np.float64)
        sort_env.right_robot.set_qpos(q_lift_empty)
        sort_env.set_robot_drive_target(sort_env.right_robot, q_lift_empty)
        for _ in range(5):
            sort_env._balance_passive_forces()
            sort_env.scene.step()
        ob_empty = sort_env.get_observation()
        samples.append(
            {
                "source": f"hard_empty_pick_s{seed}",
                "step": SubgoalStep(0, "right", "pick", "red"),
                "front_frames": [obs0["images"]["front"], ob_empty["images"]["front"]],
                "wrist_frames": [ob_empty["images"]["right_wrist"]],
                "left_qpos": ob_empty["state"]["left_arm"],
                "right_qpos": ob_empty["state"]["right_arm"],
                "gt_satisfied": False,
                "category": "hard_not_grasped",
            }
        )

        sort_env.reset(seed=seed)
        sort_env._set_cube_pose(sort_env.cubes["red_cube"], ZONE_SLOT_XY["left"]["center"], yaw=0.0)
        for _ in range(5):
            sort_env._balance_passive_forces()
            sort_env.scene.step()
        ob_wrong = sort_env.get_observation()
        samples.append(
            {
                "source": f"hard_wrong_zone_s{seed}",
                "step": SubgoalStep(1, "right", "place_in_zone", "red", target_zone="right", slot="center"),
                "front_frames": [obs0["images"]["front"], ob_wrong["images"]["front"]],
                "wrist_frames": [ob_wrong["images"]["right_wrist"]],
                "left_qpos": ob_wrong["state"]["left_arm"],
                "right_qpos": ob_wrong["state"]["right_arm"],
                "gt_satisfied": False,
                "category": "hard_wrong_zone",
            }
        )

    stack_env = make_env("stack", render_obs=True, rt_spp=2)
    for seed in [10, 11]:
        obs0, _ = stack_env.reset(seed=seed)
        p_g, _ = stack_env.get_cube_pose("green_cube")
        stack_env._set_cube_pose(stack_env.cubes["red_cube"], (float(p_g[0]) + 0.04, float(p_g[1])), yaw=0.0)
        for _ in range(5):
            stack_env._balance_passive_forces()
            stack_env.scene.step()
        ob_mis = stack_env.get_observation()
        samples.append(
            {
                "source": f"hard_misaligned_stack_s{seed}",
                "step": SubgoalStep(1, "right", "place_on", "red", target_zone="right", target_object="green"),
                "front_frames": [obs0["images"]["front"], ob_mis["images"]["front"]],
                "wrist_frames": [ob_mis["images"]["wrist"]],
                "left_qpos": ob_mis["state"]["left_arm"],
                "right_qpos": ob_mis["state"]["right_arm"],
                "gt_satisfied": False,
                "category": "hard_misaligned_stack",
            }
        )

    pos = [s for s in samples if s["gt_satisfied"]]
    neg = [s for s in samples if not s["gt_satisfied"]]
    rng = np.random.default_rng(42)
    if len(pos) > 24:
        idx = rng.choice(len(pos), size=24, replace=False)
        pos = [pos[int(i)] for i in sorted(idx)]
    if len(neg) > 24:
        hard = [s for s in neg if s["category"].startswith("hard_")]
        other = [s for s in neg if not s["category"].startswith("hard_")]
        need = max(0, 24 - len(hard))
        if len(other) > need:
            idx = rng.choice(len(other), size=need, replace=False)
            other = [other[int(i)] for i in sorted(idx)]
        neg = hard + other
    return pos + neg


def _compute_binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _eval_one_model(
    model: str,
    plan_cases: list[dict[str, Any]],
    ver_samples: list[dict[str, Any]],
    annotate_zones: bool = True,
    include_wrist: bool = True,
    window_k: int = 2,
    max_workers: int = 6,
) -> dict[str, Any]:
    client = ParateraVLMClient(preferred_model=model, allow_fallback=False)
    planner = VLMPlanner(client, annotate_zones=annotate_zones)
    verifier = VLMVerifier(client, annotate_zones=annotate_zones, include_wrist=include_wrist)

    def _run_plan(case):
        try:
            pl = planner.plan(case["front"], case["instruction"], annotate=annotate_zones)
            ok, reason = _check_plan_correct(pl.steps, case["expected_steps"])
            return ok, {"task": case["task"], "split": case["split"], "seed": case["seed"], "reason": reason}
        except Exception as e:
            return False, {"task": case["task"], "split": case["split"], "seed": case["seed"], "reason": str(e)}

    def _run_ver(s):
        try:
            res = verifier.verify(
                front_frames=s["front_frames"][-window_k:],
                step=s["step"],
                wrist_frames=s["wrist_frames"] if include_wrist else None,
                left_qpos=s["left_qpos"],
                right_qpos=s["right_qpos"],
                annotate=annotate_zones,
                include_wrist=include_wrist,
            )
            return bool(res.satisfied), res.reason
        except Exception as e:
            return False, str(e)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        plan_outs = list(pool.map(_run_plan, plan_cases))
        ver_outs = list(pool.map(_run_ver, ver_samples))

    plan_ok = sum(1 for ok, _ in plan_outs if ok)
    plan_errs = [info for ok, info in plan_outs if not ok]
    y_true = [bool(s["gt_satisfied"]) for s in ver_samples]
    y_pred = [p for p, _ in ver_outs]
    ver_errors = [
        {
            "source": s["source"],
            "category": s["category"],
            "subgoal": s["step"].subtask_prompt,
            "gt": s["gt_satisfied"],
            "pred": pred,
            "reason": rsn,
        }
        for s, (pred, rsn) in zip(ver_samples, ver_outs)
        if pred != bool(s["gt_satisfied"])
    ]
    bm = _compute_binary_metrics(y_true, y_pred)
    telem = client.telemetry.summary()
    client.close()
    return {
        "model": model,
        "annotate_zones": annotate_zones,
        "include_wrist": include_wrist,
        "window_k": window_k,
        "plan_correct": plan_ok,
        "plan_total": len(plan_cases),
        "plan_accuracy": round(plan_ok / max(len(plan_cases), 1), 4),
        "plan_errors": plan_errs,
        "verifier": bm,
        "verifier_errors": ver_errors,
        "telemetry": telem,
    }


def main(
    models: tuple[str, ...] = ("Qwen3.5-Plus", "GLM-4.5V", "GLM-4V-Flash"),
    out_dir: str = "outputs/eval",
    run_ablations: bool = True,
    max_workers: int = 6,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    probe_client = ParateraVLMClient(preferred_model="DeepSeek-V4-Flash", allow_fallback=True)
    try:
        _, active_m, _ = probe_client.chat_vision(
            "Reply OK", "Ping", [("ping", np.zeros((120, 160, 3), dtype=np.uint8))], max_tokens=8, temperature=0.0
        )
        print(f"Default fallback probe complete -> active_model={active_m}", flush=True)
    except Exception as e:
        print(f"Probe exception: {e}", flush=True)
    probe_hist = list(probe_client.telemetry.probe_history)
    probe_client.close()

    print("Building planning & verification datasets in SAPIEN...", flush=True)
    plan_cases = _build_planning_cases()
    ver_samples = _build_verification_dataset()
    print(
        f"Built {len(plan_cases)} planning cases and {len(ver_samples)} verification samples "
        f"({sum(s['gt_satisfied'] for s in ver_samples)} pos / {sum(not s['gt_satisfied'] for s in ver_samples)} neg).",
        flush=True,
    )

    model_results: dict[str, Any] = {}
    for model in models:
        res = _eval_one_model(model, plan_cases, ver_samples, max_workers=max_workers)
        model_results[model] = res
        bm = res["verifier"]
        telem = res["telemetry"]
        print(
            f"[VLM {model:<14s}] Plan={res['plan_correct']}/{res['plan_total']} ({res['plan_accuracy']*100:5.1f}%) "
            f"| Verifier P={bm['precision']:.3f} R={bm['recall']:.3f} F1={bm['f1']:.3f} "
            f"| latency={telem['mean_latency_s']:.2f}s/call",
            flush=True,
        )
        if res["plan_errors"]:
            print(f"  plan_errors ({len(res['plan_errors'])}): {res['plan_errors'][:3]}", flush=True)
        if res["verifier_errors"]:
            print(f"  ver_errors  ({len(res['verifier_errors'])}): {res['verifier_errors'][:3]}", flush=True)

    ablation_results: dict[str, Any] = {}
    if run_ablations:
        best_model = max(
            model_results.keys(),
            key=lambda m: model_results[m]["plan_accuracy"] + model_results[m]["verifier"]["f1"],
        )
        print(f"\nRunning offline VLM ablations on {best_model}...", flush=True)
        ab_configs = [
            ("full_ann_k2_wrist", True, True, 2),
            ("no_zone_ann", False, True, 2),
            ("front_only_no_wrist", True, False, 2),
            ("single_frame_k1", True, True, 1),
        ]
        for cfg_name, ann, use_wrist, k_win in ab_configs:
            res = _eval_one_model(
                best_model,
                plan_cases,
                ver_samples,
                annotate_zones=ann,
                include_wrist=use_wrist,
                window_k=k_win,
                max_workers=max_workers,
            )
            ablation_results[cfg_name] = {
                "model": best_model,
                "annotate_zones": ann,
                "include_wrist": use_wrist,
                "window_k": k_win,
                "plan_accuracy": res["plan_accuracy"],
                "verifier": res["verifier"],
                "mean_latency_s": res["telemetry"]["mean_latency_s"],
            }
            bm = res["verifier"]
            print(
                f"  [Ablation {cfg_name:<20s}] Plan={res['plan_accuracy']*100:5.1f}% "
                f"| P={bm['precision']:.3f} R={bm['recall']:.3f} F1={bm['f1']:.3f} "
                f"| {res['telemetry']['mean_latency_s']:.2f}s",
                flush=True,
            )

    payload = {
        "probe_history": probe_hist,
        "num_plan_cases": len(plan_cases),
        "num_verifier_samples": len(ver_samples),
        "models": model_results,
        "ablations": ablation_results,
    }
    json_path = out_path / "vlm_prototype_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved VLM prototype results -> {json_path}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
