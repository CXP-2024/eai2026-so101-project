"""Controlled B1/B2/B3 vs Ours closed-loop benchmark & ablations on LongSort L1-L3 and Drop-Recovery."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
import tyro

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.envs.longsort import LongSortDropWrapper, check_atomic_subgoal
from eai_so101.envs.tasks import make_env
from eai_so101.experts.longsort_expert import LongSortScriptedExpert
from eai_so101.policies.hierarchical import HierarchicalVLMPolicy
from eai_so101.policies.lang_act import LangACTPolicyRunner, TextEncoderCache
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.monitor import EventTriggeredMonitor
from eai_so101.vlm.planner import VLMPlanner
from eai_so101.vlm.schema import SubgoalStep
from eai_so101.vlm.verifier import VLMVerifier


class PrimitiveSubgoalRunner:
    """Decoupled kinematic atomic-skill executor controlled solely by subgoal prompts.

    Re-plans a single `SubgoalStep`'s trajectory from current scene state via
    `LongSortScriptedExpert._build_step_plan` whenever the prompt changes or
    `clear_chunk_cache()` is called, isolating VLM planning/verification from
    low-level multi-task BC capacity.
    """

    def __init__(self, base_env: Any) -> None:
        self.base_env = base_env
        self.expert = LongSortScriptedExpert(base_env)
        self._last_prompt: str | None = None
        self._plan: list[tuple[np.ndarray, str, str, str]] = []
        self._cursor: int = 0

    def reset(self) -> None:
        self.expert.ik_failures = 0
        self._last_prompt = None
        self._plan = []
        self._cursor = 0

    def clear_chunk_cache(self) -> None:
        self._last_prompt = None
        self._plan = []
        self._cursor = 0

    @staticmethod
    def parse_prompt(prompt: str) -> SubgoalStep:
        txt = prompt.strip().lower()
        m_pick = re.match(r"^(left|right)\s+arm:\s+pick\s+the\s+(red|green|blue|yellow)\s+cube$", txt)
        if m_pick:
            return SubgoalStep(0, m_pick.group(1), "pick", m_pick.group(2))

        m_pz = re.match(
            r"^(left|right)\s+arm:\s+place\s+the\s+(red|green|blue|yellow)\s+cube\s+in\s+the\s+(left|middle|right)\s+zone(?:\s+\((front|back|center)\))?$",
            txt,
        )
        if m_pz:
            return SubgoalStep(
                0,
                m_pz.group(1),
                "place_in_zone",
                m_pz.group(2),
                target_zone=m_pz.group(3),
                slot=m_pz.group(4) or "center",
            )

        m_po = re.match(
            r"^(left|right)\s+arm:\s+place\s+the\s+(red|green|blue|yellow)\s+cube\s+on\s+the\s+(red|green|blue|yellow)\s+cube$",
            txt,
        )
        if m_po:
            return SubgoalStep(
                0,
                m_po.group(1),
                "place_on",
                m_po.group(2),
                target_zone=m_po.group(1),
                target_object=m_po.group(3),
            )

        raise ValueError(f"Unrecognized canonical subtask prompt: {prompt!r}")

    def get_step_action(self, obs: dict[str, Any], prompt_override: str | None = None) -> np.ndarray:
        prompt = prompt_override if prompt_override is not None else str(obs.get("prompt", ""))
        if prompt != self._last_prompt or not self._plan:
            step = self.parse_prompt(prompt)
            self._plan = self.expert._build_step_plan(step)
            self._cursor = 0
            self._last_prompt = prompt

        if self._cursor < len(self._plan):
            act = self._plan[self._cursor][0].copy()
            self._cursor += 1
        else:
            act = self._plan[-1][0].copy()
        return act.astype(np.float32)


def _count_env_subtasks_done(env: Any) -> tuple[int, int]:
    """Count completed atomic subgoals using ground-truth simulator predicates."""
    base_env = env.env if hasattr(env, "env") else env
    if hasattr(base_env, "target_mapping"):
        # L1 or L2: each placed cube counts as 2 atomic steps (pick + place)
        total = len(base_env.target_mapping) * 2
        placed = base_env.count_placed_cubes()
        return placed * 2, total
    if hasattr(base_env, "left_stack"):
        # L3: 2 zones x (base placed, top stacked)
        l_bot, l_top = base_env._pair_stacked_ok(base_env.left_stack[0], base_env.left_stack[1], "left")
        r_bot, r_top = base_env._pair_stacked_ok(base_env.right_stack[0], base_env.right_stack[1], "right")
        done = (int(l_bot) + int(l_top) + int(r_bot) + int(r_top)) * 2
        return done, 8
    return 0, 1


def _run_oracle_episode(
    env: Any,
    executor: LangACTPolicyRunner,
    seed: int,
    save_frames: bool = False,
) -> dict[str, Any]:
    """Run B2 (Oracle ground-truth subgoal switching) using atomic executor."""
    obs, _ = env.reset(seed=seed)
    executor.reset()
    base_env = env.env if hasattr(env, "env") else env
    steps_sched = base_env.get_oracle_steps()

    idx = 0
    steps_in_cur = 0
    satisfied_at: int | None = None
    frames = [obs["images"]["front"]] if save_frames else []
    terminated = False
    truncated = False
    total_steps = 0
    info: dict[str, Any] = {}

    while not (terminated or truncated):
        if idx < len(steps_sched):
            cur = steps_sched[idx]
            min_dwell = 24 if cur.skill == "pick" else 32
            max_dwell = 100 if cur.skill == "pick" else 125
            if satisfied_at is None and steps_in_cur >= min_dwell and check_atomic_subgoal(base_env, cur):
                satisfied_at = steps_in_cur
            should_advance = steps_in_cur >= max_dwell
            if satisfied_at is not None:
                if cur.skill == "pick":
                    should_advance = True
                else:
                    arm_key = "left_arm" if cur.arm == "left" else "right_arm"
                    active_q = np.asarray(obs["state"][arm_key], dtype=np.float32)
                    retracted = float(np.max(np.abs(active_q[:5] - ARM_HOME_QPOS[:5]))) < 0.15
                    if retracted or (steps_in_cur - satisfied_at >= 24):
                        should_advance = True
            if should_advance:
                idx += 1
                steps_in_cur = 0
                satisfied_at = None
                executor.clear_chunk_cache()
        if idx < len(steps_sched):
            act = executor.get_step_action(obs, prompt_override=steps_sched[idx].subtask_prompt)
            steps_in_cur += 1
        else:
            act = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

        obs, _, terminated, truncated, info = env.step(act)
        total_steps += 1
        if save_frames and (total_steps % 6 == 0 or terminated or truncated):
            frames.append(obs["images"]["front"])

    done_sub, tot_sub = _count_env_subtasks_done(env)
    return {
        "seed": seed,
        "success": bool(info.get("success", False)),
        "steps": total_steps,
        "subtasks_completed": done_sub,
        "subtasks_total": tot_sub,
        "oracle_switches": idx,
        "frames": frames,
    }


def _run_flat_episode(
    env: Any,
    flat_runner: LangACTPolicyRunner,
    seed: int,
    save_frames: bool = False,
) -> dict[str, Any]:
    """Run B1 (Flat VLA conditioned on episode prompt)."""
    obs, _ = env.reset(seed=seed)
    flat_runner.reset()
    frames = [obs["images"]["front"]] if save_frames else []
    terminated = False
    truncated = False
    total_steps = 0
    info: dict[str, Any] = {}
    while not (terminated or truncated):
        act = flat_runner.get_step_action(obs)
        obs, _, terminated, truncated, info = env.step(act)
        total_steps += 1
        if save_frames and (total_steps % 6 == 0 or terminated or truncated):
            frames.append(obs["images"]["front"])

    done_sub, tot_sub = _count_env_subtasks_done(env)
    return {
        "seed": seed,
        "success": bool(info.get("success", False)),
        "steps": total_steps,
        "subtasks_completed": done_sub,
        "subtasks_total": tot_sub,
        "frames": frames,
    }


def _run_hierarchical_episode(
    env: Any,
    policy: HierarchicalVLMPolicy,
    seed: int,
    save_frames: bool = False,
    record_storyboard: bool = False,
) -> dict[str, Any]:
    """Run B3 (open_loop) or Ours (closed_loop) while tracking online verifier GT metrics."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    policy.client.reset_telemetry()

    base_env = env.env if hasattr(env, "env") else env
    frames = [obs["images"]["front"]] if save_frames else []
    storyboard: list[dict[str, Any]] = []

    terminated = False
    truncated = False
    total_steps = 0
    info: dict[str, Any] = {}
    ver_gt_pairs: list[tuple[bool, bool]] = []
    last_log_len = 0

    while not (terminated or truncated):
        cur_before = policy.current_step()
        act = policy.get_step_action(obs)

        # Record online verifier prediction against simulator GT if a check fired this step
        if len(policy.monitor.stats.events_log) > last_log_len and cur_before is not None:
            for ev in policy.monitor.stats.events_log[last_log_len:]:
                gt_sat = check_atomic_subgoal(base_env, cur_before)
                ver_gt_pairs.append((bool(gt_sat), bool(ev["satisfied"])))
                if record_storyboard:
                    storyboard.append(
                        {
                            "t": total_steps,
                            "subtask": cur_before.subtask_prompt,
                            "event": ev["event"],
                            "vlm_satisfied": bool(ev["satisfied"]),
                            "gt_satisfied": bool(gt_sat),
                            "reason": ev["reason"],
                            "frame": obs["images"]["front"].copy(),
                        }
                    )
            last_log_len = len(policy.monitor.stats.events_log)

        obs, _, terminated, truncated, info = env.step(act)
        total_steps += 1
        if save_frames and (total_steps % 6 == 0 or terminated or truncated):
            frames.append(obs["images"]["front"])

    done_sub, tot_sub = _count_env_subtasks_done(env)
    telem = policy.client.telemetry.summary()
    return {
        "seed": seed,
        "success": bool(info.get("success", False)),
        "steps": total_steps,
        "subtasks_completed": done_sub,
        "subtasks_total": tot_sub,
        "api_calls": telem["total_calls"],
        "mean_api_latency_s": telem["mean_latency_s"],
        "tokens": telem["total_prompt_tokens"] + telem["total_completion_tokens"],
        "retries": policy.monitor.stats.retries_used,
        "replans": policy.monitor.stats.replans_used,
        "drop_injected": bool(info.get("drop_injected", False)),
        "ver_gt_pairs": ver_gt_pairs,
        "frames": frames,
        "storyboard": storyboard,
    }


def _aggregate_suite(records: list[dict[str, Any]]) -> dict[str, Any]:
    succ = [r["success"] for r in records]
    subs = [r["subtasks_completed"] for r in records]
    tots = [r["subtasks_total"] for r in records]
    all_pairs = [p for r in records for p in r.get("ver_gt_pairs", [])]
    tp = sum(1 for gt, pr in all_pairs if gt and pr)
    fp = sum(1 for gt, pr in all_pairs if (not gt) and pr)
    fn = sum(1 for gt, pr in all_pairs if gt and (not pr))
    prec = tp / max(tp + fp, 1) if all_pairs else None
    rec = tp / max(tp + fn, 1) if all_pairs else None
    f1 = (2 * prec * rec / max(prec + rec, 1e-8)) if (prec is not None and rec is not None) else None

    return {
        "num_episodes": len(records),
        "success_count": int(sum(succ)),
        "success_rate": round(float(np.mean(succ)), 4),
        "mean_subtasks_completed": round(float(np.mean(subs)), 2),
        "mean_subtasks_total": round(float(np.mean(tots)), 2),
        "mean_steps": round(float(np.mean([r["steps"] for r in records])), 1),
        "mean_api_calls": round(float(np.mean([r.get("api_calls", 0) for r in records])), 2),
        "mean_tokens_per_ep": round(float(np.mean([r.get("tokens", 0) for r in records])), 1),
        "mean_retries": round(float(np.mean([r.get("retries", 0) for r in records])), 2),
        "mean_replans": round(float(np.mean([r.get("replans", 0) for r in records])), 2),
        "online_verifier_checks": len(all_pairs),
        "online_verifier_precision": round(prec, 4) if prec is not None else None,
        "online_verifier_recall": round(rec, 4) if rec is not None else None,
        "online_verifier_f1": round(f1, 4) if f1 is not None else None,
        "episodes": [
            {k: v for k, v in r.items() if k not in ("frames", "storyboard", "ver_gt_pairs")}
            for r in records
        ],
    }


def main(
    atomic_ckpt: str = "outputs/runs/lang_act_atomic/best.pt",
    flat_ckpt: str = "outputs/runs/lang_act_flat/best.pt",
    executor_mode: str = "primitive",  # "primitive" | "neural"
    num_episodes: int = 5,
    ablation_episodes: int = 3,
    seed_start: int = 0,
    vlm_model: str = "DeepSeek-V4-Flash",
    replan_every: int = 24,
    run_ablations: bool = True,
    out_dir: str = "outputs/eval",
    video_dir: str = "outputs/videos",
) -> None:
    assert executor_mode in ("primitive", "neural"), f"Unknown executor_mode: {executor_mode}"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vid_path = Path(video_dir)
    vid_path.mkdir(parents=True, exist_ok=True)

    text_cache = TextEncoderCache(device="cuda")
    flat_runner = LangACTPolicyRunner(flat_ckpt, replan_every=replan_every, text_encoder=text_cache)
    neural_atomic_runner = (
        LangACTPolicyRunner(atomic_ckpt, replan_every=replan_every, text_encoder=text_cache)
        if executor_mode == "neural"
        else None
    )

    vlm_client = ParateraVLMClient(preferred_model=vlm_model, allow_fallback=True)
    placeholder_exec: Any = neural_atomic_runner
    ours_policy = HierarchicalVLMPolicy(
        executor=placeholder_exec,
        vlm_client=vlm_client,
        mode="ours",
        annotate_zones=True,
        include_wrist=True,
        window_k=2,
        async_verify=False,
    )
    b3_policy = HierarchicalVLMPolicy(
        executor=placeholder_exec,
        vlm_client=vlm_client,
        mode="open_loop",
        annotate_zones=True,
        fixed_pick_steps=76,
        fixed_place_steps=94,
    )

    suites = [
        ("longsort_l1", "longsort_l1", "train", False),
        ("longsort_l2_seen", "longsort_l2", "train", False),
        ("longsort_l2_ood", "longsort_l2", "ood", False),
        ("longsort_l3_seen", "longsort_l3", "train", False),
        ("longsort_l3_ood", "longsort_l3", "ood", False),
        ("drop_recovery_l1", "longsort_l1", "train", True),
    ]

    all_results: dict[str, dict[str, Any]] = {}
    for suite_name, env_name, split, use_drop in suites:
        print(f"\n=== Suite: {suite_name} (n={num_episodes}, executor={executor_mode}) ===", flush=True)
        base_env = make_env(env_name, split=split, render_obs=True, rt_spp=2)
        env = LongSortDropWrapper(base_env) if use_drop else base_env
        suite_exec: Any = PrimitiveSubgoalRunner(base_env) if executor_mode == "primitive" else neural_atomic_runner
        ours_policy.executor = suite_exec
        b3_policy.executor = suite_exec
        all_results[suite_name] = {}

        methods = [
            ("B1_flat", lambda s, sv: _run_flat_episode(env, flat_runner, s, save_frames=sv)),
            ("B2_oracle", lambda s, sv: _run_oracle_episode(env, suite_exec, s, save_frames=sv)),
            ("B3_open_loop", lambda s, sv: _run_hierarchical_episode(env, b3_policy, s, save_frames=sv)),
            (
                "Ours_closed_loop",
                lambda s, sv: _run_hierarchical_episode(
                    env, ours_policy, s, save_frames=sv, record_storyboard=(use_drop and s == seed_start)
                ),
            ),
        ]
        for mname, fn in methods:
            recs = []
            saved_gif = False
            saved_storyboard_ok = False
            saved_storyboard_any = False
            for i in range(num_episodes):
                seed = seed_start + i
                want_sb = use_drop and mname == "Ours_closed_loop" and (not saved_storyboard_ok) and i < 5
                sv = (not saved_gif) or want_sb
                if mname == "Ours_closed_loop":
                    r = _run_hierarchical_episode(env, ours_policy, seed, save_frames=sv, record_storyboard=want_sb)
                else:
                    r = fn(seed, sv)
                if sv and r["frames"] and (r["success"] or i == num_episodes - 1 or use_drop):
                    gif_file = vid_path / f"{suite_name}_{mname}_s{seed}_{'ok' if r['success'] else 'fail'}.gif"
                    imageio.mimsave(gif_file, r["frames"], fps=10, loop=0)
                    saved_gif = True
                if r.get("storyboard"):
                    is_ideal_sb = bool(r["success"] and r["drop_injected"])
                    if is_ideal_sb or (not saved_storyboard_any):
                        sb_dir = out_path / "drop_storyboard"
                        sb_dir.mkdir(parents=True, exist_ok=True)
                        sb_meta = []
                        for k_idx, item in enumerate(r["storyboard"]):
                            img_name = f"event_{k_idx:02d}_t{item['t']}.png"
                            imageio.imwrite(sb_dir / img_name, item["frame"])
                            sb_meta.append({k: v for k, v in item.items() if k != "frame"} | {"file": img_name})
                        with open(sb_dir / "storyboard.json", "w", encoding="utf-8") as sf:
                            json.dump(sb_meta, sf, indent=2)
                        saved_storyboard_any = True
                        if is_ideal_sb:
                            saved_storyboard_ok = True
                recs.append(r)

            agg = _aggregate_suite(recs)
            all_results[suite_name][mname] = agg
            print(
                f"  [{mname:<16s}] succ={agg['success_count']:2d}/{agg['num_episodes']:2d} "
                f"({agg['success_rate']*100:5.1f}%) | sub={agg['mean_subtasks_completed']:.1f}/{agg['mean_subtasks_total']:.1f} "
                f"| api={agg['mean_api_calls']:.1f} | retry={agg['mean_retries']:.2f} replan={agg['mean_replans']:.2f}",
                flush=True,
            )

        bench_path = out_path / "longsort_benchmark_results.json"
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "executor_mode": executor_mode,
                    "vlm_probe": vlm_client.telemetry.probe_history,
                    "active_vlm": vlm_client.telemetry.active_model,
                    "suites": all_results,
                },
                f,
                indent=2,
            )
    print(f"\nSaved benchmark results -> {out_path / 'longsort_benchmark_results.json'}", flush=True)

    if run_ablations:
        n_ab = min(ablation_episodes, num_episodes)
        print(f"\n=== Closed-Loop Ablations on longsort_l2_ood (n={n_ab}, default reused from n={num_episodes}, executor={executor_mode}) ===", flush=True)
        ab_env = make_env("longsort_l2", split="ood", render_obs=True, rt_spp=2)
        ab_exec: Any = PrimitiveSubgoalRunner(ab_env) if executor_mode == "primitive" else neural_atomic_runner
        ab_out: dict[str, Any] = {"_meta": {"executor_mode": executor_mode}}
        ab_path = out_path / "longsort_ablations.json"

        default_res = all_results.get("longsort_l2_ood", {}).get("Ours_closed_loop")
        if default_res is not None:
            reused = dict(default_res)
            reused["model"] = vlm_client.telemetry.active_model
            reused["note"] = "reused from main benchmark longsort_l2_ood"
            ab_out["ours_default_glm45v"] = reused
            print(
                f"  [ours_default_glm45v] (reused) succ={reused['success_count']:2d}/{reused['num_episodes']:2d} "
                f"({reused['success_rate']*100:5.1f}%) | api={reused['mean_api_calls']:.1f} | F1={reused['online_verifier_f1']}",
                flush=True,
            )
            with open(ab_path, "w", encoding="utf-8") as f:
                json.dump(ab_out, f, indent=2)

        ab_specs = [
            ("ab_no_wrist", "GLM-4.5V", True, False, 2, None),
            ("ab_window_k1", "GLM-4.5V", True, True, 1, None),
            ("ab_periodic_25", "GLM-4.5V", True, True, 2, 25),
            ("ab_qwen35", "Qwen3.5-Plus", True, True, 2, None),
            ("ab_glm4v_flash", "GLM-4V-Flash", True, True, 2, None),
        ]
        for name, mdl, ann, wrist, k_win, poll in ab_specs:
            c_ab = ParateraVLMClient(preferred_model=mdl, allow_fallback=False)
            pol_ab = HierarchicalVLMPolicy(
                executor=ab_exec,
                vlm_client=c_ab,
                mode="ours",
                annotate_zones=ann,
                include_wrist=wrist,
                window_k=k_win,
                poll_interval_steps=poll,
                async_verify=False,
            )
            recs = [_run_hierarchical_episode(ab_env, pol_ab, seed_start + i) for i in range(n_ab)]
            c_ab.close()
            agg = _aggregate_suite(recs)
            agg["model"] = mdl
            agg["executor_mode"] = executor_mode
            ab_out[name] = agg
            print(
                f"  [{name:<18s}] succ={agg['success_count']:2d}/{n_ab} ({agg['success_rate']*100:5.1f}%) "
                f"| api={agg['mean_api_calls']:.1f} | F1={agg['online_verifier_f1']}",
                flush=True,
            )
            with open(ab_path, "w", encoding="utf-8") as f:
                json.dump(ab_out, f, indent=2)
        print(f"Saved ablation results -> {ab_path}", flush=True)

    vlm_client.close()


if __name__ == "__main__":
    tyro.cli(main)
