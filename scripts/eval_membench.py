"""Unified closed-loop evaluation runner for ALL 5 SO101-MemBench suites (M1-M5) via EmbodiedSkillAgent."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from eai_so101.envs.membench import (
    CountAndStopEnv,
    DynamicSwapPairEnv,
    FlashCueSortEnv,
    HiddenCupRetrieveEnv,
    OccludedReturnEnv,
    SimonSaysSequenceEnv,
)
from eai_so101.vlm.client import ParateraVLMClient, read_api_key_file
from eai_so101.vlm.skill_agent import EmbodiedSkillAgent


def _eval_task(
    agent: EmbodiedSkillAgent,
    env_cls,
    name: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    max_steps: int = 950,
    memoryless_skip_cue: bool = False,
) -> dict[str, Any]:
    env = env_cls(render_obs=True, rt_spp=4, max_steps=max_steps)
    episodes: list[dict[str, Any]] = []
    succ = 0
    t0 = time.time()

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        obs["prompt"] = env.prompt
        agent.reset()

        steps = 0
        term = False
        trunc = False
        info: dict[str, Any] = {}
        while not (term or trunc) and steps < max_steps:
            obs["prompt"] = env.prompt
            if memoryless_skip_cue and steps < env.cue_steps:
                # Memoryless baseline: waits blindly during cue without recording keyframes, then sees only post-cue frame
                from eai_so101.constants import ARM_HOME_QPOS
                action = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
            else:
                action = agent.get_step_action(obs)
            obs, _, term, trunc, info = env.step(action)
            steps += 1

        ok = bool(info.get("success", False))
        succ += int(ok)
        wm_info = {}
        if agent.working_memory is not None:
            wm_info = {
                "keyframes": [k.step for k in agent.kf_memory.keyframes],
                "ordered_sequence": agent.working_memory.ordered_sequence,
                "cue_bindings": agent.working_memory.cue_bindings,
                "init_coords": agent.working_memory.initial_object_coords_1000,
                "concrete": agent.working_memory.concrete_task_instruction[:140],
            }
        rec = {
            "seed": seed,
            "success": ok,
            "steps": steps,
            "subtasks_completed": len(agent.completed_steps),
            "env_info": {k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items() if k != "success"},
            "memory": wm_info,
        }
        episodes.append(rec)
        print(
            f"[{name}] seed={seed} success={ok} steps={steps} sub={rec['subtasks_completed']} info={rec['env_info']}",
            flush=True,
        )

    env.close()
    return {
        "task": name,
        "success_count": succ,
        "num_episodes": len(episodes),
        "success_rate": succ / max(len(episodes), 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "episodes": episodes,
    }


def main(
    pick_ckpt: str = "outputs/runs/vp_moe_pick_v4_360x480_d384/best.pt",
    place_ckpt: str = "outputs/runs/vp_moe_place_v3_360x480_d384/best.pt",
    out_dir: str = "outputs/eval/membench_unified",
    seeds: tuple[int, ...] = (0, 1, 2),
    replan_every: int = 32,
    temporal_ensemble: bool = False,
    only: str = "all",
    api_key_file: str = "/root/paratera_key",
) -> None:
    os.environ["PARATERA_API_KEY"] = read_api_key_file(api_key_file)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    client = ParateraVLMClient()

    agent_mem = EmbodiedSkillAgent.from_checkpoints(
        pick_ckpt=pick_ckpt,
        place_ckpt=place_ckpt,
        vlm_client=client,
        device="cuda",
        replan_every=replan_every,
        temporal_ensemble=temporal_ensemble,
        window_k=2,
        max_retries_per_step=2,
        enforce_reachability=True,
        free_place_mode="auto",
        retract_on_retry="only_when_needed",
        enable_memory=True,
    )

    all_tasks = [
        ("M1_FlashCueSort", FlashCueSortEnv, 950),
        ("M2_HiddenCupRetrieve", HiddenCupRetrieveEnv, 420),
        ("M3_OccludedReturn", OccludedReturnEnv, 950),
        ("M4_CountAndStop", CountAndStopEnv, 1250),
        ("M5_SimonSaysSequence", SimonSaysSequenceEnv, 950),
        ("M6_DynamicSwapPair", DynamicSwapPairEnv, 650),
    ]
    selected = [t for t in all_tasks if only == "all" or only.lower() in t[0].lower()]

    summary: dict[str, Any] = {"with_memory": {}, "memoryless_baseline": {}}
    for tname, cls, ms in selected:
        print(f"\n=== [WITH MEMORY] {tname} ===", flush=True)
        res = _eval_task(agent_mem, cls, f"mem_{tname}", seeds=seeds, max_steps=ms)
        summary["with_memory"][tname] = res
        (out_path / f"mem_{tname}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    if only == "all":
        # Quick memoryless baseline on M1 & M5 (2 seeds each) for direct ablation
        agent_nomem = EmbodiedSkillAgent.from_checkpoints(
            pick_ckpt=pick_ckpt,
            place_ckpt=place_ckpt,
            vlm_client=client,
            device="cuda",
            replan_every=replan_every,
            temporal_ensemble=temporal_ensemble,
            window_k=2,
            max_retries_per_step=2,
            enforce_reachability=True,
            free_place_mode="auto",
            retract_on_retry="only_when_needed",
            enable_memory=False,
        )
        for tname, cls, ms in [
            ("M1_FlashCueSort", FlashCueSortEnv, 950),
            ("M5_SimonSaysSequence", SimonSaysSequenceEnv, 950),
        ]:
            print(f"\n=== [MEMORYLESS BASELINE] {tname} ===", flush=True)
            res = _eval_task(agent_nomem, cls, f"nomem_{tname}", seeds=seeds[:2], max_steps=ms, memoryless_skip_cue=True)
            summary["memoryless_baseline"][tname] = res
            (out_path / f"nomem_{tname}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== MEMBENCH_EVAL_DONE -> {out_path / 'summary.json'} ===", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
