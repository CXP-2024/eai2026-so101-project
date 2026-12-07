"""End-to-end closed-loop eval of v4 height-generalizable PickSkill on M2 Shell Game + L2-OOD regression."""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import tyro

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.envs.longsort import LongSortL2Env
from eai_so101.envs.membench import HiddenCupRetrieveEnv
from eai_so101.policies.lang_act import TextEncoderCache
from eai_so101.skills.base import SkillCall
from eai_so101.skills.motor_skills import PickSkill
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.memory import VisualKeyframeMemory, extract_working_memory_vlm
from eai_so101.vlm.skill_agent import EmbodiedSkillAgent

from eai_so101.policies.visual_prompt import draw_vlm_coordinate_grid

SLOT_ZONE = {0: "right", 1: "middle", 2: "left"}
ZONE_CUP_FALLBACK = {"right": (0.194, 0.498), "middle": (0.552, 0.493), "left": (0.884, 0.500)}


def _ground_cup_handle_vlm(client: ParateraVLMClient, front_rgb: np.ndarray, zone: str) -> tuple[float, float]:
    grid_img = draw_vlm_coordinate_grid(front_rgb)
    sys_p = (
        "You are a precise 2D visual grounding module. The image has a 0-1000 coordinate grid "
        "(RIGHT ZONE on image-left, MIDDLE ZONE in center, LEFT ZONE on image-right). "
        "Return ONLY valid JSON: {\"point\": [x, y]} for the exact center of the dark-gray TOP HANDLE KNOB "
        "of the requested gray cup."
    )
    usr_p = f"Locate the exact center [x, y] (0-1000) of the dark-gray TOP HANDLE KNOB on the gray cup in the {zone.upper()} ZONE."
    try:
        payload, _, _, _ = client.chat_vision_json(
            system_prompt=sys_p,
            user_text=usr_p,
            images=[("Front tabletop with 0-1000 grid:", grid_img)],
            max_tokens=120,
            temperature=0.0,
        )
        if isinstance(payload, dict) and isinstance(payload.get("point"), list) and len(payload["point"]) == 2:
            x, y = float(payload["point"][0]), float(payload["point"][1])
            if 50 <= x <= 950 and 200 <= y <= 820:
                return x / 1000.0, y / 1000.0
    except Exception:
        pass
    return ZONE_CUP_FALLBACK[zone]


def main(
    pick_ckpt: str = "outputs/runs/vp_moe_pick_v4_360x480_d384/best.pt",
    place_ckpt: str = "outputs/runs/vp_moe_place_v3_360x480_d384/best.pt",
    out_dir: str = "outputs/eval/v4_m2_suite",
    api_key_file: str = "/root/paratera_key",
) -> None:
    os.environ["PARATERA_API_KEY"] = Path(api_key_file).read_text(encoding="utf-8").strip()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    client = ParateraVLMClient()
    enc = TextEncoderCache(device="cuda")
    pick_sk = PickSkill(checkpoint_path=pick_ckpt, device="cuda", replan_every=32, text_encoder=enc, enforce_reachability=False)
    home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

    # 1. M2 Shell Game end-to-end (3 seeds: general VisualKeyframeMemory tracking -> v4 PickSkill lifting predicted cup!)
    env2 = HiddenCupRetrieveEnv(render_obs=True, rt_spp=4)
    m2_eps = []
    m2_succ = 0
    for seed in (0, 1, 2):
        obs, _ = env2.reset(seed=seed)
        kfm = VisualKeyframeMemory()
        for t in range(180):
            kfm.observe(t, obs["images"]["front"])
            if kfm.is_scene_settled(t, env2.prompt):
                break
            obs, _, _, _, _ = env2.step(home12)

        wm = extract_working_memory_vlm(client, kfm, env2.prompt)
        gt_zone = SLOT_ZONE[env2.target_final_slot]
        conc_low = wm.concrete_task_instruction.lower()
        pred_zone = "middle"
        for z in ("left", "middle", "right"):
            if f"{z} zone" in conc_low or f"{z} cup" in conc_low or f"in the {z}" in conc_low:
                pred_zone = z
                break

        arm = "left" if pred_zone in ("left", "middle") else "right"
        tgt_xy = _ground_cup_handle_vlm(client, obs["images"]["front"], pred_zone)
        # Allow up to 2 direct zero-retract attempts (90 steps each)
        info = {}
        ok = False
        for attempt in range(2):
            call = SkillCall(name="pick", arm=arm, target_xy=tgt_xy, prompt=f"{arm} arm: pick the gray cup")
            pick_sk.start(call, obs)
            for _ in range(92):
                act = pick_sk.step(obs)
                obs, _, term, trunc, info = env2.step(act)
                if info.get("success"):
                    ok = True
                    break
            if ok:
                break
        m2_succ += int(ok)
        rec = {
            "seed": seed,
            "success": ok,
            "gt_zone": gt_zone,
            "pred_zone": pred_zone,
            "tracked_ok": pred_zone == gt_zone,
            "cup_z": info.get("cup_z"),
            "target_color": env2.target_color,
            "swaps": env2.swaps,
        }
        m2_eps.append(rec)
        print(f"[M2_E2E] seed={seed} success={ok} track={pred_zone}=={gt_zone} cup_z={info.get('cup_z')}", flush=True)
    env2.close()

    # 2. L2-OOD regression check (3 seeds)
    agent = EmbodiedSkillAgent.from_checkpoints(
        pick_ckpt=pick_ckpt,
        place_ckpt=place_ckpt,
        vlm_client=client,
        device="cuda",
        replan_every=32,
        window_k=2,
        max_retries_per_step=2,
        enforce_reachability=False,
        free_place_mode="auto",
        retract_on_retry="only_when_needed",
        enable_memory=False,
    )
    env_l2 = LongSortL2Env(split="ood", render_obs=True, rt_spp=4)
    l2_eps = []
    l2_succ = 0
    for seed in (0, 1, 2):
        obs, _ = env_l2.reset(seed=seed)
        obs["prompt"] = env_l2.prompt
        agent.reset()
        info = {}
        for t in range(820):
            obs["prompt"] = env_l2.prompt
            act = agent.get_step_action(obs)
            obs, _, term, trunc, info = env_l2.step(act)
            if term or trunc:
                break
        ok = bool(info.get("success", False))
        l2_succ += int(ok)
        l2_eps.append({"seed": seed, "success": ok, "steps": t + 1, "sub": len(agent.completed_steps)})
        print(f"[L2_OOD_v4] seed={seed} success={ok} steps={t+1} sub={len(agent.completed_steps)}", flush=True)
    env_l2.close()

    summary = {"m2_e2e": {"success": m2_succ, "total": 3, "episodes": m2_eps}, "l2_ood": {"success": l2_succ, "total": 3, "episodes": l2_eps}}
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== V4_EVAL_DONE: M2={m2_succ}/3, L2_OOD={l2_succ}/3 ===", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
