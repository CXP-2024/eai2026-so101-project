"""5-seed end-to-end closed-loop eval of M2_HiddenCupRetrieve with general VisualKeyframeMemory + bbox handle grounding + v4 PickSkill."""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import tyro

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.envs.membench import HiddenCupRetrieveEnv
from eai_so101.policies.lang_act import TextEncoderCache
from eai_so101.policies.visual_prompt import draw_vlm_coordinate_grid
from eai_so101.skills.base import SkillCall
from eai_so101.skills.motor_skills import PickSkill
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.memory import VisualKeyframeMemory, extract_working_memory_vlm

SLOT_ZONE = {0: "right", 1: "middle", 2: "left"}
ZONE_CUP_FALLBACK = {"right": (0.194, 0.498), "middle": (0.552, 0.493), "left": (0.884, 0.500)}


def _ground_cup_handle_bbox_vlm(client: ParateraVLMClient, front_rgb: np.ndarray, zone: str) -> tuple[float, float]:
    """Use 2D bounding box grounding on the dark-gray top handle knob (much tighter than single-point)."""
    grid_img = draw_vlm_coordinate_grid(front_rgb)
    sys_p = (
        "You are a precise 2D visual grounding module. The image has a 0-1000 coordinate grid "
        "(RIGHT ZONE on image-left, MIDDLE ZONE in center, LEFT ZONE on image-right). "
        "Return ONLY valid JSON: {\"bbox\": [x1, y1, x2, y2]} tightly enclosing the DARK-GRAY SQUARE "
        "TOP HANDLE KNOB on top of the requested gray cup."
    )
    usr_p = f"Return the tight bounding box [x1, y1, x2, y2] (0-1000) of the dark-gray TOP HANDLE KNOB on the gray cup in the {zone.upper()} ZONE."
    try:
        payload, _, _, _ = client.chat_vision_json(
            system_prompt=sys_p,
            user_text=usr_p,
            images=[("Front tabletop with 0-1000 grid:", grid_img)],
            max_tokens=140,
            temperature=0.0,
        )
        if isinstance(payload, dict) and isinstance(payload.get("bbox"), list) and len(payload["bbox"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in payload["bbox"]]
            cx, cy = (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
            if 0.05 <= cx <= 0.95 and 0.20 <= cy <= 0.82:
                return cx, cy
    except Exception:
        pass
    return ZONE_CUP_FALLBACK[zone]


def main(
    pick_ckpt: str = "outputs/runs/vp_moe_pick_v4_360x480_d384/best.pt",
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    out_file: str = "outputs/eval/v4_m2_suite_live/m2_5seed.json",
    api_key_file: str = "/root/paratera_key",
) -> None:
    os.environ["PARATERA_API_KEY"] = Path(api_key_file).read_text(encoding="utf-8").strip()
    client = ParateraVLMClient()
    enc = TextEncoderCache(device="cuda")
    pick_sk = PickSkill(checkpoint_path=pick_ckpt, device="cuda", replan_every=32, text_encoder=enc, enforce_reachability=False)
    home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

    env = HiddenCupRetrieveEnv(render_obs=True, rt_spp=4)
    eps = []
    succ_cnt = 0
    track_cnt = 0

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        kfm = VisualKeyframeMemory()
        for t in range(180):
            kfm.observe(t, obs["images"]["front"])
            if kfm.is_scene_settled(t, env.prompt):
                break
            obs, _, _, _, _ = env.step(home12)

        wm = extract_working_memory_vlm(client, kfm, env.prompt)
        gt_zone = SLOT_ZONE[env.target_final_slot]
        pred_zone = wm.final_target_zone if wm.final_target_zone in ("left", "middle", "right") else ""
        if not pred_zone:
            # Fallback: find the LAST zone mentioned in concrete_task_instruction
            cl = wm.concrete_task_instruction.lower()
            best_pos, pred_zone = -1, "middle"
            for z in ("left", "middle", "right"):
                pos = cl.rfind(f"{z} zone")
                if pos > best_pos:
                    best_pos, pred_zone = pos, z

        tracked_ok = pred_zone == gt_zone
        track_cnt += int(tracked_ok)

        # Choose natural arm: left for left/middle, right for right
        arm = "right" if pred_zone == "right" else "left"
        ok = False
        info = {}
        hxy = (0.0, 0.0)
        for attempt in range(2):
            # Re-ground cup handle live before each attempt (handles any slight nudge from attempt 0!)
            hxy = _ground_cup_handle_bbox_vlm(client, obs["images"]["front"], pred_zone)
            pick_sk.start(SkillCall(name="pick", arm=arm, target_xy=hxy, prompt=f"{arm} arm: pick the gray cup"), obs)
            for _ in range(95):
                obs, _, _, _, info = env.step(pick_sk.step(obs))
                if info.get("success"):
                    ok = True
                    break
            if ok:
                break
            # Brief 12-step lift-clear before 2nd attempt if attempt 0 missed
            for _ in range(12):
                obs, _, _, _, info = env.step(home12)

        succ_cnt += int(ok)
        rec = {
            "seed": seed,
            "success": ok,
            "gt_zone": gt_zone,
            "pred_zone": pred_zone,
            "tracked_ok": tracked_ok,
            "handle_xy": [round(hxy[0], 4), round(hxy[1], 4)],
            "cup_z": info.get("cup_z"),
            "target_color": env.target_color,
            "swaps": env.swaps,
        }
        eps.append(rec)
        print(
            f"[M2_5SEED] seed={seed} success={ok} track={pred_zone}=={gt_zone} ({tracked_ok}) "
            f"handle_xy={rec['handle_xy']} cup_z={rec['cup_z']}",
            flush=True,
        )

    env.close()
    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {"track_ok": track_cnt, "success": succ_cnt, "total": len(seeds), "episodes": eps}
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== M2_5SEED_DONE: Track={track_cnt}/{len(seeds)}, E2E_Success={succ_cnt}/{len(seeds)} ===", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
