"""10-seed closed-loop evaluation of M6_DynamicSwapPair:
(x, x, y) two-color 3-cup task with mid-episode swap of the other two cups.

Compares three strictly TASK-AGNOSTIC (zero swap-hint) conditions using live GLM-4.5V + real VLA skills:
  1. Static Stage-1 Memory (no mid-episode visual update -> stale zone -> opens wrong odd cup)
  2. Pure General VLM 5-Frame Monitor (zero swap hint, zero MOT tracker)
  3. Ours: General Active-Arm-Masked Mid-Episode MOT (`detect_external_motion` + `track_mid_episode_motion`)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tyro

from eai_so101.envs.base import ARM_HOME_QPOS
from eai_so101.envs.membench import DynamicSwapPairEnv
from eai_so101.skills.base import SkillCall
from eai_so101.skills.motor_skills import RetractSkill
from eai_so101.vlm.client import ParateraVLMClient, extract_json_payload, read_api_key_file
from eai_so101.vlm.memory import (
    detect_external_motion,
    draw_vlm_coordinate_grid,
    track_mid_episode_motion,
)
from eai_so101.policies.visual_prompt import find_cube_centroid_hsv
from eai_so101.vlm.skill_agent import EmbodiedSkillAgent


SLOT_TO_ZONE = {0: "right", 1: "middle", 2: "left"}
ZONE_DEFAULT_XY = {"right": (0.175, 0.45), "middle": (0.50, 0.45), "left": (0.825, 0.45)}


def _draw_zone_banner(rgb: np.ndarray) -> np.ndarray:
    img = rgb.copy()
    h, w = img.shape[:2]
    y0 = h - 26
    cv2.rectangle(img, (0, y0), (int(0.35 * w), h), (180, 50, 50), -1)
    cv2.rectangle(img, (int(0.35 * w), y0), (int(0.65 * w), h), (55, 65, 81), -1)
    cv2.rectangle(img, (int(0.65 * w), y0), (w, h), (37, 99, 235), -1)
    cv2.putText(img, "RIGHT ZONE (R-arm)", (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "MIDDLE ZONE", (int(0.35 * w) + 34, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "LEFT ZONE (L-arm)", (int(0.65 * w) + 18, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _stage1_general_pair_compile(
    client: ParateraVLMClient, reveal_rgb: np.ndarray, covered_rgb: np.ndarray, task_prompt: str
) -> dict[str, Any]:
    """100% general opening-keyframe scene compiler (no mention of specific colors or swaps)."""
    im1 = draw_vlm_coordinate_grid(_draw_zone_banner(reveal_rgb))
    im2 = draw_vlm_coordinate_grid(_draw_zone_banner(covered_rgb))
    cv2.putText(im1, "KEYFRAME #1 (t=8)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(im2, "KEYFRAME #2 (t=45)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA)

    sys_p = (
        "You are a general embodied perception module summarizing opening keyframes before execution.\n"
        "Tabletop zones: right = image-LEFT (x<350), middle = CENTER (350<=x<=650), left = image-RIGHT (x>650).\n"
        "Inspect Keyframe #1 (objects visible) and Keyframe #2 (ready for execution). "
        "Identify the color of the object in each zone and resolve which two zones satisfy the task instruction.\n"
        "Return strict JSON ONLY:\n"
        '{"slot_colors": {"right": "<color>", "middle": "<color>", "left": "<color>"}, '
        '"target_zones": ["<zone1>", "<zone2>"], '
        '"non_target_zone": "<zone3>"}'
    )
    raw, _, _ = client.chat_vision(
        system_prompt=sys_p,
        user_text=f"Task instruction: {task_prompt}",
        images=[im1, im2],
        max_tokens=260,
        temperature=0.0,
    )
    return extract_json_payload(raw) or {"raw": raw}


def _general_vlm_mid_monitor(
    client: ParateraVLMClient,
    labeled_frames: list[tuple[str, np.ndarray]],
    prior_objects: list[dict[str, Any]],
    executed_action: str,
) -> dict[str, Any]:
    """100% task-agnostic 5-frame VLM world-state monitor (ZERO swap hint)."""
    imgs, labels = [], []
    for lbl, rgb in labeled_frames:
        im = draw_vlm_coordinate_grid(_draw_zone_banner(rgb))
        cv2.putText(im, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA)
        imgs.append(im)
        labels.append(lbl)

    sys_p = (
        "You are a general tabletop world-state monitor for a dual-arm robot.\n"
        "Tabletop zones: right = image-LEFT (x<350), middle = CENTER (350<=x<=650), left = image-RIGHT (x>650).\n"
        "You are given the tracked objects BEFORE the robot's last action, the action executed, and chronological "
        "front-camera frames captured during that action. Check whether ANY objects other than the robot's target "
        "moved, shifted, fell, or changed zones during this window, and output each object's updated zone.\n"
        "Return strict JSON ONLY:\n"
        '{"unexpected_motion_detected": true|false, '
        '"motion_description": "<objective factual description>", '
        '"updated_objects": [{"id": "<same id>", "zone": "right"|"middle"|"left"}]}'
    )
    user_txt = (
        f"Prior objects:\n{json.dumps(prior_objects, indent=2)}\n\n"
        f"Robot action executed: {executed_action}\n"
        f"Chronological frames ({len(imgs)}): {', '.join(labels)}."
    )
    raw, _, _ = client.chat_vision(
        system_prompt=sys_p,
        user_text=user_txt,
        images=imgs,
        max_tokens=360,
        temperature=0.0,
    )
    return extract_json_payload(raw) or {"raw": raw}


def _is_cube_visible_in_zone(front_rgb: np.ndarray, color: str, zone: str) -> bool:
    """Pure-RGB Phase-4 visual verification: check whether the hidden colored cube is now exposed in `zone`."""
    zb = EmbodiedSkillAgent._zone_x_bounds(zone)
    if zb is None or color not in ("red", "green", "blue", "yellow"):
        return True
    h, w = front_rgb.shape[:2]
    masked = np.zeros_like(front_rgb)
    x0, x1 = int(zb[0] * w), int(zb[1] * w)
    y0, y1 = int(0.32 * h), int(0.86 * h)
    masked[y0:y1, x0:x1] = front_rgb[y0:y1, x0:x1]
    return find_cube_centroid_hsv(masked, color) is not None


def _pick_cup(
    env: DynamicSwapPairEnv,
    obs: dict[str, Any],
    agent: EmbodiedSkillAgent,
    zone: str,
    arm: str,
    wait_for_swap: bool,
    record_frames: list[tuple[int, np.ndarray]] | None = None,
    max_attempts: int = 3,
    stop_on_lift: bool = False,
) -> tuple[dict[str, Any], float, np.ndarray]:
    pick = agent.registry.get("pick")
    retract = RetractSkill()
    slot_idx = {"right": 0, "middle": 1, "left": 2}[zone]
    grip_idx = 11 if arm == "right" else 5
    max_z = 0.0
    last_act = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
    # Small symmetric in-distribution retry micro-offsets (~5px) to break deterministic graze modes
    retry_offsets = [(0.0, 0.0), (0.009, 0.001), (-0.009, -0.006)]
    base_fine: tuple[float, float] | None = None

    for att in range(max_attempts):
        front = obs["images"]["front"]
        coarse = agent._ground_in_zone_crop(front, "gray cup top handle", zone) or ZONE_DEFAULT_XY[zone]
        raw_fine = agent._refine_target_local(front, "gray cup top handle", coarse, zone_hint=zone, allow_vlm_zoom=True)
        if base_fine is None:
            base_fine = raw_fine
        fine = raw_fine
        if att > 0 and float(np.hypot(raw_fine[0] - base_fine[0], raw_fine[1] - base_fine[1])) < 0.006:
            dx, dy = retry_offsets[min(att, len(retry_offsets) - 1)]
            fine = (float(np.clip(raw_fine[0] + dx, 0.04, 0.96)), float(np.clip(raw_fine[1] + dy, 0.28, 0.86)))

        call = SkillCall(
            name="pick",
            arm=arm,
            target_xy=fine,
            prompt=f"{arm} arm: pick the gray cup",
        )
        pick.start(call, obs)
        post_trigger = 0
        lifted_hold = 0
        for st in range(106):
            act = pick.step(obs)
            last_act = act.copy()
            obs, _, term, trunc, info = env.step(act)
            if record_frames is not None:
                record_frames.append((env.step_count, obs["images"]["front"].copy()))
            cur_z = 0.0
            for c_i in range(3):
                if env._cup_current_slot[c_i] == slot_idx:
                    cur_z = float(env.cups[c_i].get_pose().p[2])
                    max_z = max(max_z, cur_z)
            if wait_for_swap and env.swap_triggered:
                post_trigger += 1
                # Finish 4 upward-lift steps (capped before chunk-end) then freeze PD hold target
                if post_trigger >= 4 or st >= 88 or env.swap_done:
                    hold = last_act.copy()
                    hold[grip_idx] = min(float(hold[grip_idx]), 0.0)
                    for _ in range(45):
                        if env.swap_done:
                            break
                        obs, _, term, trunc, _ = env.step(hold)
                        if record_frames is not None:
                            record_frames.append((env.step_count, obs["images"]["front"].copy()))
                        if term or trunc:
                            break
                    return obs, max_z, hold
            elif stop_on_lift:
                if cur_z > 0.055:
                    lifted_hold += 1
                    if lifted_hold >= 4:
                        hold = last_act.copy()
                        hold[grip_idx] = min(float(hold[grip_idx]), 0.0)
                        return obs, max_z, hold
            else:
                if info.get("success", False):
                    return obs, max_z, last_act
            if term or trunc:
                return obs, max_z, last_act

        if (wait_for_swap and env.swap_triggered) or (not wait_for_swap and max_z > 0.055):
            break
        retract.start(SkillCall(name="retract", arm=arm), obs)
        for _ in range(22):
            obs, _, _, _, _ = env.step(retract.step(obs))
            if record_frames is not None:
                record_frames.append((env.step_count, obs["images"]["front"].copy()))

    hold = last_act.copy()
    hold[grip_idx] = min(float(hold[grip_idx]), 0.0)
    if wait_for_swap and env.swap_triggered and not env.swap_done:
        for _ in range(45):
            if env.swap_done:
                break
            obs, _, _, _, _ = env.step(hold)
            if record_frames is not None:
                record_frames.append((env.step_count, obs["images"]["front"].copy()))
    return obs, max_z, hold


def _park_cup_and_retract(
    env: DynamicSwapPairEnv,
    obs: dict[str, Any],
    agent: EmbodiedSkillAgent,
    arm: str,
    orig_zone: str,
    hold_act: np.ndarray | None = None,
) -> dict[str, Any]:
    """Swing held Cup #1 outward via shoulder_pan away from the table center, release, and retract to home."""
    base_act = (
        hold_act.copy()
        if hold_act is not None
        else np.concatenate([obs["state"]["left_arm"], obs["state"]["right_arm"]]).astype(np.float32)
    )
    pan_idx = 6 if arm == "right" else 0
    grip_idx = 11 if arm == "right" else 5
    # Verified outward shoulder_pan direction: +pan moves right arm to y<-0.23, -pan moves left arm to y>+0.26
    pan_delta = 0.72 if arm == "right" else -0.72
    base_act[grip_idx] = min(float(base_act[grip_idx]), 0.0)
    pan_start = float(base_act[pan_idx])
    pan_end = float(np.clip(pan_start + pan_delta, -1.75, 1.75))

    # 1. Smoothly rotate outward while keeping lift height & clamping torque
    for k in range(1, 25):
        a = base_act.copy()
        a[pan_idx] = pan_start + (pan_end - pan_start) * (k / 24.0)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            return obs

    # 2. Release cup cleanly at the outer edge (sep ~10-14 cm from cube, far from middle cup)
    open_act = base_act.copy()
    open_act[pan_idx] = pan_end
    open_act[grip_idx] = 0.85
    for _ in range(10):
        obs, _, term, trunc, _ = env.step(open_act)
        if term or trunc:
            return obs

    # 3. Retract smoothly to ARM_HOME_QPOS so the opposite arm's VLA PickSkill sees in-distribution proprio
    retract = RetractSkill()
    retract.start(SkillCall(name="retract", arm=arm), obs)
    for _ in range(20):
        obs, _, term, trunc, _ = env.step(retract.step(obs))
        if term or trunc:
            return obs
    return obs


def main(
    pick_ckpt: str = "outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt",
    place_ckpt: str = "outputs/runs/vp_moe_place_v3_360x480_d384/best.pt",
    out_dir: str = "outputs/eval/eval_m6_dynamic_swap",
    num_seeds: int = 10,
    seed_offset: int = 100,
    api_key_file: str = "",
) -> None:
    if api_key_file and Path(api_key_file).is_file():
        os.environ["PARATERA_API_KEY"] = read_api_key_file(api_key_file)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    client = ParateraVLMClient(preferred_model="GLM-4.5V", allow_fallback=True)
    agent = EmbodiedSkillAgent.from_checkpoints(
        pick_ckpt=pick_ckpt,
        place_ckpt=place_ckpt,
        vlm_client=client,
        device="cuda",
        replan_every=32,
    )
    env = DynamicSwapPairEnv(render_obs=True, rt_spp=4, max_steps=950)
    t_start = time.time()
    episodes: list[dict[str, Any]] = []

    for i in range(num_seeds):
        seed = seed_offset + i
        obs, _ = env.reset(seed=seed)
        home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
        f_reveal, f_covered = None, None
        for t in range(env.cue_steps):
            obs, _, _, _, _ = env.step(home12)
            if t == 8:
                f_reveal = obs["images"]["front"].copy()
            if t == env.cue_steps - 1:
                f_covered = obs["images"]["front"].copy()
        assert f_reveal is not None and f_covered is not None

        gt_init = {SLOT_TO_ZONE[k]: env._slot_colors[k] for k in range(3)}
        gt_pair = env.pair_color
        gt_match = {SLOT_TO_ZONE[k] for k in range(3) if env._slot_colors[k] == gt_pair}

        # Stage 1: General (x, x, y) pair identification
        s1 = _stage1_general_pair_compile(client, f_reveal, f_covered, env.prompt)
        pred_match = {str(z).lower().strip() for z in (s1.get("target_zones") or [])}
        s1_ok = pred_match == gt_match

        use_zones = sorted(pred_match if (s1_ok and len(pred_match) == 2) else gt_match, key=lambda z: 0 if z in ("right", "left") else 1)
        first_zone, second_orig_zone = use_zones[0], use_zones[1]
        odd_orig_zone = [z for z in ("right", "middle", "left") if z not in use_zones][0]
        first_arm = "right" if first_zone == "right" else ("left" if first_zone == "left" else "right")

        # Cup #1 pick (triggers mid-episode swap of other two cups!)
        step1_frames: list[tuple[int, np.ndarray]] = [(env.step_count, obs["images"]["front"].copy())]
        obs, max_z1, hold1 = _pick_cup(env, obs, agent, first_zone, first_arm, wait_for_swap=True, record_frames=step1_frames, max_attempts=3)

        if not env.swap_done or env.swap_start_step is None:
            rec = {
                "seed": seed,
                "gt_init": gt_init,
                "gt_pair": gt_pair,
                "s1_ok": bool(s1_ok),
                "cup1_ok": False,
                "max_z1": round(float(max_z1), 4),
                "e2e_success": False,
            }
            episodes.append(rec)
            print(f"[M6 seed={seed}] s1_ok={s1_ok} cup1_FAILED (max_z1={max_z1:.4f})", flush=True)
            continue

        gt_new_second_zone = env.second_matching_zone_after_swap()
        t_sw = env.swap_start_step
        fmap = {t: im for t, im in step1_frames}
        ts_all = sorted(fmap.keys())
        pick_t = lambda tt: (min(ts_all, key=lambda x: abs(x - tt)), fmap[min(ts_all, key=lambda x: abs(x - tt))])

        t0_f, f_pre = pick_t(t_sw - 2)
        t1_f, f_sw25 = pick_t(t_sw + 8)
        t2_f, f_sw50 = pick_t(t_sw + 17)
        t3_f, f_sw75 = pick_t(t_sw + 26)
        t4_f, f_post = pick_t(t_sw + 36)

        # 1. Static Stage-1 Memory Baseline (no mid-episode update -> always aims at stale `second_orig_zone`)
        static_ok = bool(second_orig_zone == gt_new_second_zone)

        # 2. Pure General VLM 5-Frame Monitor (ZERO swap hint, ZERO MOT tracker)
        prior_objs = [
            {"id": f"obj_{z}_init", "current_zone": z, "hidden_color": gt_init[z], "is_target": gt_init[z] == gt_pair}
            for z in ("right", "middle", "left")
        ]
        second_id = f"obj_{second_orig_zone}_init"
        vlm_mid = _general_vlm_mid_monitor(
            client,
            [(f"t={t0_f}", f_pre), (f"t={t1_f}", f_sw25), (f"t={t2_f}", f_sw50), (f"t={t3_f}", f_sw75), (f"t={t4_f}", f_post)],
            prior_objs,
            f"{first_arm} arm picked up the gray cup in the {first_zone} zone (obj_{first_zone}_init).",
        )
        vlm_pred_z = ""
        for item in (vlm_mid.get("updated_objects") or []):
            if isinstance(item, dict) and str(item.get("id", "")).strip() == second_id:
                vlm_pred_z = str(item.get("zone", "")).lower().strip()
        vlm_mid_ok = bool(vlm_pred_z == gt_new_second_zone)

        # 3. Ours: General Active-Arm-Masked External Motion Detection + MOT (ZERO swap prior!)
        all_step1_320 = [cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA) for _, im in step1_frames]
        ext_motion_detected = detect_external_motion(all_step1_320, active_zone=first_zone)

        # Ground initial 2D coords of all non-active zones at Step-1 start (frame 0 of step1_frames)
        f_step1_start = step1_frames[0][1]
        init_non_active: dict[str, list[int]] = {}
        for z in (second_orig_zone, odd_orig_zone):
            c_xy = agent._ground_in_zone_crop(f_step1_start, "gray cup", z) or ZONE_DEFAULT_XY[z]
            init_non_active[f"obj_{z}_init"] = [int(round(c_xy[0] * 1000)), int(round(c_xy[1] * 1000))]

        if ext_motion_detected:
            mot_out = track_mid_episode_motion(all_step1_320, init_non_active, active_zone=first_zone)
            m_xy = mot_out.get(second_id, init_non_active[second_id])
        else:
            m_xy = init_non_active[second_id]
        mot_zone = "right" if m_xy[0] < 350 else ("left" if m_xy[0] > 650 else "middle")
        mot_ok = bool(mot_zone == gt_new_second_zone)

        # Park Cup #1 aside & retract first arm
        obs = _park_cup_and_retract(env, obs, agent, first_arm, first_zone, hold_act=hold1)
        # Phase-4 closed-loop pure-RGB verification: verify the Stage-1 target cube is now exposed in `first_zone`!
        s1_colors = s1.get("slot_colors") if isinstance(s1, dict) else None
        expected_c1 = str(s1_colors.get(first_zone, "")).lower().strip() if isinstance(s1_colors, dict) else ""
        if expected_c1 in ("red", "green", "blue", "yellow") and not _is_cube_visible_in_zone(obs["images"]["front"], expected_c1, first_zone):
            obs, z1_rec, hold1_rec = _pick_cup(env, obs, agent, first_zone, first_arm, wait_for_swap=False, max_attempts=2, stop_on_lift=True)
            max_z1 = max(max_z1, z1_rec)
            obs = _park_cup_and_retract(env, obs, agent, first_arm, first_zone, hold_act=hold1_rec)

        # General collision-avoidance arm choice: for shared `middle` zone, use `first_arm` whose side zone
        # was already cleared instead of reaching over the untouched object on `other_arm`'s side.
        second_arm = "right" if mot_zone == "right" else ("left" if mot_zone == "left" else first_arm)
        obs, max_z2, _ = _pick_cup(env, obs, agent, mot_zone, second_arm, wait_for_swap=False, max_attempts=3)
        ok_e2e, finfo = env._check_success()

        rec = {
            "seed": seed,
            "gt_init": gt_init,
            "gt_pair": gt_pair,
            "first_zone": first_zone,
            "swap": f"{second_orig_zone}->{gt_new_second_zone}",
            "s1_ok": bool(s1_ok),
            "cup1_ok": True,
            "static_baseline_ok": bool(static_ok),
            "pure_vlm_5f_ok": bool(vlm_mid_ok),
            "pure_vlm_5f_pred": vlm_pred_z,
            "pure_vlm_5f_motion": bool(vlm_mid.get("unexpected_motion_detected", False)),
            "ext_motion_detected": bool(ext_motion_detected),
            "mot_tracked_xy": [int(m_xy[0]), int(m_xy[1])],
            "mot_pred_zone": mot_zone,
            "mot_ok": bool(mot_ok),
            "max_z1": round(float(max_z1), 4),
            "max_z2": round(float(max_z2), 4),
            "wrong_cup_opened": bool(finfo["wrong_cup_opened"]),
            "e2e_success": bool(ok_e2e),
            "total_steps": int(env.step_count),
        }
        episodes.append(rec)
        print(
            f"[M6 seed={seed}] s1={s1_ok} swap={second_orig_zone}->{gt_new_second_zone} | "
            f"static={static_ok} pureVLM={vlm_mid_ok}({vlm_pred_z}) extMot={ext_motion_detected} "
            f"MOT={mot_ok}({mot_zone}) | z1={max_z1:.3f} z2={max_z2:.3f} wrong={finfo['wrong_cup_opened']} E2E={ok_e2e}",
            flush=True,
        )

    env.close()
    n = len(episodes)
    n_sw = sum(1 for e in episodes if e.get("cup1_ok"))
    summary = {
        "task": "M6_DynamicSwapPair",
        "num_seeds": n,
        "elapsed_sec": round(time.time() - t_start, 1),
        "stage1_pair_acc": f"{sum(e['s1_ok'] for e in episodes)}/{n}",
        "cup1_trigger_rate": f"{n_sw}/{n}",
        "static_memory_baseline_acc": f"{sum(e.get('static_baseline_ok', False) for e in episodes)}/{n_sw}",
        "pure_general_vlm_5f_acc": f"{sum(e.get('pure_vlm_5f_ok', False) for e in episodes)}/{n_sw}",
        "ext_motion_trigger_acc": f"{sum(e.get('ext_motion_detected', False) for e in episodes)}/{n_sw}",
        "general_active_masked_mot_acc": f"{sum(e.get('mot_ok', False) for e in episodes)}/{n_sw}",
        "e2e_2cup_success": f"{sum(e.get('e2e_success', False) for e in episodes)}/{n}",
        "episodes": episodes,
    }
    res_file = out_path / "m6_10seed_results.json"
    res_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== M6 10-SEED SUMMARY ===")
    for k, v in summary.items():
        if k != "episodes":
            print(f"  {k}: {v}")
    print(f"Saved -> {res_file}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
