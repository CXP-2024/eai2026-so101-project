"""Unit tests for the modular PhysicalSkill / SkillRegistry / EmbodiedSkillAgent interface."""

from __future__ import annotations

import numpy as np
import pytest

from eai_so101.constants import ARM_HOME_QPOS
from eai_so101.skills import PhysicalSkill, PickSkill, RetractSkill, SkillCall, SkillRegistry, SkillSpec


class DummyMotorSkill(PhysicalSkill):
    def __init__(self, name: str, action_val: float, min_nx: float = 0.0) -> None:
        self._spec = SkillSpec(
            name=name,
            description=f"Dummy {name} skill",
            parameters={
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_xy": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["arm", "target_xy"],
            },
        )
        self.action_val = action_val
        self.min_nx = min_nx
        self.started_calls: list[SkillCall] = []

    @property
    def spec(self) -> SkillSpec:
        return self._spec

    def check_preconditions(self, call: SkillCall, obs: dict) -> tuple[bool, str]:
        if call.target_xy is None:
            return False, "missing target_xy"
        if call.arm == "left" and call.target_xy[0] < self.min_nx:
            return False, f"nx={call.target_xy[0]:.3f} outside left reach"
        return True, ""

    def start(self, call: SkillCall, obs: dict) -> None:
        self.started_calls.append(call)

    def step(self, obs: dict) -> np.ndarray:
        return np.full(12, self.action_val, dtype=np.float32)


def test_skill_registry_aliases_and_openai_tools() -> None:
    reg = SkillRegistry()
    reg.register(DummyMotorSkill("pick", 1.0))
    reg.register(DummyMotorSkill("place", 2.0), aliases=("place_in_zone", "place_on"))
    reg.register(RetractSkill(duration_steps=6))

    assert reg.has("pick")
    assert reg.has("place_in_zone")
    assert reg.has("place_on")
    assert reg.get("place_on").name == "place"

    tools = reg.to_openai_tools()
    assert len(tools) == 3
    assert {t["function"]["name"] for t in tools} == {"pick", "place", "retract"}

    prompt_txt = reg.render_prompt_block()
    assert "`pick(" in prompt_txt and "`place(" in prompt_txt and "`retract(" in prompt_txt

    with pytest.raises(KeyError):
        reg.get("nonexistent_skill")


def test_pick_reachability_precondition() -> None:
    # Verify PickSkill's precondition check without loading a checkpoint
    sk = object.__new__(PickSkill)
    sk.enforce_reachability = True

    ok, _ = sk.check_preconditions(SkillCall(name="pick", arm="left", target_xy=(0.55, 0.50)), {})
    assert ok

    ok_bad, reason = sk.check_preconditions(SkillCall(name="pick", arm="left", target_xy=(0.39, 0.50)), {})
    assert not ok_bad
    assert "left-arm reach" in reason

    ok_r, reason_r = sk.check_preconditions(SkillCall(name="pick", arm="right", target_xy=(0.70, 0.50)), {})
    assert not ok_r
    assert "right-arm reach" in reason_r


def test_retract_skill_smooth_completion() -> None:
    sk = RetractSkill(duration_steps=6)
    obs = {
        "state": {
            "left_arm": np.ones(6, dtype=np.float32),
            "right_arm": ARM_HOME_QPOS.astype(np.float32),
        }
    }
    sk.start(SkillCall(name="retract", arm="left"), obs)
    last_act = None
    done_event = None
    for step_i in range(1, 10):
        last_act = sk.step(obs)
        done_event = sk.check_local_done(obs, step_i)
        if done_event is not None:
            break
    assert done_event == "retract_done"
    assert last_act is not None and last_act.shape == (12,)
    assert np.allclose(last_act[:6], ARM_HOME_QPOS, atol=1e-4)


def _render_synth_video(
    trajs: dict[str, list[tuple[float, float]]],
    n_frames: int = 50,
    tw: int = 320,
    th: int = 240,
) -> list[np.ndarray]:
    import cv2

    frames: list[np.ndarray] = []
    for t in range(n_frames):
        img = np.full((th, tw, 3), 210, dtype=np.uint8)
        for pts in trajs.values():
            x, y = pts[t]
            cv2.circle(img, (int(round(x / 1000.0 * tw)), int(round(y / 1000.0 * th))), 14, (85, 88, 92), -1)
        frames.append(img)
    return frames


def _cosine_traj(
    p0: tuple[float, float],
    p1: tuple[float, float],
    n: int = 50,
    t0: int = 8,
    t1: int = 38,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for t in range(n):
        a = float(np.clip((t - t0) / max(1, t1 - t0), 0.0, 1.0))
        a = 0.5 - 0.5 * float(np.cos(np.pi * a))
        pts.append((p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1])))
    return pts


def test_track_objects_mot_free_slides_all_directions() -> None:
    from eai_so101.vlm.memory import track_objects_mot

    # Pure vertical (depth-axis) slide + stationary neighbor
    trajs_v = {
        "a": _cosine_traj((500, 300), (500, 720)),
        "b": _cosine_traj((220, 500), (220, 500)),
    }
    pred_v = track_objects_mot(_render_synth_video(trajs_v), {"a": [500, 300], "b": [220, 500]})
    assert np.hypot(pred_v["a"][0] - 500, pred_v["a"][1] - 720) < 25.0
    assert np.hypot(pred_v["b"][0] - 220, pred_v["b"][1] - 500) < 10.0

    # Diagonal free slide to arbitrary empty spot
    trajs_d = {
        "a": _cosine_traj((200, 300), (780, 720)),
        "b": _cosine_traj((800, 300), (800, 300)),
    }
    pred_d = track_objects_mot(_render_synth_video(trajs_d), {"a": [200, 300], "b": [800, 300]})
    assert np.hypot(pred_d["a"][0] - 780, pred_d["a"][1] - 720) < 25.0
    assert np.hypot(pred_d["b"][0] - 800, pred_d["b"][1] - 300) < 10.0


def test_track_objects_mot_full_occlusion_crossing_cycles_and_mixed() -> None:
    from eai_so101.vlm.memory import track_objects_mot

    # 1) Direct X-crossing with 100% full overlap occlusion between identical textureless disks
    trajs_x = {
        "a": _cosine_traj((200, 300), (800, 700)),
        "b": _cosine_traj((800, 300), (200, 700)),
    }
    pred_x = track_objects_mot(_render_synth_video(trajs_x), {"a": [200, 300], "b": [800, 300]})
    assert np.hypot(pred_x["a"][0] - 800, pred_x["a"][1] - 700) < 25.0
    assert np.hypot(pred_x["b"][0] - 200, pred_x["b"][1] - 700) < 25.0

    # 2) 3-object cyclic rotation (A -> B -> C -> A)
    trajs_c = {
        "a": _cosine_traj((220, 340), (780, 340)),
        "b": _cosine_traj((780, 340), (500, 720)),
        "c": _cosine_traj((500, 720), (220, 340)),
    }
    pred_c = track_objects_mot(_render_synth_video(trajs_c), {"a": [220, 340], "b": [780, 340], "c": [500, 720]})
    assert np.hypot(pred_c["a"][0] - 780, pred_c["a"][1] - 340) < 25.0
    assert np.hypot(pred_c["b"][0] - 500, pred_c["b"][1] - 720) < 25.0
    assert np.hypot(pred_c["c"][0] - 220, pred_c["c"][1] - 340) < 25.0

    # 3) Simultaneous crossing (a, b) + independent vertical slide (c)
    trajs_m = {
        "a": _cosine_traj((200, 420), (520, 620)),
        "b": _cosine_traj((520, 420), (200, 620)),
        "c": _cosine_traj((820, 700), (820, 300)),
    }
    pred_m = track_objects_mot(_render_synth_video(trajs_m), {"a": [200, 420], "b": [520, 420], "c": [820, 700]})
    assert np.hypot(pred_m["a"][0] - 520, pred_m["a"][1] - 620) < 25.0
    assert np.hypot(pred_m["b"][0] - 200, pred_m["b"][1] - 620) < 25.0
    assert np.hypot(pred_m["c"][0] - 820, pred_m["c"][1] - 300) < 25.0


def test_track_objects_mot_ignores_static_flashes() -> None:
    import cv2
    from eai_so101.vlm.memory import track_objects_mot

    frames: list[np.ndarray] = []
    for t in range(40):
        img = np.full((240, 320, 3), 210, dtype=np.uint8)
        cv2.circle(img, (160, 120), 12, (60, 60, 200), -1)
        # Transient cue pad / halo flash in place
        if 5 <= t <= 18:
            cv2.rectangle(img, (142, 102), (178, 138), (255, 230, 80), 3)
        frames.append(img)
    pred = track_objects_mot(frames, {"red": [500, 500]})
    assert np.hypot(pred["red"][0] - 500, pred["red"][1] - 500) < 10.0


def test_mid_episode_active_masked_mot_tracks_external_swap():
    """Verify active-zone masking ignores wild arm motion in active zone while tracking external crossing swap."""
    from eai_so101.vlm.memory import detect_external_motion, track_mid_episode_motion

    H, W = 240, 320
    frames = []
    # 3 objects: active right-zone (x=60) has huge wild arm motion; middle (x=160) & left (x=265) swap!
    p_mid0 = np.array([160.0, 115.0])
    p_left0 = np.array([265.0, 115.0])
    for t in range(52):
        img = np.full((H, W, 3), 215, dtype=np.uint8)
        # Wild arm motion inside right zone (x in [15, 95])
        ax = int(55 + 25 * np.sin(t * 0.45))
        ay = int(100 + 40 * np.cos(t * 0.35))
        img[max(0, ay - 28) : min(H, ay + 28), max(0, ax - 24) : min(W, ax + 24)] = (240, 240, 240)
        # Smooth swap of middle <-> left during t=8..42
        if t < 8:
            pm, pl = p_mid0, p_left0
        elif t <= 42:
            u = (t - 8) / 34.0
            u = u * u * (3.0 - 2.0 * u)
            mid = 0.5 * (p_mid0 + p_left0)
            half = 0.5 * (p_left0 - p_mid0)
            arc = np.array([0.0, 22.0 * np.sin(np.pi * u)])
            pm = mid - np.cos(np.pi * u) * half + arc
            pl = mid + np.cos(np.pi * u) * half - arc
        else:
            pm, pl = p_left0, p_mid0
        for pt in (pm, pl):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            img[cy - 12 : cy + 12, cx - 12 : cx + 12] = (95, 100, 110)
        frames.append(img)

    assert detect_external_motion(frames, active_zone="right") is True
    init_coords = {
        "obj_middle": [int(round(p_mid0[0] / W * 1000)), int(round(p_mid0[1] / H * 1000))],
        "obj_left": [int(round(p_left0[0] / W * 1000)), int(round(p_left0[1] / H * 1000))],
    }
    res = track_mid_episode_motion(frames, init_coords, active_zone="right")
    assert res["obj_middle"][0] > 700, f"Expected obj_middle in left zone (>700), got {res}"
    assert 380 < res["obj_left"][0] < 620, f"Expected obj_left in middle zone, got {res}"


def test_detect_external_motion_silent_when_only_active_zone_moves():
    """Verify zero false positives on normal static tabletop tasks where only the active arm moves."""
    from eai_so101.vlm.memory import detect_external_motion

    H, W = 240, 320
    frames = []
    for t in range(30):
        img = np.full((H, W, 3), 215, dtype=np.uint8)
        # Only right zone (x < 0.35*W = 112) moves wildly
        ax = int(50 + 25 * np.sin(t * 0.5))
        ay = int(110 + 30 * np.cos(t * 0.4))
        img[ay - 20 : ay + 20, ax - 20 : ax + 20] = (40, 40, 40)
        # Static objects in middle and left
        img[105:125, 150:170] = (95, 100, 110)
        img[105:125, 255:275] = (95, 100, 110)
        frames.append(img)
    assert detect_external_motion(frames, active_zone="right") is False
