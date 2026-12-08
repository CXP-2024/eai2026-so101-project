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


def test_resolve_object_persistence_bijective_and_noise_rejection() -> None:
    from eai_so101.vlm.memory import KeyframeRecord, MotionTrail, _coord_x_to_zone, resolve_object_persistence

    dummy_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    init = {"red": [215, 465], "blue": [540, 445], "green": [855, 445]}

    # 1) Spurious cover shadow landing on an occupied object + table-rim shadow -> must be rejected
    kf_shadow = KeyframeRecord(
        step=35,
        rgb=dummy_rgb,
        patch_diff=20.0,
        motion_trails=[
            MotionTrail(start_norm=(0.856, 0.697), end_norm=(0.531, 0.603), confidence=0.8),
            MotionTrail(start_norm=(0.212, 0.701), end_norm=(0.097, 0.778), confidence=0.8),
        ],
    )
    # 2) Real (1, 2) swap + spurious 3rd shadow trail -> only (1, 2) swaps, no duplicate slot collision!
    kf_swap1 = KeyframeRecord(
        step=66,
        rgb=dummy_rgb,
        patch_diff=30.0,
        motion_trails=[
            MotionTrail(start_norm=(0.856, 0.572), end_norm=(0.544, 0.581), confidence=2.5),
            MotionTrail(start_norm=(0.534, 0.621), end_norm=(0.879, 0.452), confidence=2.5),
            MotionTrail(start_norm=(0.210, 0.440), end_norm=(0.546, 0.600), confidence=0.7),
        ],
    )
    # 3) Cross-table (0, 2) swap with one full trail + one partial mid-cross return trail + 1 noisy fragment
    kf_swap2 = KeyframeRecord(
        step=106,
        rgb=dummy_rgb,
        patch_diff=30.0,
        motion_trails=[
            MotionTrail(start_norm=(0.213, 0.596), end_norm=(0.760, 0.615), confidence=2.4),
            MotionTrail(start_norm=(0.380, 0.368), end_norm=(0.215, 0.573), confidence=1.6),
            MotionTrail(start_norm=(0.516, 0.662), end_norm=(0.728, 0.510), confidence=0.9),
        ],
    )
    tracked = resolve_object_persistence(init, [kf_shadow, kf_swap1, kf_swap2])
    zones = {k: _coord_x_to_zone(v[0]) for k, v in tracked.items()}
    # After (1,2): red@right, green@middle, blue@left. After (0,2): blue@right, green@middle, red@left.
    assert zones == {"red": "left", "green": "middle", "blue": "right"}
    assert len(set(zones.values())) == 3


def test_resolve_object_persistence_free_space_slide() -> None:
    from eai_so101.vlm.memory import KeyframeRecord, MotionTrail, _coord_x_to_zone, resolve_object_persistence

    dummy_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    init = {"red": [520, 460]}
    kf_slide = KeyframeRecord(
        step=50,
        rgb=dummy_rgb,
        patch_diff=25.0,
        motion_trails=[MotionTrail(start_norm=(0.515, 0.465), end_norm=(0.205, 0.480), confidence=2.0)],
    )
    tracked = resolve_object_persistence(init, [kf_slide])
    assert _coord_x_to_zone(tracked["red"][0]) == "right"
