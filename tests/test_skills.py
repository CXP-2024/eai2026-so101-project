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
