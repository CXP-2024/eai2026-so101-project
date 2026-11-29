"""Unit tests for data I/O, VLM JSON parsing/schema, LongSort predicates, and monitor logic."""

from __future__ import annotations

import numpy as np

from eai_so101.data.io import available_image_views, decode_episode_frame, decode_episode_frames, save_episode_npz
from eai_so101.policies.hierarchical import HierarchicalVLMPolicy
from eai_so101.policies.lang_act import TextEncoderCache
from eai_so101.vlm.client import extract_json_payload
from eai_so101.vlm.monitor import MonitorDecision, MonitorStats
from eai_so101.vlm.schema import SubgoalStep, TaskPlan, VerificationResult, canonical_subtask_prompt


def test_jpeg_npz_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    front = rng.integers(0, 255, size=(5, 120, 160, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, size=(5, 120, 160, 3), dtype=np.uint8)
    p = tmp_path / "ep_0000.npz"
    save_episode_npz(
        p,
        {
            "left_arm": np.zeros((5, 6), dtype=np.float32),
            "right_arm": np.ones((5, 6), dtype=np.float32),
            "action": np.zeros((5, 6), dtype=np.float32),
            "image_front": front,
            "image_wrist": wrist,
            "prompt": np.asarray("Lift the red cube"),
        },
        jpeg_quality=95,
    )
    with np.load(p, allow_pickle=False) as d:
        assert sorted(available_image_views(d)) == ["front", "wrist"]
        f2 = decode_episode_frame(d, "front", 2)
        assert f2.shape == (120, 160, 3) and f2.dtype == np.uint8
        all_w = decode_episode_frames(d, "wrist")
        assert all_w.shape == (5, 120, 160, 3)


def test_extract_json_payload_variants():
    s1 = '```json\n{"steps": [{"arm": "right", "skill": "pick", "object_color": "red"}]}\n```'
    d1 = extract_json_payload(s1)
    assert isinstance(d1, dict) and len(d1["steps"]) == 1

    s2 = 'Here is the verification:\n{"satisfied": true, "confidence": 0.95, "failure_mode": "none",}'
    d2 = extract_json_payload(s2)
    assert d2["satisfied"] is True


def test_subgoal_step_canonicalization():
    s = SubgoalStep(0, "wrong_arm", "place_in_zone", "blue_cube", target_zone="left", slot="front")
    assert s.arm == "left"
    assert s.object_color == "blue"
    assert s.subtask_prompt == canonical_subtask_prompt("left", "place_in_zone", "blue", "left", slot="front")
    assert s.subtask_prompt == "left arm: place the blue cube in the left zone (front)"


def test_hierarchical_retry_rolls_back_place_to_pick():
    class _FakeExecutor:
        def __init__(self):
            self.prompts = []
            self.cleared = 0

        def reset(self):
            self.prompts.clear()

        def clear_chunk_cache(self):
            self.cleared += 1

        def get_step_action(self, obs, prompt_override=None):
            self.prompts.append(prompt_override)
            return np.zeros(12, dtype=np.float32)

    class _FakePlanner:
        def plan(self, front_rgb, instruction):
            s0 = SubgoalStep(0, "right", "pick", "red")
            s1 = SubgoalStep(1, "right", "place_in_zone", "red", target_zone="right")
            return TaskPlan(instruction=instruction, steps=[s0, s1])

    class _FakeMonitor:
        def __init__(self, decisions):
            self._decisions = list(decisions)
            self.stats = MonitorStats()

        def reset_episode(self):
            pass

        def reset_subgoal(self, keep_retries=False):
            pass

        def observe_step(self, obs, step):
            return self._decisions.pop(0) if self._decisions else MonitorDecision(action="continue")

    exec_mock = _FakeExecutor()
    mon_mock = _FakeMonitor(
        [
            MonitorDecision(action="continue"),
            MonitorDecision(action="advance", trigger_event="gripper_close_lift"),
            MonitorDecision(
                action="retry",
                trigger_event="timeout",
                verification=VerificationResult(False, 0.9, "not_in_zone", "dropped"),
            ),
        ]
    )
    pol = HierarchicalVLMPolicy(
        executor=exec_mock,
        vlm_client=object(),
        planner=_FakePlanner(),
        monitor=mon_mock,
        retract_steps=2,
    )
    obs = {
        "prompt": "put red in right",
        "images": {"front": np.zeros((32, 32, 3), dtype=np.uint8)},
        "state": {"left_arm": np.zeros(6, dtype=np.float32), "right_arm": np.zeros(6, dtype=np.float32)},
    }

    pol.get_step_action(obs)  # pick step
    pol.get_step_action(obs)  # advances pick -> place
    pol.get_step_action(obs)  # place retry -> rolls back to pick and retracts (1/2)
    assert pol.step_idx == 0
    assert len(pol.trace.completed_steps) == 0
    pol.get_step_action(obs)  # finishes retract (2/2)
    pol.get_step_action(obs)  # now executes pick again
    assert exec_mock.prompts[-1] == "right arm: pick the red cube"


def test_text_encoder_slot_separation():
    import torch

    tc = TextEncoderCache(device="cpu")
    prompts = [
        "left arm: pick the red cube",
        "right arm: pick the red cube",
        "left arm: place the red cube in the left zone (front)",
        "left arm: place the red cube in the left zone (back)",
    ]
    embs = tc.encode(prompts, torch.device("cpu"))
    assert embs.shape == (4, 408)
    sim_lr = float((embs[0] * embs[1]).sum())
    sim_fb = float((embs[2] * embs[3]).sum())
    assert sim_lr < 0.75, f"Expected left/right similarity < 0.75, got {sim_lr}"
    assert sim_fb < 0.85, f"Expected front/back similarity < 0.85, got {sim_fb}"
