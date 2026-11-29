"""End-to-end smoke verification of all 6 environments and course `dummy_eval` interface."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from eai_so101.envs.tasks import make_env
from eai_so101.policies.eval_interface import DeployPolicyConfig, DeployableSO101Policy


def test_environments_smoke() -> None:
    for task in ("lift", "stack", "sort", "longsort_l1", "longsort_l2", "longsort_l3"):
        env = make_env(task, render_obs=True, rt_spp=2)
        obs, info = env.reset(seed=0)
        act = env.action_space.sample() * 0.0
        obs, reward, term, trunc, info = env.step(act)
        assert "front" in obs["images"]
        assert "left_arm" in obs["state"] and "right_arm" in obs["state"]
        print(f"[ENV OK] {task:12s} mode={env.mode:10s} prompt={obs['prompt']!r}")


def test_dummy_eval_interface() -> None:
    lift_ckpt = Path("outputs/runs/act_lift/best.pt")
    sort_ckpt = Path("outputs/runs/act_sort/best.pt")
    atomic_ckpt = Path("outputs/runs/lang_act_atomic/best.pt")

    if lift_ckpt.is_file():
        pol1 = DeployableSO101Policy(
            DeployPolicyConfig(policy_type="single_arm", backend="act", checkpoint_path=str(lift_ckpt))
        )
        env1 = make_env("lift", render_obs=True, rt_spp=2)
        obs, _ = env1.reset(seed=0)
        pol1.reset()
        chunk1 = pol1.get_action(obs)
        assert chunk1.shape == (16, 6) and chunk1.dtype == np.float32
        print(f"[IFACE OK] single_arm ACT get_action -> {chunk1.shape}")

    if sort_ckpt.is_file():
        pol2 = DeployableSO101Policy(
            DeployPolicyConfig(policy_type="dual_arm", backend="act", checkpoint_path=str(sort_ckpt))
        )
        env2 = make_env("sort", render_obs=True, rt_spp=2)
        obs, _ = env2.reset(seed=0)
        pol2.reset()
        chunk2 = pol2.get_action(obs)
        assert chunk2.shape == (16, 12) and chunk2.dtype == np.float32
        # Verify defensive handling of dummy_eval.py dual-arm state['arm'] quirk
        obs_quirk = {
            "images": obs["images"],
            "state": {"arm": obs["state"]["right_arm"]},
            "prompt": obs["prompt"],
        }
        chunk2_q = pol2.get_action(obs_quirk)
        assert chunk2_q.shape == (16, 12)
        print(f"[IFACE OK] dual_arm ACT get_action + state['arm'] compat -> {chunk2.shape}")

    if atomic_ckpt.is_file():
        pol3 = DeployableSO101Policy(
            DeployPolicyConfig(policy_type="dual_arm", backend="lang_act", checkpoint_path=str(atomic_ckpt))
        )
        env3 = make_env("longsort_l2", split="ood", render_obs=True, rt_spp=2)
        obs, _ = env3.reset(seed=0)
        pol3.reset()
        obs["prompt"] = "right arm: pick the red cube"
        chunk3 = pol3.get_action(obs)
        assert chunk3.shape == (16, 12) and chunk3.dtype == np.float32
        print(f"[IFACE OK] dual_arm LangACT get_action -> {chunk3.shape}")


if __name__ == "__main__":
    test_environments_smoke()
    test_dummy_eval_interface()
    print("ALL VERIFICATION CHECKS PASSED.")
