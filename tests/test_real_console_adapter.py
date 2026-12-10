"""Tests for Track 1 real-robot console `dummy_eval.py` contract and offline text embeddings."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_task_text_embeds_file_valid():
    emb_path = REPO_ROOT / "src" / "eai_so101" / "policies" / "real_task_text_embeds.npz"
    assert emb_path.is_file(), f"Missing precomputed embeddings: {emb_path}"
    with np.load(emb_path) as data:
        for task in ("lift", "stack", "sort"):
            assert task in data
            vec = data[task]
            assert vec.shape == (408,)
            assert vec.dtype == np.float32
            assert np.isfinite(vec).all()
            assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4


def test_dummy_eval_exports_console_interface():
    dummy_path = REPO_ROOT / "dummy_eval.py"
    assert dummy_path.is_file()
    spec = importlib.util.spec_from_file_location("_test_dummy_eval", dummy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_dummy_eval"] = mod
    try:
        spec.loader.exec_module(mod)
        assert callable(mod.DummyPolicyConfig)
        assert callable(mod.DummyPolicy)
        cfg_s = mod.DummyPolicyConfig(policy_type="single_arm")
        cfg_d = mod.DummyPolicyConfig(policy_type="dual_arm")
        assert cfg_s.policy_type == "single_arm"
        assert cfg_d.policy_type == "dual_arm"
    finally:
        sys.modules.pop("_test_dummy_eval", None)
