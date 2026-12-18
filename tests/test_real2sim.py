"""Unit tests for Real2Sim coordinate conversions, servo dynamics, and camera projection."""

from __future__ import annotations

import numpy as np
import pytest

from eai_so101.envs.real2sim import (
    CALIB_SERVO_DYNAMICS,
    apply_real_servo_dynamics,
    pixel_to_table_xyz,
    real_norm_to_sim_rad,
    sim_rad_to_real_norm,
)


@pytest.mark.parametrize("side", ["left", "right"])
def test_real_norm_rad_roundtrip(side: str) -> None:
    q_norm = np.array([12.5, -45.0, 62.3, 55.1, -8.4, 34.0], dtype=np.float32)
    q_rad = real_norm_to_sim_rad(q_norm, side=side)
    q_back = sim_rad_to_real_norm(q_rad, side=side)
    np.testing.assert_allclose(q_back, q_norm, atol=1e-4)


def test_real_servo_dynamics_equilibrium_and_gripper_passthrough() -> None:
    params = CALIB_SERVO_DYNAMICS[("lift", "right")]
    cur = np.array([5.0, -30.0, 45.0, 60.0, 2.0, 42.0], dtype=np.float32)
    # At command = cur + sag, effective arm target equals cur (equilibrium under gravity)
    cmd_eq = cur.copy()
    cmd_eq[:5] += params.sag
    cmd_eq[5] = 20.4
    eff = apply_real_servo_dynamics(cur, cmd_eq, params)
    np.testing.assert_allclose(eff[:5], cur[:5], atol=1e-5)
    assert eff[5] == pytest.approx(20.4)


def test_pixel_to_table_xyz_center_and_height() -> None:
    # Center of front camera (320, 240) should land inside the middle tabletop zone at z=0.015
    xyz = pixel_to_table_xyz(320.0, 240.0, z=0.015)
    assert xyz.shape == (3,)
    assert xyz[2] == pytest.approx(0.015, abs=1e-6)
    assert 0.15 < xyz[0] < 0.35
    assert -0.10 < xyz[1] < 0.10
