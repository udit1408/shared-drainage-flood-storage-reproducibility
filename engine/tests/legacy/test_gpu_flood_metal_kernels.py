"""Tests for native Metal flood kernels."""

import numpy as np
import pytest

from floodastra.core import metal_rain_infiltration_loop, metal_source_loop_available


def test_metal_rain_infiltration_loop_matches_numpy_when_available() -> None:
    """Persistent Metal source loop should match explicit NumPy source steps."""

    if not metal_source_loop_available():
        pytest.skip("MLX Metal is not available.")
    mx = pytest.importorskip("mlx.core")
    initial_depth = np.asarray([[0.0, 0.01, 0.05], [0.2, 0.0, 0.03]], dtype=np.float32)
    active_mask = np.asarray([[1.0, 1.0, 0.0], [1.0, 0.5, 1.0]], dtype=np.float32)
    rainfall_rate_mps = 10.0 / 1000.0 / 3600.0
    infiltration_capacity_mps = 4.0 / 1000.0 / 3600.0
    timestep_s = 30.0
    step_count = 6

    h_out, rainfall_depth, infiltration_depth = metal_rain_infiltration_loop(
        mx.array(initial_depth, dtype=mx.float32),
        mx.array(active_mask, dtype=mx.float32),
        rainfall_rate_mps=rainfall_rate_mps,
        infiltration_capacity_mps=infiltration_capacity_mps,
        timestep_s=timestep_s,
        step_count=step_count,
    )
    mx.eval(h_out, rainfall_depth, infiltration_depth)

    expected_h = initial_depth.copy()
    expected_rain = np.zeros_like(initial_depth)
    expected_infiltration = np.zeros_like(initial_depth)
    for _ in range(step_count):
        rain_depth = np.maximum(rainfall_rate_mps, 0.0) * timestep_s * active_mask
        expected_h += rain_depth
        infiltration = np.minimum(
            expected_h,
            np.maximum(infiltration_capacity_mps, 0.0) * timestep_s * active_mask,
        )
        expected_h -= infiltration
        expected_rain += rain_depth
        expected_infiltration += infiltration

    np.testing.assert_allclose(np.asarray(h_out), expected_h, rtol=1.0e-6, atol=1.0e-8)
    np.testing.assert_allclose(np.asarray(rainfall_depth), expected_rain, rtol=1.0e-6, atol=1.0e-8)
    np.testing.assert_allclose(np.asarray(infiltration_depth), expected_infiltration, rtol=1.0e-6, atol=1.0e-8)
