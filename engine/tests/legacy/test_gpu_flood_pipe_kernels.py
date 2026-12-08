"""Tests for backend-neutral pipe hydraulics kernels."""

import numpy as np
import pytest

from floodastra.core import (
    circular_conduit_area_m2,
    circular_conduit_hydraulic_radius_m,
    circular_conduit_top_width_m,
    circular_conduit_wetted_perimeter_m,
    conduit_wave_speed_mps,
    preissmann_slot_area_m2,
    preissmann_slot_width_m,
    saint_venant_link_flow_update,
)


def test_circular_conduit_geometry_matches_known_states() -> None:
    """Circular pipe geometry should match empty, half-full, and full states."""

    diameter = np.asarray([1.0, 1.0, 1.0], dtype=float)
    depth = np.asarray([0.0, 0.5, 1.0], dtype=float)
    area = circular_conduit_area_m2(depth, diameter)
    perimeter = circular_conduit_wetted_perimeter_m(depth, diameter)
    radius = circular_conduit_hydraulic_radius_m(depth, diameter)

    assert np.isclose(area[0], 0.0)
    assert np.isclose(area[1], np.pi / 8.0)
    assert np.isclose(area[2], np.pi / 4.0)
    assert np.isclose(perimeter[1], np.pi / 2.0)
    assert np.isclose(radius[2], 0.25)


def test_preissmann_slot_area_increases_above_crown() -> None:
    """Pressurized depth should add slot storage above full pipe area."""

    diameter = np.asarray([1.0], dtype=float)
    full_area = circular_conduit_area_m2(np.asarray([1.0]), diameter)
    pressurized_area = preissmann_slot_area_m2(np.asarray([1.5]), diameter, pressurized_wave_speed_mps=20.0)
    slot_width = preissmann_slot_width_m(diameter, pressurized_wave_speed_mps=20.0)
    top_width = circular_conduit_top_width_m(np.asarray([1.5]), diameter, pressurized_wave_speed_mps=20.0)

    assert pressurized_area[0] > full_area[0]
    assert np.isclose(pressurized_area[0], full_area[0] + 0.5 * slot_width[0])
    assert np.isclose(top_width[0], slot_width[0])


def test_conduit_wave_speed_uses_area_over_top_width() -> None:
    """Conduit wave speed should grow as top width shrinks for fixed area."""

    speed_wide = conduit_wave_speed_mps(np.asarray([1.0]), np.asarray([2.0]))
    speed_narrow = conduit_wave_speed_mps(np.asarray([1.0]), np.asarray([0.5]))

    assert speed_narrow[0] > speed_wide[0] > 0.0


def test_saint_venant_link_flow_update_is_capacity_limited() -> None:
    """Link momentum update should follow head gradient but respect capacity."""

    flow = saint_venant_link_flow_update(
        link_flow_m3ps=np.asarray([0.0]),
        from_head_m=np.asarray([5.0]),
        to_head_m=np.asarray([0.0]),
        link_length_m=np.asarray([10.0]),
        flow_area_m2=np.asarray([1.0]),
        hydraulic_radius_m=np.asarray([0.25]),
        manning_n=np.asarray([0.02]),
        timestep_s=1.0,
        flow_capacity_m3ps=np.asarray([0.75]),
    )

    assert np.isclose(flow[0], 0.75)


def test_saint_venant_link_flow_update_damps_existing_flow() -> None:
    """Friction should damp existing flow when the head gradient is zero."""

    flow = saint_venant_link_flow_update(
        link_flow_m3ps=np.asarray([1.0]),
        from_head_m=np.asarray([0.0]),
        to_head_m=np.asarray([0.0]),
        link_length_m=np.asarray([10.0]),
        flow_area_m2=np.asarray([1.0]),
        hydraulic_radius_m=np.asarray([0.25]),
        manning_n=np.asarray([0.05]),
        timestep_s=1.0,
    )

    assert 0.0 < flow[0] < 1.0


def test_pipe_kernels_execute_on_mlx_when_available() -> None:
    """The hot pipe kernels should execute with MLX arrays on Apple Silicon."""

    mx = pytest.importorskip("mlx.core")
    flow = saint_venant_link_flow_update(
        link_flow_m3ps=mx.array([0.0], dtype=mx.float32),
        from_head_m=mx.array([2.0], dtype=mx.float32),
        to_head_m=mx.array([1.0], dtype=mx.float32),
        link_length_m=mx.array([10.0], dtype=mx.float32),
        flow_area_m2=mx.array([0.5], dtype=mx.float32),
        hydraulic_radius_m=mx.array([0.2], dtype=mx.float32),
        manning_n=mx.array([0.02], dtype=mx.float32),
        timestep_s=1.0,
        flow_capacity_m3ps=mx.array([1.0], dtype=mx.float32),
    )
    area = circular_conduit_area_m2(mx.array([0.5], dtype=mx.float32), mx.array([1.0], dtype=mx.float32))
    mx.eval(flow, area)

    assert float(np.asarray(flow)[0]) > 0.0
    assert np.isclose(float(np.asarray(area)[0]), np.pi / 8.0, rtol=1.0e-5)
