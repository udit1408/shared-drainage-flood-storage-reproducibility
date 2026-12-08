"""Tests for the unstructured triangular SWE backend."""

import numpy as np
import pytest

from floodastra.core import (
    BOUNDARY_CLOSED,
    BOUNDARY_OUTFLOW,
    BackendConfig,
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    TriangularNodeCouplingTopology,
    TriangularPipeNetworkState,
    TriangularPipeNetworkTopology,
    accumulate_triangular_mass_balance,
    boundary_mode_code,
    build_triangular_surface_topology,
    exchange_triangular_surface_nodes,
    get_array_backend,
    initialize_triangular_mass_balance,
    stable_triangular_timestep_s,
    step_triangular_dynamic_pipe_network,
    step_triangular_pipe_dry_weather_network,
    step_triangular_surface,
    step_triangular_surface_local_inertial,
    triangular_edge_node_pairs,
    triangular_node_coupling_to_backend,
    triangular_pipe_network_to_backend,
    triangular_surface_storage_area_m2,
    triangular_topology_to_backend,
)
from floodastra.core.triangular_backend import _apply_sources


def test_build_triangular_surface_topology_orients_edges_and_cells() -> None:
    """A two-triangle square should produce one interior edge and four boundaries."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2))

    assert topology.cell_count == 2
    assert topology.edge_count == 5
    assert topology.interior_edge_count == 1
    assert topology.boundary_edge_count == 4
    np.testing.assert_allclose(topology.cell_area_m2, [0.5, 0.5])
    np.testing.assert_allclose(
        topology.edge_normal_x**2 + topology.edge_normal_y**2,
        np.ones(topology.edge_count),
        rtol=1.0e-6,
    )
    assert set(np.asarray(topology.boundary_code)[np.asarray(topology.edge_right_cell) < 0]) == {BOUNDARY_CLOSED}


def test_triangular_edge_node_pairs_match_solver_edge_order() -> None:
    nodes, triangles = _square_mesh()
    topology = build_triangular_surface_topology(nodes, triangles, bed_elevation_m=np.zeros(2))
    pairs = triangular_edge_node_pairs(nodes, triangles)

    assert pairs.shape == (topology.edge_count, 2)
    lengths = np.linalg.norm(nodes[pairs[:, 1]] - nodes[pairs[:, 0]], axis=1)
    np.testing.assert_allclose(lengths, topology.edge_length_m)


def test_triangular_surface_sources_close_mass_balance() -> None:
    """Rainfall and infiltration source accounting should close exactly on a closed mesh."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.zeros(2, dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    forcing = TriangularSurfaceForcing(
        rainfall_rate_mps=10.0 / 1000.0 / 3600.0,
        infiltration_capacity_mps=4.0 / 1000.0 / 3600.0,
    )
    balance = initialize_triangular_mass_balance(state, topology)
    state, diagnostics = step_triangular_surface(state, topology, forcing, timestep_s=60.0)
    balance = accumulate_triangular_mass_balance(balance, diagnostics)

    final_volume = float(np.sum(state.h_m * topology.cell_area_m2))
    assert float(diagnostics.rainfall_input_m3) > 0.0
    assert float(diagnostics.infiltration_loss_m3) > 0.0
    assert abs(float(balance.mass_residual_m3)) < 1.0e-12
    assert final_volume == pytest.approx(float(balance.final_surface_volume_m3))


def test_triangular_storage_porosity_preserves_plan_area_rainfall_volume() -> None:
    """Rain falling on plan area should become deeper over the reduced open storage area."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        storage_porosity=np.asarray([0.5, 1.0]),
        boundary_mode="closed",
    )
    h, _, _, rainfall_input_m3, infiltration_loss_m3, evaporation_loss_m3 = _apply_sources(
        h=np.zeros(2, dtype=np.float64),
        hu=np.zeros(2, dtype=np.float64),
        hv=np.zeros(2, dtype=np.float64),
        topology=topology,
        forcing=TriangularSurfaceForcing(rainfall_rate_mps=0.01),
        timestep_s=1.0,
        xp=np,
    )

    np.testing.assert_allclose(h, [0.02, 0.01])
    assert float(rainfall_input_m3) == pytest.approx(0.01)
    assert float(np.sum(h * triangular_surface_storage_area_m2(topology))) == pytest.approx(0.01)
    assert float(infiltration_loss_m3) == pytest.approx(0.0)
    assert float(evaporation_loss_m3) == pytest.approx(0.0)


def test_triangular_infiltration_scales_momentum_with_removed_water() -> None:
    """A vertical sink should remove the same fraction of momentum as water depth."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    h = np.asarray([0.10, 0.20], dtype=np.float64)
    hu = np.asarray([0.020, 0.060], dtype=np.float64)
    hv = np.asarray([0.010, -0.020], dtype=np.float64)
    forcing = TriangularSurfaceForcing(infiltration_capacity_mps=18.0 / 1000.0 / 3600.0)

    next_h, next_hu, next_hv, _, infiltration_loss_m3, evaporation_loss_m3 = _apply_sources(
        h=h,
        hu=hu,
        hv=hv,
        topology=topology,
        forcing=forcing,
        timestep_s=1000.0,
        xp=np,
    )

    expected_h = h - 0.005
    expected_scale = expected_h / h
    np.testing.assert_allclose(next_h, expected_h)
    np.testing.assert_allclose(next_hu, hu * expected_scale)
    np.testing.assert_allclose(next_hv, hv * expected_scale)
    assert float(infiltration_loss_m3) == pytest.approx(0.005)
    assert float(evaporation_loss_m3) == pytest.approx(0.0)


def test_triangular_evaporation_is_bounded_and_scales_momentum() -> None:
    """Evaporation should remove only available water and scale momentum with the remaining column."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    h = np.asarray([0.001, 0.010], dtype=np.float64)
    hu = np.asarray([0.002, 0.030], dtype=np.float64)
    hv = np.asarray([0.001, -0.010], dtype=np.float64)
    forcing = TriangularSurfaceForcing(evaporation_rate_mps=4.0 / 1000.0 / 86400.0)

    next_h, next_hu, next_hv, _, infiltration_loss_m3, evaporation_loss_m3 = _apply_sources(
        h=h,
        hu=hu,
        hv=hv,
        topology=topology,
        forcing=forcing,
        timestep_s=21600.0,
        xp=np,
    )

    expected_h = np.asarray([0.0, 0.009], dtype=np.float64)
    expected_scale = np.asarray([0.0, 0.9], dtype=np.float64)
    np.testing.assert_allclose(next_h, expected_h)
    np.testing.assert_allclose(next_hu, hu * expected_scale)
    np.testing.assert_allclose(next_hv, hv * expected_scale)
    assert float(infiltration_loss_m3) == pytest.approx(0.0)
    assert float(evaporation_loss_m3) == pytest.approx(0.001)


def test_triangular_closed_boundary_source_only_does_not_create_wall_momentum() -> None:
    """No-flux triangular boundaries should not inject momentum in a source-only pond."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.zeros(2, dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=10.0 / 1000.0 / 3600.0)
    for _ in range(10):
        state, _ = step_triangular_surface(state, topology, forcing, timestep_s=0.02)

    assert float(np.max(np.abs(state.hu_m2ps))) < 1.0e-12
    assert float(np.max(np.abs(state.hv_m2ps))) < 1.0e-12


def test_triangular_surface_flux_is_conservative_across_interior_edge() -> None:
    """A wet-dry transfer across an interior edge should conserve total volume."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.20, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    initial_volume = float(np.sum(state.h_m * topology.cell_area_m2))
    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.02,
    )
    final_volume = float(np.sum(state.h_m * topology.cell_area_m2))

    assert state.h_m[1] > 0.0
    assert float(diagnostics.boundary_net_flux_m3) == pytest.approx(0.0)
    assert final_volume == pytest.approx(initial_volume)


def test_triangular_surface_limits_outgoing_volume_before_depth_clamp() -> None:
    """A deliberately oversized explicit step must not create or lose water."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.10, 0.0], dtype=np.float64),
        hu_m2ps=np.asarray([100.0, 0.0], dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    initial_volume = float(np.sum(state.h_m * topology.cell_area_m2))

    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=1.0,
    )

    final_volume = float(np.sum(state.h_m * topology.cell_area_m2))
    assert np.all(state.h_m >= 0.0)
    assert final_volume == pytest.approx(initial_volume)
    assert float(diagnostics.boundary_net_flux_m3) == pytest.approx(0.0)


def test_triangular_zero_open_fraction_blocks_interior_edge_flux() -> None:
    """A fully blocked subgrid edge should prevent transfer without changing the mesh."""

    base = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    edge_open_fraction = np.ones(base.edge_count, dtype=np.float32)
    edge_open_fraction[np.asarray(base.edge_right_cell) >= 0] = 0.0
    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        edge_open_fraction=edge_open_fraction,
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.20, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )

    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.02,
    )

    np.testing.assert_allclose(state.h_m, [0.20, 0.0])
    assert float(diagnostics.boundary_net_flux_m3) == pytest.approx(0.0)


def test_triangular_verified_edge_crest_blocks_then_allows_overtopping() -> None:
    """A surveyed crest should block shallow water while allowing water above the crest to pass."""

    base = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        boundary_mode="closed",
    )
    barrier_crest = np.full(base.edge_count, -np.inf, dtype=np.float32)
    barrier_crest[np.asarray(base.edge_right_cell) >= 0] = 0.30
    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        edge_barrier_crest_m=barrier_crest,
        boundary_mode="closed",
    )

    shallow = TriangularSurfaceState(
        h_m=np.asarray([0.20, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    shallow, _ = step_triangular_surface(shallow, topology, TriangularSurfaceForcing(), timestep_s=0.02)
    assert float(shallow.h_m[1]) == pytest.approx(0.0)

    overtopping = TriangularSurfaceState(
        h_m=np.asarray([0.40, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    overtopping, _ = step_triangular_surface(overtopping, topology, TriangularSurfaceForcing(), timestep_s=0.02)
    assert float(overtopping.h_m[1]) > 0.0


def test_triangular_active_mask_blocks_flux_into_inactive_cells() -> None:
    """Inactive cells should behave as hydraulic barriers, not hidden storage."""

    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        active_mask=np.asarray([1.0, 0.0]),
        boundary_mode="closed",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.20, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )

    state, diagnostics = step_triangular_surface(state, topology, TriangularSurfaceForcing(), timestep_s=0.02)

    assert float(state.h_m[1]) == pytest.approx(0.0)
    assert float(diagnostics.boundary_net_flux_m3) == pytest.approx(0.0)


def test_triangular_node_exchange_caps_capture_and_conserves_total_volume() -> None:
    """Triangle-to-node capture should honor per-inlet caps and conserve combined storage."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([0.01], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
    )
    h = np.asarray([0.20, 0.0], dtype=np.float64)
    node_volume = np.asarray([0.0], dtype=np.float64)
    initial_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
        inlet_orifice_area_m2=10.0,
    )
    final_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))

    assert float(diagnostics.surface_capture_m3) == pytest.approx(0.01)
    assert float(diagnostics.surface_surcharge_m3) == pytest.approx(0.0)
    np.testing.assert_allclose(diagnostics.surface_momentum_scale, [0.9, 0.0])
    assert final_total == pytest.approx(initial_total)


def test_triangular_node_exchange_uses_effective_surface_storage_area() -> None:
    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
        storage_porosity=np.asarray([0.5, 1.0]),
    )
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([1.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
    )
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        np.asarray([0.20, 0.0], dtype=np.float64),
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=np.asarray([0.0], dtype=np.float64),
        timestep_s=1.0,
        inlet_capture_rule="capacity",
    )

    assert float(diagnostics.surface_capture_m3) == pytest.approx(0.05)
    assert float(h[0]) == pytest.approx(0.0)
    assert float(node_volume[0]) == pytest.approx(0.05)


def test_triangular_node_exchange_honors_per_inlet_orifice_area() -> None:
    topology = build_triangular_surface_topology(
        *_square_mesh(),
        bed_elevation_m=np.zeros(2),
        manning_n=0.0,
    )
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([10.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        inlet_orifice_area_m2=np.asarray([0.5], dtype=np.float64),
    )
    h = np.asarray([0.50, 0.0], dtype=np.float64)
    node_volume = np.asarray([0.0], dtype=np.float64)

    _, _, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
        inlet_orifice_area_m2=0.001,
    )

    assert float(diagnostics.surface_capture_m3) > 0.1


def test_triangular_node_exchange_capacity_rule_limits_shared_cell_capture() -> None:
    """Multiple inlets on one triangle should not remove more water than the cell contains."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0, 0], dtype=np.int32),
        inlet_node_index=np.asarray([0, 1], dtype=np.int32),
        node_surface_cell_index=np.asarray([0, 0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0, 2.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([0.20, 0.20], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.0, 0.0], dtype=np.float64),
    )
    h = np.asarray([0.20, 0.0], dtype=np.float64)
    node_volume = np.asarray([0.0, 0.0], dtype=np.float64)
    initial_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
        inlet_capture_rule="capacity",
    )
    final_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))

    assert float(diagnostics.surface_capture_m3) == pytest.approx(0.10)
    assert float(h[0]) == pytest.approx(0.0)
    np.testing.assert_allclose(node_volume, [0.05, 0.05])
    assert final_total == pytest.approx(initial_total)


def test_triangular_node_exchange_head_limited_capacity_requires_positive_surface_head() -> None:
    """Head-limited capacity should not capture water when node head is higher than surface head."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([0.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([10.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([1.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
    )
    h = np.asarray([0.20, 0.0], dtype=np.float64)
    node_volume = np.asarray([1.0], dtype=np.float64)

    h_after, node_after, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
        inlet_capture_rule="head_limited_capacity",
    )

    assert float(diagnostics.surface_capture_m3) == pytest.approx(0.0)
    np.testing.assert_allclose(h_after, h)
    np.testing.assert_allclose(node_after, node_volume)


def test_triangular_node_exchange_weir_orifice_limits_shallow_capture() -> None:
    """The combined rule should use the grate-weir limit for shallow street water."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
    )
    h = np.asarray([0.01, 0.0], dtype=np.float64)
    node_volume = np.asarray([0.0], dtype=np.float64)
    h_after, node_after, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
        inlet_capture_rule="weir_orifice",
        inlet_orifice_area_m2=10.0,
        inlet_weir_perimeter_m=1.0,
        inlet_weir_coefficient=0.45,
    )

    expected_weir_m3 = 0.45 * 1.0 * 0.01 * np.sqrt(2.0 * 9.80665 * 0.01)
    assert float(diagnostics.surface_capture_m3) == pytest.approx(expected_weir_m3)
    assert float(node_after[0]) == pytest.approx(expected_weir_m3)
    assert float(h_after[0]) == pytest.approx(0.01 - expected_weir_m3 / topology.cell_area_m2[0])


def test_triangular_node_overflow_uses_weighted_surcharge_return() -> None:
    """Node overflow should return to mapped triangles by normalized component weights."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([], dtype=np.int32),
        inlet_node_index=np.asarray([], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([0.1], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([], dtype=np.float64),
        surcharge_cell_index=np.asarray([0, 1], dtype=np.int32),
        surcharge_node_index=np.asarray([0, 0], dtype=np.int32),
        surcharge_return_weight=np.asarray([2.0, 6.0], dtype=np.float64),
    )
    h = np.asarray([0.0, 0.0], dtype=np.float64)
    node_volume = np.asarray([0.5], dtype=np.float64)
    initial_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=node_volume,
        timestep_s=1.0,
    )
    final_total = float(np.sum(h * topology.cell_area_m2) + np.sum(node_volume))

    assert float(diagnostics.overflow_surcharge_m3) == pytest.approx(0.4)
    np.testing.assert_allclose(h, [0.2, 0.6])
    np.testing.assert_allclose(node_volume, [0.1])
    assert final_total == pytest.approx(initial_total)


def test_triangular_node_overflow_can_use_pre_normalized_surcharge_weights() -> None:
    """Pre-normalized surcharge weights should skip backend renormalization and preserve mass."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([], dtype=np.int32),
        inlet_node_index=np.asarray([], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([0.1], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([], dtype=np.float64),
        surcharge_cell_index=np.asarray([0, 1], dtype=np.int32),
        surcharge_node_index=np.asarray([0, 0], dtype=np.int32),
        surcharge_return_weight=np.asarray([0.25, 0.75], dtype=np.float64),
        surcharge_return_weight_is_normalized=True,
    )
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        np.asarray([0.0, 0.0], dtype=np.float64),
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=np.asarray([0.5], dtype=np.float64),
        timestep_s=1.0,
    )

    assert float(diagnostics.overflow_surcharge_m3) == pytest.approx(0.4)
    np.testing.assert_allclose(h, [0.2, 0.6])
    np.testing.assert_allclose(node_volume, [0.1])


def test_triangular_dynamic_pipe_routes_capture_link_and_outfall_conservatively() -> None:
    """Triangular 1D/2D coupling should capture, route through a pipe, and discharge."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0, 1], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([10.0, 10.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
    )
    pipe_topology = TriangularPipeNetworkTopology(
        link_from_node_index=np.asarray([0], dtype=np.int32),
        link_to_node_index=np.asarray([1], dtype=np.int32),
        link_length_m=np.asarray([5.0], dtype=np.float64),
        link_area_m2=np.asarray([0.5], dtype=np.float64),
        link_hydraulic_radius_m=np.asarray([0.2], dtype=np.float64),
        link_manning_n=np.asarray([0.02], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        outfall_area_m2=np.asarray([0.0, 0.2], dtype=np.float64),
        outfall_coefficient=np.asarray([0.0, 0.62], dtype=np.float64),
        outfall_tailwater_head_m=np.asarray([0.0, -2.0], dtype=np.float64),
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=np.zeros(2, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    h = np.asarray([0.20, 0.0], dtype=np.float64)
    initial_total = float(np.sum(h * topology.cell_area_m2) + np.sum(pipe_state.node_volume_m3))
    h, pipe_state, diagnostics = step_triangular_dynamic_pipe_network(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
        inlet_orifice_area_m2=10.0,
    )
    final_total = float(np.sum(h * topology.cell_area_m2) + np.sum(pipe_state.node_volume_m3))

    assert float(diagnostics.surface_capture_m3) > 0.0
    assert float(diagnostics.link_abs_flow_m3) > 0.0
    assert float(diagnostics.outfall_discharge_m3) > 0.0
    np.testing.assert_allclose(np.sum(diagnostics.outfall_m3_by_node), diagnostics.outfall_discharge_m3)
    assert float(diagnostics.outfall_m3_by_node[1]) > 0.0
    assert final_total + float(diagnostics.outfall_discharge_m3) == pytest.approx(initial_total)


def test_triangular_pipe_dry_weather_warmup_routes_source_to_outfall() -> None:
    """Dry-weather warm-up should use pipe-link and outfall equations without surface exchange."""

    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([], dtype=np.int32),
        inlet_node_index=np.asarray([], dtype=np.int32),
        node_surface_cell_index=np.asarray([0, 1], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([10.0, 10.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([], dtype=np.float64),
    )
    pipe_topology = TriangularPipeNetworkTopology(
        link_from_node_index=np.asarray([0], dtype=np.int32),
        link_to_node_index=np.asarray([1], dtype=np.int32),
        link_length_m=np.asarray([5.0], dtype=np.float64),
        link_area_m2=np.asarray([0.5], dtype=np.float64),
        link_hydraulic_radius_m=np.asarray([0.2], dtype=np.float64),
        link_manning_n=np.asarray([0.02], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        outfall_area_m2=np.asarray([0.0, 0.2], dtype=np.float64),
        outfall_coefficient=np.asarray([0.0, 0.62], dtype=np.float64),
        outfall_tailwater_head_m=np.asarray([0.0, -2.0], dtype=np.float64),
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=np.zeros(2, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )

    pipe_state, diagnostics = step_triangular_pipe_dry_weather_network(
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
        node_inflow_m3ps=np.asarray([1.0, 0.0], dtype=np.float64),
    )

    final_total = float(np.sum(pipe_state.node_volume_m3))
    assert float(diagnostics.dry_weather_inflow_m3) == pytest.approx(1.0)
    assert float(diagnostics.link_abs_flow_m3) > 0.0
    assert float(diagnostics.outfall_discharge_m3) > 0.0
    assert float(diagnostics.overflow_surcharge_m3) == pytest.approx(0.0)
    assert final_total + float(diagnostics.outfall_discharge_m3) == pytest.approx(1.0)


def test_triangular_pipe_dry_weather_warmup_reports_prerain_surcharge() -> None:
    """Constrained warm-up volume should be capped and reported as pre-rain surcharge potential."""

    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([], dtype=np.int32),
        inlet_node_index=np.asarray([], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([0.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([0.5], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([], dtype=np.float64),
    )
    pipe_topology = TriangularPipeNetworkTopology(
        link_from_node_index=np.asarray([], dtype=np.int32),
        link_to_node_index=np.asarray([], dtype=np.int32),
        link_length_m=np.asarray([], dtype=np.float64),
        link_area_m2=np.asarray([], dtype=np.float64),
        link_hydraulic_radius_m=np.asarray([], dtype=np.float64),
        link_manning_n=np.asarray([], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([], dtype=np.float64),
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=np.zeros(1, dtype=np.float64),
        link_flow_m3ps=np.asarray([], dtype=np.float64),
    )

    pipe_state, diagnostics = step_triangular_pipe_dry_weather_network(
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
        node_inflow_m3ps=np.asarray([1.0], dtype=np.float64),
    )

    assert float(diagnostics.dry_weather_inflow_m3) == pytest.approx(1.0)
    assert float(diagnostics.overflow_surcharge_m3) == pytest.approx(0.5)
    np.testing.assert_allclose(pipe_state.node_volume_m3, [0.5])


def test_triangular_dynamic_pipe_surcharges_from_high_node_head() -> None:
    """A node head above the surface stage should surcharge through the mapped inlet."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([0], dtype=np.int32),
        inlet_node_index=np.asarray([0], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([0.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([10.0], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
    )
    pipe_topology = TriangularPipeNetworkTopology(
        link_from_node_index=np.asarray([], dtype=np.int32),
        link_to_node_index=np.asarray([], dtype=np.int32),
        link_length_m=np.asarray([], dtype=np.float64),
        link_area_m2=np.asarray([], dtype=np.float64),
        link_hydraulic_radius_m=np.asarray([], dtype=np.float64),
        link_manning_n=np.asarray([], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([], dtype=np.float64),
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=np.asarray([1.0], dtype=np.float64),
        link_flow_m3ps=np.asarray([], dtype=np.float64),
    )
    h = np.asarray([0.0, 0.0], dtype=np.float64)
    initial_total = float(np.sum(h * topology.cell_area_m2) + np.sum(pipe_state.node_volume_m3))
    h, pipe_state, diagnostics = step_triangular_dynamic_pipe_network(
        h,
        surface_topology=topology,
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
        inlet_orifice_area_m2=0.01,
    )
    final_total = float(np.sum(h * topology.cell_area_m2) + np.sum(pipe_state.node_volume_m3))

    assert float(diagnostics.surface_surcharge_m3) > 0.0
    assert float(h[0]) > 0.0
    assert final_total == pytest.approx(initial_total)


def test_triangular_dynamic_pipe_overflow_uses_weighted_surcharge_return() -> None:
    """Dynamic pipe storage overflow should use the triangular surcharge weights."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0)
    coupling = TriangularNodeCouplingTopology(
        inlet_cell_index=np.asarray([], dtype=np.int32),
        inlet_node_index=np.asarray([], dtype=np.int32),
        node_surface_cell_index=np.asarray([0], dtype=np.int32),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([0.1], dtype=np.float64),
        inlet_capture_capacity_m3ps=np.asarray([], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([], dtype=np.float64),
        surcharge_cell_index=np.asarray([0, 1], dtype=np.int32),
        surcharge_node_index=np.asarray([0, 0], dtype=np.int32),
        surcharge_return_weight=np.asarray([1.0, 3.0], dtype=np.float64),
    )
    pipe_topology = TriangularPipeNetworkTopology(
        link_from_node_index=np.asarray([], dtype=np.int32),
        link_to_node_index=np.asarray([], dtype=np.int32),
        link_length_m=np.asarray([], dtype=np.float64),
        link_area_m2=np.asarray([], dtype=np.float64),
        link_hydraulic_radius_m=np.asarray([], dtype=np.float64),
        link_manning_n=np.asarray([], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([], dtype=np.float64),
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=np.asarray([0.5], dtype=np.float64),
        link_flow_m3ps=np.asarray([], dtype=np.float64),
    )
    h, pipe_state, diagnostics = step_triangular_dynamic_pipe_network(
        np.asarray([0.0, 0.0], dtype=np.float64),
        surface_topology=topology,
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
    )

    assert float(diagnostics.overflow_surcharge_m3) == pytest.approx(0.4)
    assert float(diagnostics.unreturned_overflow_m3) == pytest.approx(0.0)
    np.testing.assert_allclose(h, [0.2, 0.6])
    np.testing.assert_allclose(pipe_state.node_volume_m3, [0.1])


def test_triangular_transmissive_boundary_tracks_inflow_and_outflow() -> None:
    """Open triangular boundaries should report the volume flux they apply."""

    nodes = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
    triangles = np.asarray([[0, 1, 2]], dtype=np.int32)
    topology = build_triangular_surface_topology(
        nodes,
        triangles,
        bed_elevation_m=np.zeros(1),
        manning_n=0.0,
        boundary_mode="transmissive",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.30], dtype=np.float64),
        hu_m2ps=np.asarray([0.06], dtype=np.float64),
        hv_m2ps=np.asarray([0.00], dtype=np.float64),
    )
    balance = initialize_triangular_mass_balance(state, topology)
    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.01,
    )
    balance = accumulate_triangular_mass_balance(balance, diagnostics)

    assert float(diagnostics.boundary_inflow_m3) > 0.0
    assert float(diagnostics.boundary_outflow_m3) > 0.0
    assert abs(float(balance.mass_residual_m3)) < 1.0e-12


def test_triangular_outflow_boundary_blocks_artificial_inflow() -> None:
    """Outflow-only triangular boundaries should not inject water into a tile."""

    nodes = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
    triangles = np.asarray([[0, 1, 2]], dtype=np.int32)
    topology = build_triangular_surface_topology(
        nodes,
        triangles,
        bed_elevation_m=np.zeros(1),
        manning_n=0.0,
        boundary_mode="outflow",
    )
    state = TriangularSurfaceState(
        h_m=np.asarray([0.30], dtype=np.float64),
        hu_m2ps=np.asarray([0.06], dtype=np.float64),
        hv_m2ps=np.asarray([0.00], dtype=np.float64),
    )
    balance = initialize_triangular_mass_balance(state, topology)
    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.01,
    )
    balance = accumulate_triangular_mass_balance(balance, diagnostics)

    assert float(diagnostics.boundary_inflow_m3) == pytest.approx(0.0)
    assert float(diagnostics.boundary_outflow_m3) > 0.0
    assert abs(float(balance.mass_residual_m3)) < 1.0e-12


def test_triangular_local_inertial_routes_downhill_and_conserves_mass() -> None:
    """Local-inertial triangular routing should move water down a stage gradient."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.03)
    state = TriangularSurfaceState(
        h_m=np.asarray([0.20, 0.0], dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )
    initial_volume = float(np.sum(state.h_m * topology.cell_area_m2))
    state, diagnostics = step_triangular_surface_local_inertial(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.02,
    )
    final_volume = float(np.sum(state.h_m * topology.cell_area_m2))

    assert float(state.h_m[1]) > 0.0
    assert final_volume == pytest.approx(initial_volume)
    assert float(diagnostics.boundary_inflow_m3) == pytest.approx(0.0)


def test_stable_triangular_timestep_uses_cell_characteristic_length() -> None:
    """The triangular CFL helper should return a finite positive timestep."""

    topology = build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2))
    state = TriangularSurfaceState(
        h_m=np.full(2, 0.1, dtype=np.float64),
        hu_m2ps=np.zeros(2, dtype=np.float64),
        hv_m2ps=np.zeros(2, dtype=np.float64),
    )

    assert 0.0 < stable_triangular_timestep_s(topology, state, cfl=0.45) < 1.0


def test_boundary_mode_code_normalizes_common_names() -> None:
    """Common boundary aliases should resolve to stable integer codes."""

    assert boundary_mode_code("wall") == BOUNDARY_CLOSED
    assert boundary_mode_code("open") != BOUNDARY_CLOSED
    assert boundary_mode_code("open_outflow") == BOUNDARY_OUTFLOW


def test_triangular_surface_executes_on_mlx_when_available() -> None:
    """The unstructured edge/scatter step should execute with MLX arrays."""

    pytest.importorskip("mlx.core")
    backend = get_array_backend(BackendConfig(name="mlx"))
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(
            *_square_mesh(),
            bed_elevation_m=np.zeros(2),
            manning_n=0.0,
            storage_porosity=np.asarray([0.5, 1.0]),
            derive_edge_open_fraction_from_storage=True,
        ),
        backend,
    )
    state = TriangularSurfaceState(
        h_m=backend.xp.array([0.20, 0.0], dtype=backend.xp.float32),
        hu_m2ps=backend.xp.zeros((2,), dtype=backend.xp.float32),
        hv_m2ps=backend.xp.zeros((2,), dtype=backend.xp.float32),
    )
    state, diagnostics = step_triangular_surface(
        state,
        topology,
        TriangularSurfaceForcing(),
        timestep_s=0.02,
    )
    import mlx.core as mx

    mx.eval(state.h_m, diagnostics.final_surface_volume_m3)
    assert float(np.asarray(state.h_m)[1]) > 0.0
    assert float(np.asarray(diagnostics.final_surface_volume_m3)) == pytest.approx(0.05, rel=1.0e-5)


def test_triangular_node_exchange_executes_on_mlx_when_available() -> None:
    """Triangle-node exchange should stay backend-resident on MLX."""

    pytest.importorskip("mlx.core")
    backend = get_array_backend(BackendConfig(name="mlx"))
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0),
        backend,
    )
    coupling = triangular_node_coupling_to_backend(
        TriangularNodeCouplingTopology(
            inlet_cell_index=np.asarray([0], dtype=np.int32),
            inlet_node_index=np.asarray([0], dtype=np.int32),
            node_surface_cell_index=np.asarray([0], dtype=np.int32),
            node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
            node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
            node_max_depth_m=np.asarray([2.0], dtype=np.float64),
            inlet_capture_capacity_m3ps=np.asarray([0.01], dtype=np.float64),
            inlet_surcharge_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
        ),
        backend,
    )
    h, node_volume, diagnostics = exchange_triangular_surface_nodes(
        backend.xp.array([0.20, 0.0], dtype=backend.xp.float32),
        surface_topology=topology,
        coupling_topology=coupling,
        node_volume_m3=backend.xp.zeros((1,), dtype=backend.xp.float32),
        timestep_s=1.0,
        inlet_orifice_area_m2=10.0,
    )
    import mlx.core as mx

    mx.eval(h, node_volume, diagnostics.surface_capture_m3)
    assert float(np.asarray(diagnostics.surface_capture_m3)) == pytest.approx(0.01, rel=1.0e-5)


def test_triangular_dynamic_pipe_executes_on_mlx_when_available() -> None:
    """Triangular dynamic pipe coupling should stay backend-resident on MLX."""

    pytest.importorskip("mlx.core")
    backend = get_array_backend(BackendConfig(name="mlx"))
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(*_square_mesh(), bed_elevation_m=np.zeros(2), manning_n=0.0),
        backend,
    )
    coupling = triangular_node_coupling_to_backend(
        TriangularNodeCouplingTopology(
            inlet_cell_index=np.asarray([0], dtype=np.int32),
            inlet_node_index=np.asarray([0], dtype=np.int32),
            node_surface_cell_index=np.asarray([0, 1], dtype=np.int32),
            node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=np.float64),
            node_storage_area_m2=np.asarray([1.0, 1.0], dtype=np.float64),
            node_max_depth_m=np.asarray([10.0, 10.0], dtype=np.float64),
            inlet_capture_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
            inlet_surcharge_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        ),
        backend,
    )
    pipe_topology = triangular_pipe_network_to_backend(
        TriangularPipeNetworkTopology(
            link_from_node_index=np.asarray([0], dtype=np.int32),
            link_to_node_index=np.asarray([1], dtype=np.int32),
            link_length_m=np.asarray([5.0], dtype=np.float64),
            link_area_m2=np.asarray([0.5], dtype=np.float64),
            link_hydraulic_radius_m=np.asarray([0.2], dtype=np.float64),
            link_manning_n=np.asarray([0.02], dtype=np.float64),
            link_flow_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
            outfall_area_m2=np.asarray([0.0, 0.2], dtype=np.float64),
            outfall_coefficient=np.asarray([0.0, 0.62], dtype=np.float64),
            outfall_tailwater_head_m=np.asarray([0.0, -2.0], dtype=np.float64),
        ),
        backend,
    )
    pipe_state = TriangularPipeNetworkState(
        node_volume_m3=backend.xp.zeros((2,), dtype=backend.xp.float32),
        link_flow_m3ps=backend.xp.zeros((1,), dtype=backend.xp.float32),
    )
    h, pipe_state, diagnostics = step_triangular_dynamic_pipe_network(
        backend.xp.array([0.20, 0.0], dtype=backend.xp.float32),
        surface_topology=topology,
        coupling_topology=coupling,
        pipe_topology=pipe_topology,
        pipe_state=pipe_state,
        timestep_s=1.0,
        inlet_orifice_area_m2=10.0,
    )
    import mlx.core as mx

    mx.eval(h, pipe_state.node_volume_m3, pipe_state.link_flow_m3ps, diagnostics.outfall_discharge_m3)
    assert float(np.asarray(diagnostics.surface_capture_m3)) > 0.0
    assert float(np.asarray(diagnostics.link_abs_flow_m3)) > 0.0
    assert float(np.asarray(diagnostics.outfall_discharge_m3)) > 0.0


def _square_mesh() -> tuple[np.ndarray, np.ndarray]:
    nodes = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return nodes, triangles
