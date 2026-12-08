"""Tests for the staged backend coupled timestep executor."""

from dataclasses import replace

import numpy as np
import pytest

from floodastra.core import (
    CoupledBackendBoundaryConditions,
    CoupledBackendForcing,
    CoupledBackendState,
    CoupledBackendTopology,
    accumulate_coupled_backend_mass_balance,
    initialize_coupled_backend_mass_balance,
    pack_coupled_backend_topology,
    step_coupled_backend,
    unpack_coupled_backend_topology,
)


def test_coupled_backend_step_accounts_for_rainfall_and_infiltration() -> None:
    """A source-only coupled backend step should conserve diagnostic mass."""

    state = CoupledBackendState(
        h_m=np.zeros((2, 3), dtype=np.float64),
        hu_m2ps=np.zeros((2, 3), dtype=np.float64),
        hv_m2ps=np.zeros((2, 3), dtype=np.float64),
        node_volume_m3=np.zeros(1, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = _numpy_topology(shape=(2, 3), dx=2.0, dy=1.0)
    forcing = CoupledBackendForcing(
        rainfall_rate_mps=10.0 / 1000.0 / 3600.0,
        infiltration_capacity_mps=4.0 / 1000.0 / 3600.0,
    )
    new_state, diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=60.0)

    initial_volume = 0.0
    final_total = float(new_state.h_m.sum() * topology.cell_area_m2 + new_state.node_volume_m3.sum())
    residual = (
        initial_volume
        + float(diagnostics.rainfall_input_m3)
        + float(diagnostics.boundary_net_flux_m3)
        - float(diagnostics.infiltration_loss_m3)
        - float(diagnostics.outfall_discharge_m3)
        - final_total
    )

    assert abs(residual) < 1.0e-12
    assert float(diagnostics.rainfall_input_m3) > 0.0
    assert float(diagnostics.infiltration_loss_m3) > 0.0
    assert float(diagnostics.boundary_net_flux_m3) == 0.0


def test_coupled_backend_step_routes_surface_water_to_pipe_outfall() -> None:
    """Surface water should capture into the pipe network and discharge conservatively."""

    state = CoupledBackendState(
        h_m=np.asarray([[0.20, 0.0]], dtype=np.float64),
        hu_m2ps=np.zeros((1, 2), dtype=np.float64),
        hv_m2ps=np.zeros((1, 2), dtype=np.float64),
        node_volume_m3=np.zeros(2, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = _numpy_topology(shape=(1, 2), dx=1.0, dy=1.0)
    new_state, diagnostics = step_coupled_backend(
        state,
        topology,
        CoupledBackendForcing(inlet_orifice_area_m2=0.1),
        timestep_s=1.0,
    )

    initial_total = float(state.h_m.sum() * topology.cell_area_m2 + state.node_volume_m3.sum())
    final_total = float(
        new_state.h_m.sum() * topology.cell_area_m2
        + new_state.node_volume_m3.sum()
        + diagnostics.outfall_discharge_m3
    )

    assert float(diagnostics.surface_capture_m3) > 0.0
    assert float(diagnostics.link_abs_flow_m3) > 0.0
    assert abs(final_total - initial_total) < 1.0e-12


def test_coupled_backend_inlet_capacity_limits_exchange() -> None:
    """Optional per-inlet capacity arrays should hard-cap 2D-1D exchange."""

    state = CoupledBackendState(
        h_m=np.asarray([[0.20, 0.0]], dtype=np.float64),
        hu_m2ps=np.zeros((1, 2), dtype=np.float64),
        hv_m2ps=np.zeros((1, 2), dtype=np.float64),
        node_volume_m3=np.zeros(2, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = replace(
        _numpy_topology(shape=(1, 2), dx=1.0, dy=1.0),
        inlet_capture_capacity_m3ps=np.asarray([0.01], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
    )
    _, diagnostics = step_coupled_backend(
        state,
        topology,
        CoupledBackendForcing(inlet_orifice_area_m2=10.0),
        timestep_s=1.0,
    )

    assert float(diagnostics.surface_capture_m3) == pytest.approx(0.01)


def test_packed_coupled_backend_topology_matches_unpacked_step() -> None:
    """Packed topology should be an equivalent compiled-loop view."""

    state = CoupledBackendState(
        h_m=np.asarray([[0.20, 0.0]], dtype=np.float64),
        hu_m2ps=np.zeros((1, 2), dtype=np.float64),
        hv_m2ps=np.zeros((1, 2), dtype=np.float64),
        node_volume_m3=np.zeros(2, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = _numpy_topology(shape=(1, 2), dx=1.0, dy=1.0)
    packed_topology = pack_coupled_backend_topology(topology)
    unpacked_topology = unpack_coupled_backend_topology(packed_topology)
    forcing = CoupledBackendForcing(inlet_orifice_area_m2=0.1)

    unpacked_state, unpacked_diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=1.0)
    packed_state, packed_diagnostics = step_coupled_backend(state, unpacked_topology, forcing, timestep_s=1.0)

    np.testing.assert_allclose(packed_state.h_m, unpacked_state.h_m)
    np.testing.assert_allclose(packed_state.node_volume_m3, unpacked_state.node_volume_m3)
    assert float(packed_diagnostics.surface_capture_m3) == pytest.approx(float(unpacked_diagnostics.surface_capture_m3))
    assert float(packed_diagnostics.outfall_discharge_m3) == pytest.approx(float(unpacked_diagnostics.outfall_discharge_m3))


def test_packed_coupled_backend_topology_preserves_inlet_capacity() -> None:
    """Packed topology should keep per-inlet exchange caps."""

    topology = replace(
        _numpy_topology(shape=(1, 2), dx=1.0, dy=1.0),
        inlet_capture_capacity_m3ps=np.asarray([0.01], dtype=np.float64),
        inlet_surcharge_capacity_m3ps=np.asarray([0.02], dtype=np.float64),
    )
    unpacked = unpack_coupled_backend_topology(pack_coupled_backend_topology(topology))

    np.testing.assert_allclose(unpacked.inlet_capture_capacity_m3ps, topology.inlet_capture_capacity_m3ps)
    np.testing.assert_allclose(unpacked.inlet_surcharge_capacity_m3ps, topology.inlet_surcharge_capacity_m3ps)


def test_coupled_backend_step_tracks_open_stage_boundary_volume() -> None:
    """A fixed-stage boundary should report the same volume it adds to storage."""

    state = CoupledBackendState(
        h_m=np.zeros((2, 3), dtype=np.float64),
        hu_m2ps=np.zeros((2, 3), dtype=np.float64),
        hv_m2ps=np.zeros((2, 3), dtype=np.float64),
        node_volume_m3=np.zeros(1, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = _numpy_surface_topology(shape=(2, 3), dx=1.0, dy=1.0)
    forcing = CoupledBackendForcing(
        boundary=CoupledBackendBoundaryConditions(east_mode="dirichlet_stage", east_stage_m=0.30),
    )
    new_state, diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=0.05)

    final_total = float(new_state.h_m.sum() * topology.cell_area_m2 + new_state.node_volume_m3.sum())
    residual = float(diagnostics.boundary_net_flux_m3) - float(diagnostics.outfall_discharge_m3) - final_total

    assert float(diagnostics.boundary_east_net_flux_m3) > 0.0
    assert abs(float(diagnostics.boundary_inflow_m3) - float(diagnostics.boundary_net_flux_m3)) < 1.0e-12
    assert float(diagnostics.boundary_outflow_m3) == 0.0
    assert abs(residual) < 1.0e-12


def test_coupled_backend_mass_balance_accumulates_multiple_steps() -> None:
    """The backend mass-balance accumulator should close across a run."""

    state = CoupledBackendState(
        h_m=np.zeros((3, 4), dtype=np.float64),
        hu_m2ps=np.zeros((3, 4), dtype=np.float64),
        hv_m2ps=np.zeros((3, 4), dtype=np.float64),
        node_volume_m3=np.zeros(1, dtype=np.float64),
        link_flow_m3ps=np.zeros(1, dtype=np.float64),
    )
    topology = _numpy_surface_topology(shape=(3, 4), dx=2.0, dy=1.5)
    forcing = CoupledBackendForcing(
        rainfall_rate_mps=12.0 / 1000.0 / 3600.0,
        infiltration_capacity_mps=4.0 / 1000.0 / 3600.0,
    )
    balance = initialize_coupled_backend_mass_balance(state, topology)
    for _ in range(5):
        state, diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=30.0)
        balance = accumulate_coupled_backend_mass_balance(balance, diagnostics)

    assert balance.step_count == 5
    assert float(balance.rainfall_input_m3) > 0.0
    assert float(balance.infiltration_loss_m3) > 0.0
    assert float(balance.boundary_net_flux_m3) == 0.0
    assert abs(float(balance.mass_residual_m3)) < 1.0e-12


def test_coupled_backend_step_executes_on_mlx_when_available() -> None:
    """The integrated staged timestep should run with MLX backend arrays."""

    mx = pytest.importorskip("mlx.core")
    state = CoupledBackendState(
        h_m=mx.array([[0.20, 0.0]], dtype=mx.float32),
        hu_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        hv_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        node_volume_m3=mx.zeros((2,), dtype=mx.float32),
        link_flow_m3ps=mx.zeros((1,), dtype=mx.float32),
    )
    topology = _mlx_topology(mx, shape=(1, 2), dx=1.0, dy=1.0)
    new_state, diagnostics = step_coupled_backend(
        state,
        topology,
        CoupledBackendForcing(inlet_orifice_area_m2=0.1),
        timestep_s=1.0,
    )
    mx.eval(new_state.h_m, new_state.node_volume_m3, diagnostics.surface_capture_m3, diagnostics.outfall_discharge_m3)

    assert float(np.asarray(diagnostics.surface_capture_m3)) > 0.0
    assert float(np.asarray(diagnostics.link_abs_flow_m3)) > 0.0


def test_coupled_backend_stage_boundary_executes_on_mlx_when_available() -> None:
    """Open-boundary volume diagnostics should also be backend-resident on MLX."""

    mx = pytest.importorskip("mlx.core")
    state = CoupledBackendState(
        h_m=mx.zeros((1, 2), dtype=mx.float32),
        hu_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        hv_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        node_volume_m3=mx.zeros((1,), dtype=mx.float32),
        link_flow_m3ps=mx.zeros((1,), dtype=mx.float32),
    )
    topology = _mlx_surface_topology(mx, shape=(1, 2), dx=1.0, dy=1.0)
    forcing = CoupledBackendForcing(
        boundary=CoupledBackendBoundaryConditions(west_mode="dirichlet_stage", west_stage_m=0.25),
    )
    new_state, diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=0.05)
    mx.eval(new_state.h_m, diagnostics.boundary_west_net_flux_m3, diagnostics.boundary_net_flux_m3)

    final_total = float(np.asarray(new_state.h_m).sum() * topology.cell_area_m2)
    boundary_net = float(np.asarray(diagnostics.boundary_net_flux_m3))

    assert float(np.asarray(diagnostics.boundary_west_net_flux_m3)) > 0.0
    assert abs(boundary_net - final_total) < 1.0e-6


def test_coupled_backend_mass_balance_accumulates_on_mlx_when_available() -> None:
    """Accumulated open-boundary mass closure should run with MLX arrays."""

    mx = pytest.importorskip("mlx.core")
    state = CoupledBackendState(
        h_m=mx.zeros((1, 3), dtype=mx.float32),
        hu_m2ps=mx.zeros((1, 3), dtype=mx.float32),
        hv_m2ps=mx.zeros((1, 3), dtype=mx.float32),
        node_volume_m3=mx.zeros((1,), dtype=mx.float32),
        link_flow_m3ps=mx.zeros((1,), dtype=mx.float32),
    )
    topology = _mlx_surface_topology(mx, shape=(1, 3), dx=1.0, dy=1.0)
    forcing = CoupledBackendForcing(
        boundary=CoupledBackendBoundaryConditions(west_mode="dirichlet_stage", west_stage_m=0.25),
    )
    balance = initialize_coupled_backend_mass_balance(state, topology)
    for _ in range(4):
        state, diagnostics = step_coupled_backend(state, topology, forcing, timestep_s=0.02)
        balance = accumulate_coupled_backend_mass_balance(balance, diagnostics)
    mx.eval(
        state.h_m,
        balance.boundary_net_flux_m3,
        balance.final_surface_volume_m3,
        balance.mass_residual_m3,
    )

    assert balance.step_count == 4
    assert float(np.asarray(balance.boundary_net_flux_m3)) > 0.0
    assert abs(float(np.asarray(balance.mass_residual_m3))) < 1.0e-5


def test_packed_coupled_backend_topology_executes_on_mlx_when_available() -> None:
    """Packed topology should run with MLX arrays."""

    mx = pytest.importorskip("mlx.core")
    state = CoupledBackendState(
        h_m=mx.array([[0.20, 0.0]], dtype=mx.float32),
        hu_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        hv_m2ps=mx.zeros((1, 2), dtype=mx.float32),
        node_volume_m3=mx.zeros((2,), dtype=mx.float32),
        link_flow_m3ps=mx.zeros((1,), dtype=mx.float32),
    )
    topology = _mlx_topology(mx, shape=(1, 2), dx=1.0, dy=1.0)
    unpacked_topology = unpack_coupled_backend_topology(pack_coupled_backend_topology(topology))
    new_state, diagnostics = step_coupled_backend(
        state,
        unpacked_topology,
        CoupledBackendForcing(inlet_orifice_area_m2=0.1),
        timestep_s=1.0,
    )
    mx.eval(new_state.h_m, new_state.node_volume_m3, diagnostics.surface_capture_m3)

    assert float(np.asarray(diagnostics.surface_capture_m3)) > 0.0


def _numpy_topology(shape: tuple[int, int], dx: float, dy: float) -> CoupledBackendTopology:
    return CoupledBackendTopology(
        bed_elevation_m=np.zeros(shape, dtype=np.float64),
        manning_n=np.zeros(shape, dtype=np.float64),
        dx_m=dx,
        dy_m=dy,
        inlet_cell_index=np.asarray([0], dtype=int),
        inlet_node_index=np.asarray([0], dtype=int),
        node_surface_cell_index=np.asarray([0, 1], dtype=int),
        node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0, 2.0], dtype=np.float64),
        link_from_node_index=np.asarray([0], dtype=int),
        link_to_node_index=np.asarray([1], dtype=int),
        link_length_m=np.asarray([5.0], dtype=np.float64),
        link_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        link_diameter_m=np.asarray([1.0], dtype=np.float64),
        link_manning_n=np.asarray([0.02], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([10.0], dtype=np.float64),
        outfall_area_m2=np.asarray([0.0, 1.0], dtype=np.float64),
        outfall_coefficient=np.asarray([0.0, 1.0], dtype=np.float64),
        outfall_tailwater_head_m=np.asarray([0.0, -10.0], dtype=np.float64),
        link_minor_loss_coefficient=np.asarray([0.0], dtype=np.float64),
    )


def _numpy_surface_topology(shape: tuple[int, int], dx: float, dy: float) -> CoupledBackendTopology:
    return CoupledBackendTopology(
        bed_elevation_m=np.zeros(shape, dtype=np.float64),
        manning_n=np.zeros(shape, dtype=np.float64),
        dx_m=dx,
        dy_m=dy,
        inlet_cell_index=np.asarray([], dtype=int),
        inlet_node_index=np.asarray([], dtype=int),
        node_surface_cell_index=np.asarray([0], dtype=int),
        node_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        node_storage_area_m2=np.asarray([1.0], dtype=np.float64),
        node_max_depth_m=np.asarray([2.0], dtype=np.float64),
        link_from_node_index=np.asarray([0], dtype=int),
        link_to_node_index=np.asarray([0], dtype=int),
        link_length_m=np.asarray([1.0], dtype=np.float64),
        link_invert_elevation_m=np.asarray([-1.0], dtype=np.float64),
        link_diameter_m=np.asarray([1.0], dtype=np.float64),
        link_manning_n=np.asarray([0.02], dtype=np.float64),
        link_flow_capacity_m3ps=np.asarray([0.0], dtype=np.float64),
        outfall_area_m2=np.asarray([0.0], dtype=np.float64),
        outfall_coefficient=np.asarray([0.0], dtype=np.float64),
        outfall_tailwater_head_m=np.asarray([0.0], dtype=np.float64),
        link_minor_loss_coefficient=np.asarray([0.0], dtype=np.float64),
    )


def _mlx_topology(mx, shape: tuple[int, int], dx: float, dy: float) -> CoupledBackendTopology:
    return CoupledBackendTopology(
        bed_elevation_m=mx.zeros(shape, dtype=mx.float32),
        manning_n=mx.zeros(shape, dtype=mx.float32),
        dx_m=dx,
        dy_m=dy,
        inlet_cell_index=mx.array([0], dtype=mx.int32),
        inlet_node_index=mx.array([0], dtype=mx.int32),
        node_surface_cell_index=mx.array([0, 1], dtype=mx.int32),
        node_invert_elevation_m=mx.array([-1.0, -1.0], dtype=mx.float32),
        node_storage_area_m2=mx.array([1.0, 1.0], dtype=mx.float32),
        node_max_depth_m=mx.array([2.0, 2.0], dtype=mx.float32),
        link_from_node_index=mx.array([0], dtype=mx.int32),
        link_to_node_index=mx.array([1], dtype=mx.int32),
        link_length_m=mx.array([5.0], dtype=mx.float32),
        link_invert_elevation_m=mx.array([-1.0], dtype=mx.float32),
        link_diameter_m=mx.array([1.0], dtype=mx.float32),
        link_manning_n=mx.array([0.02], dtype=mx.float32),
        link_flow_capacity_m3ps=mx.array([10.0], dtype=mx.float32),
        outfall_area_m2=mx.array([0.0, 1.0], dtype=mx.float32),
        outfall_coefficient=mx.array([0.0, 1.0], dtype=mx.float32),
        outfall_tailwater_head_m=mx.array([0.0, -10.0], dtype=mx.float32),
        link_minor_loss_coefficient=mx.array([0.0], dtype=mx.float32),
    )


def _mlx_surface_topology(mx, shape: tuple[int, int], dx: float, dy: float) -> CoupledBackendTopology:
    return CoupledBackendTopology(
        bed_elevation_m=mx.zeros(shape, dtype=mx.float32),
        manning_n=mx.zeros(shape, dtype=mx.float32),
        dx_m=dx,
        dy_m=dy,
        inlet_cell_index=mx.array([], dtype=mx.int32),
        inlet_node_index=mx.array([], dtype=mx.int32),
        node_surface_cell_index=mx.array([0], dtype=mx.int32),
        node_invert_elevation_m=mx.array([-1.0], dtype=mx.float32),
        node_storage_area_m2=mx.array([1.0], dtype=mx.float32),
        node_max_depth_m=mx.array([2.0], dtype=mx.float32),
        link_from_node_index=mx.array([0], dtype=mx.int32),
        link_to_node_index=mx.array([0], dtype=mx.int32),
        link_length_m=mx.array([1.0], dtype=mx.float32),
        link_invert_elevation_m=mx.array([-1.0], dtype=mx.float32),
        link_diameter_m=mx.array([1.0], dtype=mx.float32),
        link_manning_n=mx.array([0.02], dtype=mx.float32),
        link_flow_capacity_m3ps=mx.array([0.0], dtype=mx.float32),
        outfall_area_m2=mx.array([0.0], dtype=mx.float32),
        outfall_coefficient=mx.array([0.0], dtype=mx.float32),
        outfall_tailwater_head_m=mx.array([0.0], dtype=mx.float32),
        link_minor_loss_coefficient=mx.array([0.0], dtype=mx.float32),
    )
