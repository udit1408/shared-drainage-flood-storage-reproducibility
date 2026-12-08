"""Tests for the uniform-grid flood solver MVP."""

import numpy as np

from floodastra.core.uniform import (
    UniformGridCase,
    UniformDrainageCoupling,
    UniformSourceTerms,
    build_anuga_runup_case,
    build_flat_dam_break_case,
    build_lake_at_rest_case,
    centerline_samples,
    run_uniform_grid_solver,
)
from floodastra.core import DrainageNetworkGeometry, InletGeometry, initialize_drainage_state


def test_uniform_runup_solver_produces_finite_nonnegative_depths() -> None:
    """The uniform-grid MVP should run the ANUGA-like runup case without negative depths."""

    case, bed, depth, manning, east_stage = build_anuga_runup_case(
        nx=12,
        ny=6,
        final_time_s=0.2,
        output_interval_s=0.1,
    )
    result = run_uniform_grid_solver(case, bed, depth, manning, east_stage)

    assert np.isfinite(result.final_depth_m).all()
    assert float(result.final_depth_m.min()) >= 0.0
    assert result.step_count > 0
    assert result.diagnostics["max_depth_m"] > 0.0
    assert result.diagnostics["mass_balance_status"] == "open_boundary_tracked"
    assert abs(float(result.diagnostics["mass_residual_m3"])) < 1.0e-10
    assert float(result.diagnostics["boundary_inflow_m3"]) > 0.0
    assert float(result.diagnostics["boundary_outflow_m3"]) >= 0.0
    assert abs(
        float(result.diagnostics["boundary_net_flux_m3"])
        - float(result.diagnostics["implied_boundary_net_flux_m3"])
    ) < 1.0e-10
    assert float(result.diagnostics["untracked_boundary_volume_m3"]) == 0.0


def test_centerline_samples_have_requested_count() -> None:
    """Benchmark reports should have stable centerline sample vectors."""

    depth = np.ones((4, 10), dtype=float)

    assert len(centerline_samples(depth, count=7)) == 7


def test_uniform_solver_preserves_lake_at_rest_over_variable_bed() -> None:
    """Hydrostatic reconstruction should prevent spurious motion over a still lake."""

    case = UniformGridCase(
        name="lake_at_rest",
        nx=20,
        ny=10,
        length_m=10.0,
        width_m=5.0,
        final_time_s=0.2,
        output_interval_s=0.1,
        manning_n=0.03,
    )
    x = (np.arange(case.nx, dtype=float) + 0.5) * case.length_m / case.nx
    y = (np.arange(case.ny, dtype=float) + 0.5) * case.width_m / case.ny
    xx, yy = np.meshgrid(x, y)
    bed = 0.15 * np.sin(xx) * np.cos(yy)
    stage = 0.4
    depth = np.maximum(stage - bed, 0.0)
    manning = np.full_like(depth, case.manning_n)
    result = run_uniform_grid_solver(case, bed, depth, manning)

    assert float(np.max(np.abs(result.final_depth_m - depth))) < 1.0e-6
    assert float(np.max(np.abs(result.final_hu_m2ps))) < 1.0e-6
    assert float(np.max(np.abs(result.final_hv_m2ps))) < 1.0e-6


def test_flat_dam_break_conserves_volume_and_depth_positivity() -> None:
    """A closed flat-bed dam-break should conserve water volume and non-negative depth."""

    case, bed, depth, manning = build_flat_dam_break_case(
        nx=24,
        ny=8,
        final_time_s=0.2,
        output_interval_s=0.1,
    )
    result = run_uniform_grid_solver(case, bed, depth, manning)
    initial_volume = float(result.diagnostics["initial_volume_m3"])
    final_volume = float(result.diagnostics["volume_m3"])

    assert float(result.final_depth_m.min()) >= 0.0
    assert abs(final_volume - initial_volume) / initial_volume < 1.0e-6
    assert abs(float(result.diagnostics["boundary_net_flux_m3"])) < 1.0e-12


def test_lake_at_rest_case_builder_shapes_are_consistent() -> None:
    """The validation case builder should produce shape-consistent arrays."""

    case, bed, depth, manning = build_lake_at_rest_case(nx=16, ny=6)

    assert bed.shape == (case.ny, case.nx)
    assert depth.shape == bed.shape
    assert manning.shape == bed.shape


def test_rainfall_and_infiltration_mass_accounting() -> None:
    """Uniform source terms should conserve mass through explicit diagnostics."""

    case = UniformGridCase(
        name="rainfall_infiltration",
        nx=10,
        ny=5,
        length_m=10.0,
        width_m=5.0,
        final_time_s=60.0,
        output_interval_s=60.0,
        max_timestep_s=10.0,
        manning_n=0.0,
    )
    bed = np.zeros((case.ny, case.nx), dtype=float)
    depth = np.zeros_like(bed)
    manning = np.zeros_like(bed)
    source_terms = UniformSourceTerms(
        rainfall_rate_mps=10.0 / 1000.0 / 3600.0,
        infiltration_capacity_mps=4.0 / 1000.0 / 3600.0,
    )
    result = run_uniform_grid_solver(case, bed, depth, manning, source_terms=source_terms)

    assert abs(float(result.diagnostics["mass_residual_m3"])) < 1.0e-10
    assert result.diagnostics["mass_balance_status"] == "closed"
    assert float(result.diagnostics["rainfall_input_m3"]) > 0.0
    assert float(result.diagnostics["infiltration_loss_m3"]) > 0.0


def test_uniform_solver_couples_to_drainage_network_mass_conservatively() -> None:
    """Uniform solver diagnostics should include conservative drainage storage and outflow."""

    case = UniformGridCase(
        name="rain_to_drain",
        nx=4,
        ny=2,
        length_m=4.0,
        width_m=2.0,
        final_time_s=60.0,
        output_interval_s=60.0,
        max_timestep_s=10.0,
        manning_n=0.0,
    )
    bed = np.zeros((case.ny, case.nx), dtype=float)
    depth = np.zeros_like(bed)
    manning = np.zeros_like(bed)
    inlet_node_index = np.full_like(bed, -1, dtype=int)
    inlet_node_index[0, 0] = 0
    geometry = DrainageNetworkGeometry(
        inlet_node_index=inlet_node_index,
        node_surface_row=np.asarray([0], dtype=int),
        node_surface_col=np.asarray([0], dtype=int),
        downstream_node_index=np.asarray([-1], dtype=int),
        link_capacity_m3ps=np.asarray([0.0], dtype=float),
        outfall_capacity_m3ps=np.asarray([10.0], dtype=float),
        node_capacity_m3=np.asarray([10.0], dtype=float),
    )
    source_terms = UniformSourceTerms(rainfall_rate_mps=12.0 / 1000.0 / 3600.0)
    result = run_uniform_grid_solver(
        case,
        bed,
        depth,
        manning,
        source_terms=source_terms,
        drainage_coupling=UniformDrainageCoupling(
            geometry=geometry,
            state=initialize_drainage_state(geometry),
            inlet_geometry=InletGeometry(area_m2=0.04, perimeter_m=4.0),
        ),
    )

    assert abs(float(result.diagnostics["mass_residual_m3"])) < 1.0e-10
    assert float(result.diagnostics["inlet_capture_m3"]) > 0.0
    assert float(result.diagnostics["drainage_outfall_m3"]) > 0.0
