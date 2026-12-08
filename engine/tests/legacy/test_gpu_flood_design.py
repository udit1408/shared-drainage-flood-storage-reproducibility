"""Tests for the GPU flood solver scaffold."""

import numpy as np

from floodastra.core import (
    AdaptiveGridConfig,
    BackendConfig,
    GpuFloodConfig,
    get_array_backend,
    green_ampt_capacity_mps,
    hll_shallow_water_normal_flux,
    horton_capacity_mps,
    hydrostatic_reconstruction_flux_pair,
    infiltration_depth_for_step,
    local_inertial_discharge_update,
    stable_timestep_s,
)


def test_default_gpu_flood_config_is_valid() -> None:
    """The package-level defaults should be usable without optional GPU dependencies."""

    config = GpuFloodConfig()
    backend = get_array_backend(BackendConfig(name="numpy"))

    assert backend.name == "numpy"
    assert not backend.is_gpu
    assert config.surface.gravity_mps2 > 0.0
    assert config.surface.solver_mode == "full_swe"
    assert config.adaptive_grid.mode == "static_patches"


def test_apple_backend_names_are_valid_even_when_optional_packages_are_absent() -> None:
    """Apple Silicon backends should be part of the public configuration contract."""

    assert BackendConfig(name="mlx").name == "mlx"
    assert BackendConfig(name="jax_metal").name == "jax_metal"


def test_adaptive_grid_rejects_levels_above_maximum() -> None:
    """Static adaptive refinement levels should be internally consistent."""

    try:
        AdaptiveGridConfig(max_refinement_level=1, inlet_level=2)
    except ValueError as exc:
        assert "inlet_level" in str(exc)
    else:
        raise AssertionError("AdaptiveGridConfig accepted an invalid inlet refinement level.")


def test_hll_flux_returns_expected_resting_pressure_flux() -> None:
    """Equal states at rest should have zero mass flux and hydrostatic pressure flux."""

    h = np.asarray([1.0], dtype=np.float64)
    hu = np.asarray([0.0], dtype=np.float64)
    hv = np.asarray([0.0], dtype=np.float64)
    flux_h, flux_hu, flux_hv = hll_shallow_water_normal_flux(
        h,
        hu,
        hv,
        h,
        hu,
        hv,
        normal_x=np.asarray([1.0], dtype=np.float64),
        normal_y=np.asarray([0.0], dtype=np.float64),
    )

    assert np.allclose(flux_h, 0.0)
    assert np.allclose(flux_hu, 0.5 * 9.80665)
    assert np.allclose(flux_hv, 0.0)


def test_hydrostatic_reconstruction_preserves_lake_at_rest_flux_balance() -> None:
    """Hydrostatic edge corrections should produce side-specific resting pressure fluxes."""

    eta = np.asarray([2.0], dtype=np.float64)
    bed_left = np.asarray([0.0], dtype=np.float64)
    bed_right = np.asarray([0.5], dtype=np.float64)
    h_left = eta - bed_left
    h_right = eta - bed_right
    zero = np.asarray([0.0], dtype=np.float64)

    left_flux, right_flux = hydrostatic_reconstruction_flux_pair(
        h_left,
        zero,
        zero,
        bed_left,
        h_right,
        zero,
        zero,
        bed_right,
        normal_x=np.asarray([1.0], dtype=np.float64),
        normal_y=np.asarray([0.0], dtype=np.float64),
    )

    assert np.allclose(left_flux[0], 0.0)
    assert np.allclose(right_flux[0], 0.0)
    assert np.allclose(left_flux[1], 0.5 * 9.80665 * h_left**2)
    assert np.allclose(right_flux[1], 0.5 * 9.80665 * h_right**2)


def test_cfl_timestep_is_positive_for_wet_cells() -> None:
    """The CFL helper should return a finite positive timestep."""

    h = np.asarray([[0.1, 0.2]], dtype=np.float64)
    hu = np.zeros_like(h)
    hv = np.zeros_like(h)

    assert stable_timestep_s(5.0, h, hu, hv) > 0.0


def test_infiltration_kernels_are_capacity_limited() -> None:
    """Horton and Green-Ampt capacities should not remove more water than is available."""

    available = np.asarray([0.001, 0.01], dtype=np.float64)
    wet_time = np.asarray([0.0, 3600.0], dtype=np.float64)
    horton_capacity = horton_capacity_mps(wet_time, 50.0, 6.0, 4.0)
    green_ampt_capacity = green_ampt_capacity_mps(np.asarray([0.001, 0.01]), 6.5, 0.16, 0.16)

    horton_removed = infiltration_depth_for_step(available, horton_capacity, timestep_s=60.0)
    green_ampt_removed = infiltration_depth_for_step(available, green_ampt_capacity, timestep_s=60.0)

    assert np.all(horton_removed >= 0.0)
    assert np.all(green_ampt_removed >= 0.0)
    assert np.all(horton_removed <= available)
    assert np.all(green_ampt_removed <= available)


def test_local_inertial_update_damps_existing_flow_with_friction() -> None:
    """The local-inertial helper should reduce positive flow when slope is zero and friction is present."""

    old_q = np.asarray([1.0], dtype=np.float64)
    new_q = local_inertial_discharge_update(
        discharge_old_m3ps=old_q,
        flow_area_m2=np.asarray([1.0], dtype=np.float64),
        hydraulic_radius_m=np.asarray([0.5], dtype=np.float64),
        water_surface_slope=np.asarray([0.0], dtype=np.float64),
        manning_n=np.asarray([0.04], dtype=np.float64),
        timestep_s=1.0,
    )

    assert 0.0 < float(new_q[0]) < float(old_q[0])
