"""Tests for drainage exchange kernels."""

import numpy as np

from floodastra.core import (
    DrainageNetworkGeometry,
    DynamicPipeNetworkGeometry,
    InletGeometry,
    apply_inlet_capture_depth,
    dynamic_pipe_link_flow_update,
    initialize_dynamic_pipe_state,
    initialize_drainage_state,
    node_head_m,
    orifice_exchange_m3ps,
    step_dynamic_pipe_network_coupling,
    step_drainage_network_coupling,
    weir_capture_m3ps,
)


def test_weir_capture_increases_with_depth() -> None:
    """Weir capture should be monotonic with surface depth."""

    depth = np.asarray([0.0, 0.05, 0.10], dtype=float)
    capture = weir_capture_m3ps(depth, perimeter_m=0.8)

    assert capture[0] == 0.0
    assert capture[2] > capture[1] > capture[0]


def test_orifice_exchange_sign_follows_head_difference() -> None:
    """Positive head difference captures water; negative head difference surcharges it."""

    exchange = orifice_exchange_m3ps(np.asarray([0.25, -0.25]), area_m2=0.04)

    assert exchange[0] > 0.0
    assert exchange[1] < 0.0
    assert abs(exchange[0]) == abs(exchange[1])


def test_inlet_capture_is_mass_limited() -> None:
    """Inlet capture should not remove more water than exists in a surface cell."""

    depth = np.asarray([[0.01, 0.20]], dtype=np.float64)
    inlet_mask = np.asarray([[True, False]])
    updated, captured_m3 = apply_inlet_capture_depth(
        depth,
        inlet_mask=inlet_mask,
        cell_area_m2=1.0,
        timestep_s=3600.0,
        geometry=InletGeometry(area_m2=0.04, perimeter_m=0.8),
    )

    assert captured_m3 == 0.01
    assert updated[0, 0] == 0.0
    assert updated[0, 1] == depth[0, 1]


def test_network_coupling_routes_capture_to_outfall_conservatively() -> None:
    """Captured surface water should route through nodes and leave via outfalls."""

    depth = np.asarray([[0.10, 0.0]], dtype=np.float64)
    geometry = DrainageNetworkGeometry(
        inlet_node_index=np.asarray([[0, -1]], dtype=int),
        node_surface_row=np.asarray([0, 1], dtype=int),
        node_surface_col=np.asarray([0, 1], dtype=int),
        downstream_node_index=np.asarray([1, -1], dtype=int),
        link_capacity_m3ps=np.asarray([1.0, 0.0], dtype=float),
        outfall_capacity_m3ps=np.asarray([0.0, 1.0], dtype=float),
        node_capacity_m3=np.asarray([1.0, 1.0], dtype=float),
    )
    state = initialize_drainage_state(geometry)
    result = step_drainage_network_coupling(
        depth,
        geometry=geometry,
        state=state,
        cell_area_m2=1.0,
        timestep_s=3600.0,
        inlet_geometry=InletGeometry(area_m2=0.04, perimeter_m=0.8),
    )

    initial_surface_m3 = float(depth.sum())
    final_surface_m3 = float(result.surface_depth_m.sum())
    final_node_m3 = float(result.state.node_volume_m3.sum())
    residual = initial_surface_m3 - final_surface_m3 - final_node_m3 - result.outfall_discharge_m3

    assert abs(residual) < 1.0e-12
    assert result.inlet_capture_m3 == 0.10
    assert result.outfall_discharge_m3 == 0.10


def test_network_coupling_surcharges_node_overflow_to_surface() -> None:
    """Overflow above node capacity should return to the mapped 2D cell."""

    depth = np.zeros((1, 1), dtype=np.float64)
    geometry = DrainageNetworkGeometry(
        inlet_node_index=np.asarray([[-1]], dtype=int),
        node_surface_row=np.asarray([0], dtype=int),
        node_surface_col=np.asarray([0], dtype=int),
        downstream_node_index=np.asarray([-1], dtype=int),
        link_capacity_m3ps=np.asarray([0.0], dtype=float),
        outfall_capacity_m3ps=np.asarray([0.0], dtype=float),
        node_capacity_m3=np.asarray([0.05], dtype=float),
    )
    state = initialize_drainage_state(geometry, initial_node_volume_m3=np.asarray([0.20]))
    result = step_drainage_network_coupling(
        depth,
        geometry=geometry,
        state=state,
        cell_area_m2=2.0,
        timestep_s=1.0,
        inlet_geometry=InletGeometry(area_m2=0.04, perimeter_m=0.8),
    )

    assert np.allclose(result.state.node_volume_m3, [0.05])
    assert np.allclose(result.surface_depth_m, [[0.075]])
    assert np.isclose(result.surcharge_m3, 0.15)


def test_node_head_uses_volume_storage_relation() -> None:
    """Node head should rise linearly with volume over storage area."""

    head = node_head_m(
        node_volume_m3=np.asarray([0.0, 2.0]),
        node_invert_elevation_m=np.asarray([10.0, 10.0]),
        node_storage_area_m2=np.asarray([1.0, 4.0]),
    )

    assert np.allclose(head, [10.0, 10.5])


def test_dynamic_pipe_link_flow_follows_head_drop() -> None:
    """Dynamic pipe flow should be positive from high head to low head."""

    flow = dynamic_pipe_link_flow_update(
        link_flow_m3ps=np.asarray([0.0]),
        from_head_m=np.asarray([2.0]),
        to_head_m=np.asarray([1.0]),
        link_length_m=np.asarray([10.0]),
        link_area_m2=np.asarray([0.5]),
        link_hydraulic_radius_m=np.asarray([0.2]),
        link_manning_n=np.asarray([0.02]),
        timestep_s=1.0,
        link_flow_capacity_m3ps=np.asarray([1.0]),
    )

    assert 0.0 < float(flow[0]) <= 1.0


def test_dynamic_pipe_link_flow_matches_backend_neutral_kernel() -> None:
    """Drainage wrapper should delegate to the backend-neutral Saint-Venant kernel."""

    from floodastra.core import saint_venant_link_flow_update

    kwargs = dict(
        link_flow_m3ps=np.asarray([0.2]),
        from_head_m=np.asarray([2.0]),
        to_head_m=np.asarray([1.5]),
        link_length_m=np.asarray([8.0]),
        link_area_m2=np.asarray([0.4]),
        link_hydraulic_radius_m=np.asarray([0.18]),
        link_manning_n=np.asarray([0.02]),
        timestep_s=0.5,
        link_flow_capacity_m3ps=np.asarray([1.0]),
    )
    wrapper = dynamic_pipe_link_flow_update(**kwargs)
    kernel = saint_venant_link_flow_update(
        link_flow_m3ps=kwargs["link_flow_m3ps"],
        from_head_m=kwargs["from_head_m"],
        to_head_m=kwargs["to_head_m"],
        link_length_m=kwargs["link_length_m"],
        flow_area_m2=kwargs["link_area_m2"],
        hydraulic_radius_m=kwargs["link_hydraulic_radius_m"],
        manning_n=kwargs["link_manning_n"],
        timestep_s=kwargs["timestep_s"],
        flow_capacity_m3ps=kwargs["link_flow_capacity_m3ps"],
    )

    assert np.allclose(wrapper, kernel)


def test_dynamic_pipe_coupling_routes_head_based_exchange_and_outfall() -> None:
    """Head-based surface capture should enter nodes, route through a link, and discharge."""

    depth = np.asarray([[0.20, 0.0]], dtype=np.float64)
    bed = np.zeros_like(depth)
    geometry = DynamicPipeNetworkGeometry(
        inlet_node_index=np.asarray([[0, -1]], dtype=int),
        node_surface_row=np.asarray([0, 0], dtype=int),
        node_surface_col=np.asarray([0, 1], dtype=int),
        node_invert_elevation_m=np.asarray([-1.0, -1.0], dtype=float),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=float),
        node_max_depth_m=np.asarray([2.0, 2.0], dtype=float),
        link_from_node_index=np.asarray([0], dtype=int),
        link_to_node_index=np.asarray([1], dtype=int),
        link_length_m=np.asarray([5.0], dtype=float),
        link_area_m2=np.asarray([0.5], dtype=float),
        link_hydraulic_radius_m=np.asarray([0.2], dtype=float),
        link_manning_n=np.asarray([0.02], dtype=float),
        link_flow_capacity_m3ps=np.asarray([10.0], dtype=float),
        outfall_area_m2=np.asarray([0.0, 1.0], dtype=float),
        outfall_coefficient=np.asarray([0.0, 1.0], dtype=float),
        outfall_tailwater_head_m=np.asarray([0.0, -10.0], dtype=float),
    )
    state = initialize_dynamic_pipe_state(geometry)
    result = step_dynamic_pipe_network_coupling(
        depth,
        surface_bed_elevation_m=bed,
        geometry=geometry,
        state=state,
        cell_area_m2=1.0,
        timestep_s=1.0,
        inlet_geometry=InletGeometry(area_m2=0.1, perimeter_m=0.8),
    )

    initial_total = float(depth.sum())
    final_total = float(result.surface_depth_m.sum() + result.state.node_volume_m3.sum() + result.outfall_discharge_m3)

    assert result.surface_capture_m3 > 0.0
    assert result.link_abs_flow_m3 > 0.0
    assert result.outfall_discharge_m3 > 0.0
    assert abs(final_total - initial_total) < 1.0e-12


def test_dynamic_pipe_coupling_limits_multiple_links_from_same_node() -> None:
    """Dynamic pipe coupling should not overdraw a node with multiple outgoing links."""

    depth = np.zeros((1, 1), dtype=np.float64)
    bed = np.zeros_like(depth)
    geometry = DynamicPipeNetworkGeometry(
        inlet_node_index=np.asarray([[-1]], dtype=int),
        node_surface_row=np.asarray([0, 0, 0], dtype=int),
        node_surface_col=np.asarray([0, 0, 0], dtype=int),
        node_invert_elevation_m=np.asarray([0.0, -10.0, -10.0], dtype=float),
        node_storage_area_m2=np.asarray([1.0, 1.0, 1.0], dtype=float),
        node_max_depth_m=np.asarray([2.0, 20.0, 20.0], dtype=float),
        link_from_node_index=np.asarray([0, 0], dtype=int),
        link_to_node_index=np.asarray([1, 2], dtype=int),
        link_length_m=np.asarray([1.0, 1.0], dtype=float),
        link_area_m2=np.asarray([1.0, 1.0], dtype=float),
        link_hydraulic_radius_m=np.asarray([0.25, 0.25], dtype=float),
        link_manning_n=np.asarray([0.0, 0.0], dtype=float),
        link_flow_capacity_m3ps=np.asarray([10.0, 10.0], dtype=float),
        outfall_area_m2=np.asarray([0.0, 0.0, 0.0], dtype=float),
        outfall_coefficient=np.asarray([0.0, 0.0, 0.0], dtype=float),
        outfall_tailwater_head_m=np.asarray([0.0, 0.0, 0.0], dtype=float),
    )
    state = initialize_dynamic_pipe_state(geometry, initial_node_volume_m3=np.asarray([1.0, 0.0, 0.0]))
    result = step_dynamic_pipe_network_coupling(
        depth,
        surface_bed_elevation_m=bed,
        geometry=geometry,
        state=state,
        cell_area_m2=1.0,
        timestep_s=1.0,
        inlet_geometry=InletGeometry(area_m2=0.1, perimeter_m=0.8),
    )

    assert result.state.node_volume_m3[0] >= -1.0e-12
    assert np.isclose(result.state.node_volume_m3.sum(), 1.0)
    assert np.isclose(result.link_abs_flow_m3, 1.0)


def test_dynamic_pipe_coupling_can_use_circular_conduit_geometry() -> None:
    """Dynamic pipe coupling should derive link area/radius from circular conduit depth when provided."""

    depth = np.asarray([[0.30, 0.0]], dtype=np.float64)
    bed = np.zeros_like(depth)
    geometry = DynamicPipeNetworkGeometry(
        inlet_node_index=np.asarray([[0, -1]], dtype=int),
        node_surface_row=np.asarray([0, 0], dtype=int),
        node_surface_col=np.asarray([0, 1], dtype=int),
        node_invert_elevation_m=np.asarray([-0.5, -0.5], dtype=float),
        node_storage_area_m2=np.asarray([1.0, 1.0], dtype=float),
        node_max_depth_m=np.asarray([2.0, 2.0], dtype=float),
        link_from_node_index=np.asarray([0], dtype=int),
        link_to_node_index=np.asarray([1], dtype=int),
        link_length_m=np.asarray([5.0], dtype=float),
        link_area_m2=np.asarray([0.01], dtype=float),
        link_hydraulic_radius_m=np.asarray([0.01], dtype=float),
        link_manning_n=np.asarray([0.02], dtype=float),
        link_flow_capacity_m3ps=np.asarray([10.0], dtype=float),
        outfall_area_m2=np.asarray([0.0, 1.0], dtype=float),
        outfall_coefficient=np.asarray([0.0, 1.0], dtype=float),
        outfall_tailwater_head_m=np.asarray([0.0, -10.0], dtype=float),
        link_invert_elevation_m=np.asarray([-0.5], dtype=float),
        link_diameter_m=np.asarray([1.0], dtype=float),
        link_minor_loss_coefficient=np.asarray([0.1], dtype=float),
        pressurized_wave_speed_mps=25.0,
    )
    result = step_dynamic_pipe_network_coupling(
        depth,
        surface_bed_elevation_m=bed,
        geometry=geometry,
        state=initialize_dynamic_pipe_state(geometry),
        cell_area_m2=1.0,
        timestep_s=1.0,
        inlet_geometry=InletGeometry(area_m2=0.2, perimeter_m=0.8),
    )

    assert result.surface_capture_m3 > 0.0
    assert result.link_abs_flow_m3 > 0.0
    assert abs(float(depth.sum()) - float(result.surface_depth_m.sum() + result.state.node_volume_m3.sum() + result.outfall_discharge_m3)) < 1.0e-12


def test_dynamic_pipe_coupling_can_surcharge_from_high_node_head() -> None:
    """A high node head should return water through the inlet orifice to the surface."""

    depth = np.asarray([[0.0]], dtype=np.float64)
    bed = np.zeros_like(depth)
    geometry = DynamicPipeNetworkGeometry(
        inlet_node_index=np.asarray([[0]], dtype=int),
        node_surface_row=np.asarray([0], dtype=int),
        node_surface_col=np.asarray([0], dtype=int),
        node_invert_elevation_m=np.asarray([0.0], dtype=float),
        node_storage_area_m2=np.asarray([1.0], dtype=float),
        node_max_depth_m=np.asarray([2.0], dtype=float),
        link_from_node_index=np.asarray([], dtype=int),
        link_to_node_index=np.asarray([], dtype=int),
        link_length_m=np.asarray([], dtype=float),
        link_area_m2=np.asarray([], dtype=float),
        link_hydraulic_radius_m=np.asarray([], dtype=float),
        link_manning_n=np.asarray([], dtype=float),
        link_flow_capacity_m3ps=np.asarray([], dtype=float),
        outfall_area_m2=np.asarray([0.0], dtype=float),
        outfall_coefficient=np.asarray([0.0], dtype=float),
        outfall_tailwater_head_m=np.asarray([0.0], dtype=float),
    )
    state = initialize_dynamic_pipe_state(geometry, initial_node_volume_m3=np.asarray([1.0]))
    result = step_dynamic_pipe_network_coupling(
        depth,
        surface_bed_elevation_m=bed,
        geometry=geometry,
        state=state,
        cell_area_m2=1.0,
        timestep_s=1.0,
        inlet_geometry=InletGeometry(area_m2=0.1, perimeter_m=0.8),
    )

    assert result.surface_surcharge_m3 > 0.0
    assert result.surface_depth_m[0, 0] > 0.0
    assert np.isclose(
        float(result.surface_depth_m.sum() + result.state.node_volume_m3.sum()),
        1.0,
    )
