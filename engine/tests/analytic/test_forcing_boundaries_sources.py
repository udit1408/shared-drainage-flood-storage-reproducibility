"""Analytic checks for stage boundaries, inflow hydrographs and point sources (all backends)."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceState,
    build_triangular_surface_topology,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.forcing import (
    InflowBoundary,
    PointSource,
    StageBoundary,
    SurfaceForcingBuilder,
    TimeSeries,
    assign_boundary_code,
    boundary_edge_geometry,
    select_edges_near_polyline,
)

pytestmark = pytest.mark.analytic

BACKENDS = ["numpy"]
try:
    import mlx.core as _mx

    if not getattr(_mx, "__floodastra_cupy_shim__", False):
        BACKENDS.append("mlx")
except ImportError:
    pass
try:
    import cupy  # noqa: F401

    BACKENDS.append("cupy")
except ImportError:
    pass


def _basin(nx: int = 20, ny: int = 10, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _run(name, topo_host, builder, t_end, h0=None, cfl=0.4):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    topo = triangular_topology_to_backend(topo_host, backend)
    n = topo_host.cell_area_m2.shape[0]
    h0 = np.zeros(n, np.float32) if h0 is None else h0.astype(np.float32)
    state = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                   hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    t, boundary_net = 0.0, 0.0
    while t < t_end - 1e-9:
        dt = min(stable_triangular_timestep_s(topo, state, cfl=cfl), 2.0, t_end - t)
        state, diag = step_triangular_surface(state, topo, builder.forcing(t, dt, xp), timestep_s=dt)
        boundary_net += float(_host(diag.boundary_net_flux_m3, name))
        t += dt
    h = _host(state.h_m, name).astype(np.float64)
    volume = float(np.sum(h * np.asarray(topo_host.cell_area_m2, dtype=np.float64)))
    return h, volume, boundary_net


@pytest.mark.parametrize("name", BACKENDS)
def test_tide_fills_basin_to_stage_and_closes_mass(name: str) -> None:
    nodes, tris = _basin()
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]),
                                             manning_n=0.03, boundary_mode="closed")
    geom = boundary_edge_geometry(nodes, tris)
    west = select_edges_near_polyline(geom, np.array([[0.0, 0.0], [0.0, 100.0]]), tolerance_m=0.5)
    assert west.size == 10
    topo = assign_boundary_code(topo, west, "dirichlet_stage")
    tide = StageBoundary(west, TimeSeries(np.array([0.0, 600.0, 1e6]), np.array([0.0, 1.0, 1.0])))
    centroids = nodes[tris].mean(axis=1)
    builder = SurfaceForcingBuilder(topo, centroids, stage_boundaries=[tide])
    # R1.8: 4800 s (was 2400 s). The HLLC shear wave removes part of HLL's numerical viscosity, so the basin seiche set off
    # by the 600 s tide ramp decays more slowly: max |h - 1| at 2400 s 1.045 cm (R1.6.1 0.782 cm), at 4800 s 0.299 cm
    # (R1.6.1 0.133 cm); mass closes to ~1e-6 in both. The physics asserted (settles at the tide level, ledger closes) is unchanged.
    h, volume, boundary_net = _run(name, topo, builder, t_end=4800.0)
    assert np.allclose(h, 1.0, atol=0.01)  # settles at tide level (engineering tolerance 1 cm)
    assert abs(boundary_net - volume) <= 0.005 * volume  # mass ledger closes within 0.5%


@pytest.mark.parametrize("name", BACKENDS)
def test_inflow_hydrograph_delivers_its_volume(name: str) -> None:
    nodes, tris = _basin()
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]),
                                             manning_n=0.03, boundary_mode="closed")
    geom = boundary_edge_geometry(nodes, tris)
    west = select_edges_near_polyline(geom, np.array([[0.0, 0.0], [0.0, 100.0]]), tolerance_m=0.5)
    inflow = InflowBoundary(west, TimeSeries(np.array([0.0, 200.0, 400.0]), np.array([0.0, 4.0, 0.0])))
    builder = SurfaceForcingBuilder(topo, nodes[tris].mean(axis=1), inflows=[inflow])
    h0 = np.full(tris.shape[0], 0.2)
    _, volume, _ = _run(name, topo, builder, t_end=500.0, h0=h0)
    initial = float(np.sum(h0 * topo.cell_area_m2))
    expected = builder.source_volume_m3(0.0, 500.0)
    assert expected == pytest.approx(800.0)
    assert (volume - initial) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("name", BACKENDS)
def test_point_source_delivers_its_volume(name: str) -> None:
    nodes, tris = _basin()
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]),
                                             manning_n=0.03, boundary_mode="closed")
    source = PointSource((105.0, 52.0), TimeSeries.constant(1.5))
    builder = SurfaceForcingBuilder(topo, nodes[tris].mean(axis=1), point_sources=[source])
    h0 = np.full(tris.shape[0], 0.1)
    _, volume, _ = _run(name, topo, builder, t_end=300.0, h0=h0)
    initial = float(np.sum(h0 * topo.cell_area_m2))
    assert (volume - initial) == pytest.approx(450.0, rel=1e-3)
