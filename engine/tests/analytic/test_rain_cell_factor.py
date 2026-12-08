"""Per-cell rain factor: uniform when off, rain only where the factor is non-zero, ledger closes."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceState,
    build_triangular_surface_topology,
    triangular_topology_to_backend,
)
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import SurfaceForcingBuilder, TimeSeries
from floodastra.physics import network1d as n1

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

MMHR = 1.0 / 3.6e6
CREST, BED_2D = 2.2, 2.0


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _grid(nx: int = 20, ny: int = 10, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def _system(name: str, factor: np.ndarray | None, rain_mmhr: float = 40.0):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = _grid()
    n_cells = tris.shape[0]
    bed = BED_2D + 0.002 * nodes[tris].mean(axis=1)[:, 0]
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed,
                                                  manning_n=0.04, boundary_mode="closed")
    centroids = nodes[tris].mean(axis=1)
    sections = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=0.0, height_m=3.0) for _ in range(11)]
    net_host = n1.chain_network(sections, spacing_m=20.0, manning_n=0.03)
    node_xy = np.column_stack([np.arange(11) * 20.0, np.full(11, -10.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(11, 20.0), centroids, np.full(11, CREST), radius_m=17.0)
    topo = triangular_topology_to_backend(topo_host, backend)
    arr = n1.to_arrays(net_host, xp)
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(topo_host, centroids, rainfall_mps=TimeSeries.constant(rain_mmhr * MMHR),
                                              rainfall_cell_factor=factor),
        network=arr, coupling=coupling, xp=xp)
    surface = TriangularSurfaceState(h_m=xp.zeros((n_cells,), dtype=xp.float32),
                                     hu_m2ps=xp.zeros((n_cells,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n_cells,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), 1.0, dtype=xp.float32)),
                          xp.zeros((10,), dtype=xp.float32))
    return system, surface, net, np.asarray(topo_host.cell_area_m2, dtype=np.float64), centroids


def _run(system, surface, net, t_end, dt=2.0):
    t = 0.0
    while t < t_end - 1e-9:
        step = min(dt, t_end - t)
        surface, net = system.step(surface, net, t, step)
        t += step
    return surface, net


def test_factor_of_ones_equals_uniform_rain() -> None:
    """NumPy (deterministic): factor 1 everywhere gives the same states as no factor."""
    s0, a0, n0, _, _ = _system("numpy", None)
    a0, n0 = _run(s0, a0, n0, 300.0)
    n_cells = a0.h_m.shape[0]
    s1, a1, n1_, _, _ = _system("numpy", np.ones(n_cells))
    a1, n1_ = _run(s1, a1, n1_, 300.0)
    for x, y in ((a0.h_m, a1.h_m), (a0.hu_m2ps, a1.hu_m2ps), (n0.volume_m3, n1_.volume_m3), (n0.q_m3ps, n1_.q_m3ps)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert s0.ledger["sources_m3"] == pytest.approx(s1.ledger["sources_m3"], rel=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
def test_rain_only_on_masked_cells_and_ledger_closes(name: str) -> None:
    _, _, _, _, centroids = _system("numpy", None)
    donor = (centroids[:, 0] > 120.0).astype(np.float64)        # rain on the right part only
    system, surface, net, area, _ = _system(name, donor)
    v0 = float(np.sum(_host(net.volume_m3, name).astype(np.float64)))
    surface, net = _run(system, surface, net, 60.0, dt=1.0)        # short: little lateral spreading
    h = _host(surface.h_m, name).astype(np.float64)
    expected = 40.0 * MMHR * 60.0
    inland = centroids[:, 1] > 30.0                                 # away from the bank-coupled cells
    assert np.all(h[(donor == 1.0) & inland] > 0.5 * expected)
    far = centroids[:, 0] < 60.0                                    # well away from the rain edge
    assert np.all(h[far] == 0.0)
    assert system.ledger["sources_m3"] == pytest.approx(expected * float(np.dot(area, donor)), rel=1e-6)
    v1 = float(np.sum(h * area) + np.sum(_host(net.volume_m3, name).astype(np.float64)))
    assert v1 == pytest.approx(v0 + system.ledger["sources_m3"], rel=1e-5)


def test_factor_validation() -> None:
    nodes, tris = _grid(4, 2)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(tris.shape[0]), manning_n=0.03,
                                             boundary_mode="closed")
    cent = nodes[tris].mean(axis=1)
    with pytest.raises(ValueError):
        SurfaceForcingBuilder(topo, cent, rainfall_cell_factor=np.ones(3))
    with pytest.raises(ValueError):
        SurfaceForcingBuilder(topo, cent, rainfall_cell_factor=-np.ones(tris.shape[0]))
