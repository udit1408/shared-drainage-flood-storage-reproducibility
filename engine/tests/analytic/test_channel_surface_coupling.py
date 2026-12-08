"""Conservative 1D-2D bank coupling: weir law, overtopping and drainage (all backends)."""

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
from floodastra.coupling.channel_surface import (
    CoupledChannelSurface,
    couple_nodes_to_cells,
    weir_discharge,
)
from floodastra.forcing import SurfaceForcingBuilder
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

CREST = 2.2
BED_2D = 2.0


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def test_weir_law_free_and_submerged() -> None:
    xp = np
    q_free = weir_discharge(xp, np.array([3.0]), np.array([1.0]), np.array([2.0]), np.array([10.0]), 0.385)
    assert q_free[0] == pytest.approx(0.385 * 10 * np.sqrt(2 * 9.80665) * 1.0, rel=1e-12)
    q_sub = weir_discharge(xp, np.array([2.5]), np.array([3.0]), np.array([2.0]), np.array([10.0]), 0.385)
    expected = -0.385 * 10 * np.sqrt(2 * 9.80665) * 1.0 * (1 - (0.5 / 1.0) ** 1.5) ** 0.385
    assert q_sub[0] == pytest.approx(expected, rel=1e-12)
    assert weir_discharge(xp, np.array([2.1]), np.array([1.9]), np.array([2.2]), np.array([5.0]), 0.385)[0] == 0.0


def _system(name: str, channel_level: float, floodplain_depth: float):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nx, ny, dx = 20, 10, 10.0
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    n_cells = tris.shape[0]
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.full(n_cells, BED_2D),
                                                  manning_n=0.04, boundary_mode="closed")
    centroids = nodes[tris].mean(axis=1)
    sections = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=0.0, height_m=3.0) for _ in range(11)]
    net_host = n1.chain_network(sections, spacing_m=20.0, manning_n=0.03)
    node_xy = np.column_stack([np.arange(11) * 20.0, np.full(11, -10.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(11, 20.0), centroids, np.full(11, CREST), radius_m=17.0)
    assert coupling.node.size > 0
    topo = triangular_topology_to_backend(topo_host, backend)
    arr = n1.to_arrays(net_host, xp)
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(topo_host, centroids), network=arr,
        coupling=coupling, xp=xp)
    h0 = np.full(n_cells, floodplain_depth, np.float32)
    surface = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.zeros((n_cells,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n_cells,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), channel_level, dtype=xp.float32)),
                          xp.zeros((10,), dtype=xp.float32))
    area = np.asarray(topo_host.cell_area_m2, dtype=np.float64)
    return xp, system, surface, net, area, arr


def _total(name, surface, net, area):
    return float(np.sum(_host(surface.h_m, name).astype(np.float64) * area) +
                 np.sum(_host(net.volume_m3, name).astype(np.float64)))


def _run(name, system, surface, net, t_end):
    t = 0.0
    while t < t_end - 1e-9:
        dt = min(system.stable_dt(surface), 5.0, t_end - t)
        surface, net = system.step(surface, net, t, dt)
        t += dt
    return surface, net


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_overtopping_channel_floods_floodplain_conservatively(name: str, scheme: str) -> None:
    xp, system, surface, net, area, arr = _system(name, channel_level=3.0, floodplain_depth=0.0)
    system.exchange_scheme = scheme
    v0 = _total(name, surface, net, area)
    surface, net = _run(name, system, surface, net, 1800.0)
    v1 = _total(name, surface, net, area)
    assert v1 == pytest.approx(v0, rel=1e-5)                       # exactly conservative coupling
    assert system.ledger["exchange_1d_to_2d_m3"] > 100.0          # water went onto the floodplain
    level_1d = _host(n1.level_from_volume(arr, net.volume_m3), name)
    assert level_1d.min() >= CREST - 0.02                          # channel cannot drain below crest
    h2 = _host(surface.h_m, name)
    assert h2.max() > 0.0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_flooded_floodplain_drains_into_channel_down_to_crest(name: str, scheme: str) -> None:
    xp, system, surface, net, area, arr = _system(name, channel_level=1.0, floodplain_depth=0.5)
    system.exchange_scheme = scheme
    v0 = _total(name, surface, net, area)
    surface, net = _run(name, system, surface, net, 3600.0)
    v1 = _total(name, surface, net, area)
    assert v1 == pytest.approx(v0, rel=1e-5)
    assert system.ledger["exchange_1d_to_2d_m3"] < -100.0          # net flow into the channel
    level_2d = _host(surface.h_m, name) + BED_2D
    wet = _host(surface.h_m, name) > 0.01
    assert level_2d[wet].mean() < 2.5                               # floodplain level fell
    assert level_2d[wet].mean() > CREST - 0.05                      # but not below the bank crest


@pytest.mark.parametrize("name", BACKENDS)
def test_coupled_state_stays_float32(name: str) -> None:
    xp, system, surface, net, area, arr = _system(name, channel_level=3.0, floodplain_depth=0.1)
    for _ in range(3):
        surface, net = system.step(surface, net, 0.0, 0.5)
    for a in (surface.h_m, surface.hu_m2ps, surface.hv_m2ps, net.volume_m3, net.q_m3ps):
        assert a.dtype == xp.float32


@pytest.mark.parametrize("name", BACKENDS)
def test_bank_capture_removes_its_share_of_momentum(name: str) -> None:
    """ADR-0017: a cell drained by the bank weir keeps its velocity (hu, hv scaled by h_new / h_old);
    R1.5 ('legacy') kept hu, hv, so the velocity hu / h grew as the cell emptied."""
    out = {}
    for mode in ("scale", "legacy"):
        xp, system, surface, net, area, arr = _system(name, channel_level=2.0, floodplain_depth=0.6)
        system.exchange_momentum = mode
        n = int(surface.h_m.shape[0])
        surface = type(surface)(h_m=surface.h_m, hu_m2ps=0.3 * surface.h_m, hv_m2ps=-0.1 * surface.h_m)
        vol = system.exchange_volumes(surface, net, 20.0)
        new = system.apply_exchange(surface, vol)
        out[mode] = [_host(a, name) for a in (surface.h_m, new.h_m, new.hu_m2ps, new.hv_m2ps)]
    h0, h, hu, hv = out["scale"]
    took = (h < h0 - 1e-4) & (h > 1e-3)
    assert took.any()
    np.testing.assert_allclose(hu[took] / h[took], 0.3, rtol=1e-5)               # velocity unchanged
    np.testing.assert_allclose(hv[took] / h[took], -0.1, rtol=1e-5)
    np.testing.assert_allclose(hu[took], 0.3 * h0[took] * h[took] / h0[took], rtol=1e-5)   # share removed
    _, h_l, hu_l, _ = out["legacy"]
    assert np.all(hu_l[took] / h_l[took] > 0.3 * (1 + 1e-4))                       # R1.5: velocity grows


@pytest.mark.parametrize("name", BACKENDS)
def test_cell_draining_through_the_bank_keeps_a_bounded_velocity(name: str) -> None:
    """A floodplain draining into a low channel for 20 min: with the fix the fastest velocity
    stays physical; R1.5 lets drained shallow cells accelerate."""
    peak = {}
    for mode in ("scale", "legacy"):
        xp, system, surface, net, area, arr = _system(name, channel_level=0.5, floodplain_depth=0.3)
        system.exchange_momentum = mode
        surface = type(surface)(h_m=surface.h_m, hu_m2ps=0.2 * surface.h_m, hv_m2ps=0.0 * surface.h_m)
        vmax = 0.0
        t = 0.0
        while t < 1200.0:
            surface, net = system.step(surface, net, t, 1.0)
            t += 1.0
            h = _host(surface.h_m, name)
            u = np.hypot(_host(surface.hu_m2ps, name), _host(surface.hv_m2ps, name)) / np.maximum(h, 1e-6)
            vmax = max(vmax, float(u[h > 1e-3].max(initial=0.0)))
        peak[mode] = vmax
    assert peak["scale"] < 2.0
    assert peak["scale"] <= peak["legacy"]
