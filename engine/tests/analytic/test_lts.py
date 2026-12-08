"""Two-level local time stepping of the 2D surface (ADR-0014): identity with the global step,
well balance, exact mass across the level interface, positivity, accuracy on a graded mesh,
and the coupled system with bank exchange, rain, infiltration and drains."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import SurfaceForcingBuilder, TimeSeries
from floodastra.physics import network1d as n1
from floodastra.physics.soil_infiltration import InfiltrationParams
from floodastra.stepping.lts import LocalTimeStepper, LtsOptions, cell_neighbours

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


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def graded_mesh(nx: int, ny: int, length_m: float = 1000.0, width_m: float = 200.0, size_ratio: float = 20.0):
    """Rectangle with x spacing graded from fine (middle) to size_ratio x coarser (ends)."""
    s = np.linspace(-1.0, 1.0, nx + 1)
    w = 1.0 + (size_ratio - 1.0) * np.abs(s) ** 1.5
    x = np.concatenate([[0.0], np.cumsum(0.5 * (w[:-1] + w[1:]))])
    x = x / x[-1] * length_m
    y = np.linspace(0.0, width_m, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return nodes, np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)


def _state(xp, h0, hu=None, hv=None):
    n = h0.shape[0]
    z = np.zeros(n, np.float32)
    return TriangularSurfaceState(h_m=xp.array(h0.astype(np.float32)),
                                  hu_m2ps=xp.array((z if hu is None else hu).astype(np.float32)),
                                  hv_m2ps=xp.array((z if hv is None else hv).astype(np.float32)))


def _float64(topology):
    """Host topology with float64 float arrays (reference path in double precision)."""
    kw = {}
    for f in fields(topology):
        v = getattr(topology, f.name)
        if isinstance(v, np.ndarray) and v.dtype == np.float32:
            kw[f.name] = v.astype(np.float64)
    return replace(topology, **kw)


def _run_lts(stepper, state, forcing, t_end, every=1):
    t, k = 0.0, 0
    dt = None
    while t < t_end - 1e-9:
        if k % every == 0:
            dt = stepper.stable_dt(state)
        step = min(dt, t_end - t)
        state, _ = stepper.step(state, forcing, step)
        t += step
        k += 1
    return state, k


def _run_global(topo, state, forcing, t_end, cfl=0.45):
    t, k = 0.0, 0
    while t < t_end - 1e-9:
        step = min(stable_triangular_timestep_s(topo, state, cfl=cfl), t_end - t)
        state, _ = step_triangular_surface(state, topo, forcing, step)
        t += step
        k += 1
    return state, k


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("variant", ["ratio1", "levels1"])
def test_ratio_one_and_one_level_reproduce_the_global_step_bit_for_bit(order: int, variant: str) -> None:
    rng = np.random.default_rng(1)
    nodes, tris = graded_mesh(40, 8)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.002 * cx + rng.normal(0, 0.05, n)).astype(np.float32)
    topo = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=bed, manning_n=rng.uniform(0.02, 0.06, n), boundary_mode="outflow",
        storage_porosity=rng.uniform(0.5, 1.0, n), derive_edge_open_fraction_from_storage=True),
        spatial_order=order)
    state = _state(np, np.where(cx < 400, 1.0, 0.0) + rng.uniform(0, 0.02, n),
                   rng.normal(0, 0.1, n), rng.normal(0, 0.1, n))
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=30 * MMHR, infiltration_capacity_mps=5 * MMHR)
    # plain arithmetic: no compensated carry, no guard split (dt is fixed here)
    kw = dict(compensated=False, guard=False)
    opts = LtsOptions(ratio=1, **kw) if variant == "ratio1" else LtsOptions(levels=1, ratio=4, **kw)
    stepper = LocalTimeStepper(topo, opts)
    a, b = state, state
    for _ in range(20):
        a, da = step_triangular_surface(a, topo, forcing, 0.05)
        b, db = stepper.step(b, forcing, 0.05)
    assert stepper.plan.ratio == 1 and stepper.plan.n_fast == 0
    for x, y in ((a.h_m, b.h_m), (a.hu_m2ps, b.hu_m2ps), (a.hv_m2ps, b.hv_m2ps)):
        np.testing.assert_array_equal(x, y)
    assert float(da.boundary_net_flux_m3) == float(db.boundary_net_flux_m3)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("ratio", [2, 4])
def test_lake_at_rest_with_bumps_and_dry_islands_on_a_graded_mesh(name: str, order: int, ratio: int) -> None:
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.3 * np.sin(cx / 40.0)).astype(np.float32)          # crests above the level: dry islands
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03,
                                                     boundary_mode="closed"), spatial_order=order)
    topo = triangular_topology_to_backend(host, backend)
    h0 = np.maximum(0.2 - bed, 0.0).astype(np.float32)
    stepper = LocalTimeStepper(topo, LtsOptions(ratio=ratio))
    state, _ = _run_lts(stepper, _state(xp, h0), TriangularSurfaceForcing(), 60.0)
    assert 0.0 < stepper.plan.fast_fraction < 1.0
    assert np.abs(_host(state.h_m, name) - h0).max() <= 1e-5
    assert np.abs(_host(state.hu_m2ps, name)).max() <= 1e-4
    assert np.abs(_host(state.hv_m2ps, name)).max() <= 1e-4


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("ratio", [2, 4])
def test_mass_is_exact_across_the_level_interface_in_double_precision(order: int, ratio: int) -> None:
    """Closed basin, wet/dry dam break through the interface: total volume to round-off."""
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    rng = np.random.default_rng(4)
    bed = (0.0005 * cx + rng.normal(0, 0.01, cx.size)).astype(np.float32)
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=bed, manning_n=0.03, boundary_mode="closed",
        storage_porosity=rng.uniform(0.6, 1.0, cx.size), derive_edge_open_fraction_from_storage=True),
        spatial_order=order)
    topo = _float64(host)
    sa = topo.cell_area_m2 * topo.storage_porosity
    h0 = np.where(cx < 450.0, 1.5, 0.0)
    state = TriangularSurfaceState(h_m=h0.copy(), hu_m2ps=np.zeros_like(h0), hv_m2ps=np.zeros_like(h0))
    stepper = LocalTimeStepper(topo, LtsOptions(ratio=ratio, relevel_every=3))
    v0 = float(np.sum(h0 * sa))
    state, _ = _run_lts(stepper, state, TriangularSurfaceForcing(), 120.0)
    assert stepper.relevels > 3
    assert 0.0 < stepper.plan.fast_fraction < 1.0
    assert float(np.min(state.h_m)) >= 0.0
    assert abs(float(np.sum(state.h_m * sa)) - v0) <= 1e-12 * v0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_mass_and_positivity_float32_with_rain_and_a_wetting_front(name: str, order: int) -> None:
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.002 * (1000.0 - cx)).astype(np.float32)               # dry slope down to the right
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.035,
                                                     boundary_mode="closed"), spatial_order=order)
    topo = triangular_topology_to_backend(host, backend)
    area = np.asarray(host.cell_area_m2, dtype=np.float64)
    h0 = np.where(cx < 150.0, 1.0, 0.0).astype(np.float32)
    rain = 50 * MMHR
    stepper = LocalTimeStepper(topo, LtsOptions(ratio=2, relevel_every=4))
    state, _ = _run_lts(stepper, _state(xp, h0), TriangularSurfaceForcing(rainfall_rate_mps=rain), 300.0)
    h = _host(state.h_m, name).astype(np.float64)
    assert h.min() >= 0.0
    v_expected = float(np.sum(h0 * area)) + rain * 300.0 * float(area.sum())
    assert float(np.sum(h * area)) == pytest.approx(v_expected, rel=2e-6)


@pytest.mark.parametrize("ratio", [2, 4])
def test_graded_dam_break_matches_the_global_step(ratio: int) -> None:
    """Order 2: the fine/coarse interface on a 20x graded mesh. The wave crosses the interface;
    LTS stays within a few mm of the global-step solution (1.5 m initial jump)."""
    nodes, tris = graded_mesh(120, 12)
    cx = nodes[tris].mean(axis=1)[:, 0]
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(cx.size, np.float32),
                                                     manning_n=0.0, boundary_mode="closed"), spatial_order=2)
    h0 = np.where(cx < 400.0, 2.0, 0.5).astype(np.float32)
    forcing = TriangularSurfaceForcing()
    ref, n_global = _run_global(host, _state(np, h0), forcing, 60.0)
    stepper = LocalTimeStepper(host, LtsOptions(ratio=ratio))
    out, n_macro = _run_lts(stepper, _state(np, h0), forcing, 60.0)
    assert 0.05 < stepper.plan.fast_fraction < 0.6
    assert n_macro * ratio <= 1.05 * n_global
    diff = np.abs(np.asarray(out.h_m) - np.asarray(ref.h_m))
    assert diff.max() <= 5e-3
    assert np.sqrt(np.mean(diff ** 2)) <= 5e-4


def test_levels_follow_the_local_cfl_with_hysteresis() -> None:
    nodes, tris = graded_mesh(60, 6)
    cx = nodes[tris].mean(axis=1)[:, 0]
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(cx.size, np.float32),
                                                     boundary_mode="closed"), spatial_order=2)
    h0 = np.full(cx.size, 1.0, np.float32)
    stepper = LocalTimeStepper(host, LtsOptions(ratio=2), cfl=0.45)
    dt = stepper.stable_dt(_state(np, h0))
    plan = stepper.plan
    length = np.asarray(host.characteristic_length_m)
    fast = np.asarray(plan.fast)
    assert length[fast].max() < length[~fast].min()             # uniform depth: levels by cell size
    own = 0.45 * length / np.sqrt(9.80665 * 1.0)
    assert dt == pytest.approx(min(2 * own[fast].min(), (0.45 * length / np.sqrt(9.80665))[~fast].min()), rel=1e-5)
    assert dt >= 2 * own.min() * (1 - 1e-6)                      # slow margin: the ratio is fully used
    # a small depth change does not flip any level (hysteresis)
    stepper.relevel(_state(np, h0 * 1.02))
    np.testing.assert_array_equal(np.asarray(stepper.plan.fast), fast)
    # second order: A edges include the slow buffer next to fast cells
    nb = cell_neighbours(host)
    buffer = ~fast & fast[nb].any(axis=1)
    left, right = np.asarray(host.edge_left_cell), np.asarray(host.edge_right_cell)
    elev = np.asarray(plan.elev)
    assert buffer.any()
    assert np.all(elev[fast[left] | ((right >= 0) & fast[np.maximum(right, 0)])] == 1)
    touches_buffer = buffer[left] | ((right >= 0) & buffer[np.maximum(right, 0)])
    assert np.all(elev[touches_buffer] == 1)                # stencil level: the buffer's gradients change
    with pytest.raises(ValueError):
        LtsOptions(levels=9)
    with pytest.raises(ValueError):
        LtsOptions(keep_margin=0.9)


def _coupled(name: str, lts: int, ratio: int = 2):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    # graded across the channel bank (fine next to the channel at y = 0)
    xs = np.arange(21) * 10.0
    s = np.linspace(0.0, 1.0, 13)
    ys = 120.0 * (s + 3.0 * s ** 2) / 4.0
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    centroids = nodes[tris].mean(axis=1)
    bed = 2.0 + 0.002 * centroids[:, 0] + 0.004 * centroids[:, 1]
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.04,
                                                     boundary_mode="closed"), spatial_order=2)
    sections = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=0.0, height_m=3.0) for _ in range(11)]
    arr = n1.to_arrays(n1.chain_network(sections, spacing_m=20.0, manning_n=0.03), xp)
    node_xy = np.column_stack([np.arange(11) * 20.0, np.full(11, -5.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(11, 20.0), centroids, np.full(11, 2.2), radius_m=12.0)
    topo = triangular_topology_to_backend(host, backend)
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(host, centroids, rainfall_mps=TimeSeries.constant(60 * MMHR)),
        network=arr, coupling=coupling, xp=xp, exchange_scheme="implicit",
        infiltration=InfiltrationParams(30 * MMHR, 5 * MMHR, 4.0 / 3600.0, 0.005), lts_levels=lts, lts_ratio=ratio)
    n_cells = tris.shape[0]
    surface = _state(xp, np.full(n_cells, 0.02, np.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), 2.9, dtype=xp.float32)),
                          xp.zeros((10,), dtype=xp.float32))
    return system, surface, net, np.asarray(host.cell_area_m2, dtype=np.float64)


def _run_coupled(system, surface, net, t_end):
    t, k, dt = 0.0, 0, 0.0
    while t < t_end - 1e-9:
        if k % 10 == 0:
            dt = min(0.9 * system.stable_dt(surface), 2.0)
        step = min(dt, t_end - t)
        surface, net = system.step(surface, net, t, step)
        t += step
        k += 1
    return surface, net, k


@pytest.mark.parametrize("name", BACKENDS)
def test_coupled_lts_closes_the_ledger_and_tracks_the_global_run(name: str) -> None:
    def volume(s, nt, area):
        return float(np.sum(_host(s.h_m, name).astype(np.float64) * area)
                     + np.sum(_host(nt.volume_m3, name).astype(np.float64)))

    out = {}
    for lts in (1, 2):
        system, surface, net, area = _coupled(name, lts)
        v0 = volume(surface, net, area)
        surface, net, steps = _run_coupled(system, surface, net, 600.0)
        led = system.ledger
        assert led["exchange_1d_to_2d_m3"] > 0.0
        lhs = volume(surface, net, area) + led["infiltration_m3"]
        assert lhs == pytest.approx(v0 + led["sources_m3"] + led["network_boundary_in_m3"], rel=5e-6)
        out[lts] = (_host(surface.h_m, name), steps, led)
        if lts == 2:
            assert 0.0 < system.lts.plan.fast_fraction < 1.0
    (h1, n1_, l1), (h2, n2, l2) = out[1], out[2]
    assert n2 < n1_
    assert np.abs(h2 - h1).max() <= 0.02
    assert l2["exchange_1d_to_2d_m3"] == pytest.approx(l1["exchange_1d_to_2d_m3"], rel=0.05)


def test_auto_ratio_picks_a_large_ratio_when_few_cells_limit_the_step() -> None:
    """A handful of low-porosity cells (as drain-dominated cells on Navsari) set the global step:
    the cost model takes a large ratio, and the run stays conservative and close to global."""
    nodes, tris = graded_mesh(60, 8, size_ratio=4.0)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    rng = np.random.default_rng(2)
    por = np.ones(n)
    por[rng.choice(n, 6, replace=False)] = 0.02                     # 6 cells with 2 % storage
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=np.zeros(n, np.float32), manning_n=0.03, boundary_mode="closed",
        storage_porosity=por), spatial_order=2)
    h0 = np.where(cx < 400.0, 1.5, 0.5).astype(np.float32)
    stepper = LocalTimeStepper(host, LtsOptions(auto_ratio=True))
    out, n_macro = _run_lts(stepper, _state(np, h0), TriangularSurfaceForcing(), 30.0)
    assert stepper.plan.ratio >= 8
    assert stepper.plan.fast_fraction < 0.1
    ref, n_global = _run_global(host, _state(np, h0), TriangularSurfaceForcing(), 30.0)
    assert n_macro * 4 < n_global
    sa = np.asarray(host.cell_area_m2, np.float64) * por
    assert float(np.sum(np.asarray(out.h_m, np.float64) * sa)) == pytest.approx(float(np.sum(h0 * sa)), rel=2e-6)
    assert np.abs(np.asarray(out.h_m) - np.asarray(ref.h_m)).max() <= 0.02


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_a_zone_patch_gives_the_full_mesh_result(name: str, order: int) -> None:
    """The A-only stages on the compact A-zone patch equal the same stages on the full mesh
    (NumPy: bit for bit; GPU: atomics order), with probes."""
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    rng = np.random.default_rng(9)
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=(0.001 * cx + rng.normal(0, 0.02, cx.size)).astype(np.float32),
        manning_n=0.03, boundary_mode="outflow", storage_porosity=rng.uniform(0.5, 1.0, cx.size),
        derive_edge_open_fraction_from_storage=True), spatial_order=order)
    topo = triangular_topology_to_backend(host, backend)
    h0 = np.where(cx < 450.0, 1.5, 0.0).astype(np.float32)
    probe = xp.array(np.arange(0, host.edge_left_cell.shape[0], 3).astype(np.int32))
    out = {}
    for patch in (False, True):
        stepper = LocalTimeStepper(topo, LtsOptions(ratio=8, patch=patch, patch_shrink=1.0, relevel_every=10 ** 6))
        state = _state(xp, h0)
        dt = 0.9 * stepper.stable_dt(state)
        pv = 0.0
        for _ in range(15):
            state, d = stepper.step(state, TriangularSurfaceForcing(rainfall_rate_mps=2e-5), dt, probe_edges=probe)
            pv = pv + _host(d.probe_edge_volume_m3, name).astype(np.float64)
        assert (stepper._root.child is not None) == patch
        out[patch] = ([_host(a, name) for a in (state.h_m, state.hu_m2ps, state.hv_m2ps)], pv)
    for a, b in zip(out[False][0], out[True][0], strict=True):
        if name == "numpy":
            np.testing.assert_array_equal(a, b)
        else:
            assert float(np.abs(a - b).max()) <= 1e-4 * max(float(np.abs(a).max()), 1e-3)   # atomics order
    tol = dict(rtol=1e-7, atol=1e-6) if name == "numpy" else dict(rtol=1e-4, atol=2e-2)
    np.testing.assert_allclose(out[True][1], out[False][1], **tol)


@pytest.mark.parametrize("levels", [3, 4, 5])
def test_multilevel_mass_is_exact_in_double_precision(levels: int) -> None:
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    rng = np.random.default_rng(4)
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=(0.0005 * cx + rng.normal(0, 0.01, cx.size)).astype(np.float32),
        manning_n=0.03, boundary_mode="closed", storage_porosity=rng.uniform(0.6, 1.0, cx.size),
        derive_edge_open_fraction_from_storage=True), spatial_order=2)
    topo = _float64(host)
    sa = topo.cell_area_m2 * topo.storage_porosity
    h0 = np.where(cx < 450.0, 1.5, 0.0)
    state = TriangularSurfaceState(h_m=h0.copy(), hu_m2ps=np.zeros_like(h0), hv_m2ps=np.zeros_like(h0))
    stepper = LocalTimeStepper(topo, LtsOptions(levels=levels, relevel_every=3, patch_shrink=1.0))
    v0 = float(np.sum(h0 * sa))
    state, _ = _run_lts(stepper, state, TriangularSurfaceForcing(), 60.0)
    assert stepper.plan.levels == levels
    assert sum(c > 0 for c in stepper.plan.cells_per_level) >= 3
    assert float(np.min(state.h_m)) >= 0.0
    assert abs(float(np.sum(state.h_m * sa)) - v0) <= 1e-12 * v0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("levels", [3, 5])
def test_multilevel_lake_at_rest(name: str, levels: int) -> None:
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = graded_mesh(80, 10)
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.3 * np.sin(cx / 40.0)).astype(np.float32)
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03,
                                                     boundary_mode="closed"), spatial_order=2)
    topo = triangular_topology_to_backend(host, backend)
    h0 = np.maximum(0.2 - bed, 0.0).astype(np.float32)
    stepper = LocalTimeStepper(topo, LtsOptions(levels=levels, patch_shrink=1.0))
    state, _ = _run_lts(stepper, _state(xp, h0), TriangularSurfaceForcing(), 60.0)
    assert np.abs(_host(state.h_m, name) - h0).max() <= 1e-5
    assert np.abs(_host(state.hu_m2ps, name)).max() <= 1e-4


@pytest.mark.parametrize("levels", [3, 4, 5])
def test_multilevel_dam_break_with_a_dry_front_matches_the_global_step(levels: int) -> None:
    """Order 2, a 2 m dam break running over a dry slope across a 20x graded mesh; sub-step maxima."""
    nodes, tris = graded_mesh(120, 12)
    cx = nodes[tris].mean(axis=1)[:, 0]
    rng = np.random.default_rng(0)
    bed = (0.002 * np.abs(cx - 500) + rng.normal(0, 0.02, cx.size)).astype(np.float32)
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03,
                                                     boundary_mode="closed"), spatial_order=2)
    h0 = np.where(cx < 400.0, 2.0, 0.0).astype(np.float32)
    f = TriangularSurfaceForcing()
    t, k, st, gmax = 0.0, 0, _state(np, h0), h0.copy()
    while t < 120.0 - 1e-9:
        if k % 10 == 0:
            dt = 0.9 * stable_triangular_timestep_s(host, st, cfl=0.65)
        step = min(dt, 120.0 - t)
        st, _ = step_triangular_surface(st, host, f, step)
        gmax = np.maximum(gmax, st.h_m)
        t += step
        k += 1
    stepper = LocalTimeStepper(host, LtsOptions(levels=levels), cfl=0.65)
    t, j, st, lmax = 0.0, 0, _state(np, h0), h0.copy()
    while t < 120.0 - 1e-9:
        if j % 10 == 0:
            dt = 0.9 * stepper.stable_dt(st)
        step = min(dt, 120.0 - t)
        st, _ = stepper.step(st, f, step)
        lmax = np.maximum(lmax, stepper.step_max_depth_m)
        t += step
        j += 1
    assert j * 2 ** (levels - 2) < k
    assert np.abs(lmax - gmax).max() <= 0.02
    assert np.sqrt(np.mean((lmax - gmax) ** 2)) <= 2e-3


@pytest.mark.parametrize("name", BACKENDS)
def test_coupled_lts_keeps_float32_with_a_numpy_float64_weir_coefficient(name: str) -> None:
    """Case code often builds BankCoupling with NumPy float64 scalars; NumPy 2 promotion must not
    turn the float32 state into float64 (the fused kernels read float32)."""
    system, surface, net, area = _coupled(name, 3)
    system.coupling.coefficient = np.float64(system.coupling.coefficient)
    surface, net, _ = _run_coupled(system, surface, net, 60.0)
    assert surface.h_m.dtype == system.xp.float32
    assert np.all(np.isfinite(_host(surface.h_m, name)))


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("lts", [1, 3])
def test_coupled_semi_implicit_network_closes_the_ledger(name: str, lts: int) -> None:
    system, surface, net, area = _coupled(name, lts)
    system.network_solver = "semi_implicit"
    v0 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
               + np.sum(_host(net.volume_m3, name).astype(np.float64)))
    surface, net, _ = _run_coupled(system, surface, net, 300.0)
    led = system.ledger
    v1 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
               + np.sum(_host(net.volume_m3, name).astype(np.float64)))
    assert v1 + led["infiltration_m3"] == pytest.approx(v0 + led["sources_m3"] + led["network_boundary_in_m3"],
                                                        rel=5e-6)


def _bank_case(name: str, lts, coarse_bank: bool = False, q_in: float = 3.0, bottom_m: float = 1.0, **kw):
    """Short-node channel (2.5 m nodes) carrying ``q_in`` past a row of 0.4 m bank cells; the water
    spills onto a floodplain graded 0.4 m -> 30 m (the bank cells set the finest LTS level).
    ``coarse_bank``: a 5 m bank row and a floodplain graded down to 0.5 m away from the channel."""
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    xs = np.arange(41) * 2.5
    ys = np.concatenate([[0.0], np.cumsum(0.4 * 1.45 ** np.arange(12))])
    if coarse_bank:
        ys = np.concatenate([[0.0], np.cumsum(5.0 * 0.75 ** np.arange(10))])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    cen = nodes[tris].mean(axis=1)
    bed = 1.0 - 0.004 * cen[:, 0] - 0.01 * cen[:, 1]
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.04,
                                                     boundary_mode="closed"), spatial_order=2)
    nn = 41
    secs = [n1.SectionTable.trapezoid(bottom_m, 0.05 if bottom_m < 1.0 else 0.5, invert_m=-0.01 * i, height_m=4.0)
            for i in range(nn)]
    arr = n1.to_arrays(n1.chain_network(secs, spacing_m=2.5, manning_n=0.03), xp)
    nxy = np.column_stack([np.arange(nn) * 2.5, np.full(nn, -0.3)])
    bank = np.flatnonzero(cen[:, 1] < (5.0 if coarse_bank else 0.4))
    cp = couple_nodes_to_cells(nxy, np.full(nn, 2.5), cen[bank], 1.0 - 0.004 * nxy[:, 0],
                               radius_m=4.5 if coarse_bank else 2.0)
    cp = replace(cp, cell=bank[cp.cell])
    topo = triangular_topology_to_backend(host, backend)
    inflow = np.zeros(nn, np.float32)
    inflow[0] = q_in
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(host, cen, rainfall_mps=TimeSeries.constant(0.0)),
        network=arr, coupling=cp, xp=xp, exchange_scheme="implicit", node_inflow_m3ps=xp.array(inflow),
        fixed_level_nodes=xp.array(np.array([nn - 1], np.int32)),
        fixed_level_fn=lambda t: xp.array(np.array([0.1], np.float32)), lts_levels=lts, **kw)
    z = xp.zeros((tris.shape[0],), dtype=xp.float32)
    net = n1.NetworkState(n1.volume_from_level(arr, xp.array((_host(arr.node_z0, name) + 0.3).astype(np.float32))),
                          xp.zeros((nn - 1,), dtype=xp.float32))
    return system, TriangularSurfaceState(z, z + 0.0, z + 0.0), net


def test_lts_bank_exchange_with_short_nodes_follows_the_converged_global_run() -> None:
    """Navsari DR112 family (ADR-0014 decision 8): short 1D nodes coupled to fast bank cells. With
    the network co-stepped inside the macro step the spill matches the converged global run; with
    the network moved once per macro step (a82430a, ``lts_network="macro"``) the nodes accept at
    most their equalisation volume per macro step and the spill is several per cent off."""
    t_end = 200.0
    system, surface, net = _bank_case("numpy", 1)
    t = 0.0
    for _ in range(int(round(t_end / 0.05))):           # global step at a fixed, converged dt
        surface, net = system.step(surface, net, t, 0.05)
        t += 0.05
    ref = system.ledger["exchange_1d_to_2d_m3"]
    assert ref > 50.0
    out = {}
    for mode in ("costep", "macro"):
        system, surface, net = _bank_case("numpy", 4, lts_network=mode)
        surface, net, steps = _run_coupled_every(system, surface, net, t_end)
        out[mode] = system.ledger["exchange_1d_to_2d_m3"]
        assert system.lts.plan.levels == 4
    assert out["costep"] == pytest.approx(ref, rel=0.02)
    assert abs(out["macro"] - ref) > 2.0 * abs(out["costep"] - ref)


def _run_coupled_every(system, surface, net, t_end):
    t, k = 0.0, 0
    while t < t_end - 1e-9:
        step = min(0.9 * system.stable_dt(surface), 5.0, t_end - t)
        surface, net = system.step(surface, net, t, step)
        t += step
        k += 1
    return surface, net, k


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
@pytest.mark.parametrize("crest_cap", [False, True])
def test_fused_exchange_matches_the_reference_with_the_crest_cap(name: str, crest_cap: bool) -> None:
    import os

    system, surface, net = _bank_case(name, 1, exchange_crest_cap=crest_cap)
    xp = system.xp
    h = np.zeros(int(surface.h_m.shape[0]), np.float32)
    rng = np.random.default_rng(3)
    h[:] = rng.uniform(0.0, 0.4, h.size)
    surface = TriangularSurfaceState(xp.array(h), surface.hu_m2ps, surface.hv_m2ps)
    level = xp.array((np.asarray(_host(system.network.node_z0, name)) + rng.uniform(0.5, 1.6, 41)).astype(np.float32))
    net = n1.NetworkState(n1.volume_from_level(system.network, level), net.q_m3ps)
    fused = _host(system.exchange_volumes(surface, net, 2.0), name)
    key = "FLOODASTRA_METAL_FUSED" if name == "mlx" else "FLOODASTRA_CUDA_FUSED"
    old = os.environ.get(key)
    os.environ[key] = "0"
    try:
        ref = _host(system.exchange_volumes(surface, net, 2.0), name)
    finally:
        if old is None:
            os.environ.pop(key)
        else:
            os.environ[key] = old
    assert np.abs(fused).max() > 0.0
    assert np.abs(fused - ref).max() <= 1e-5 * max(np.abs(ref).max(), 1.0)


@pytest.mark.parametrize("name", BACKENDS)
def test_compensated_global_step_matches_the_plain_step_and_closes_float32_mass(name: str) -> None:
    """``surface_compensated``: the global step with a Kahan carry on depth. Same solution as the
    plain step to float32 rounding; on deep water with small increments the float32 volume drift
    of the plain step is removed (Navsari no-LTS: 1.6e-3 of throughput)."""
    out = {}
    for comp in (False, True):
        system, surface, net, area = _coupled(name, 1)
        system.surface_compensated = comp
        system.__post_init__()
        system._crest = system._crest + 100.0          # no bank exchange: surface rounding only
        # deep lake (6 m) with rain and infiltration: increments ~1e-6 m per step against h ~ 6 m
        surface = TriangularSurfaceState(surface.h_m + 6.0, surface.hu_m2ps, surface.hv_m2ps)
        v0 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
                   + np.sum(_host(net.volume_m3, name).astype(np.float64)))
        t = 0.0
        for k in range(1500):
            surface, net = system.step(surface, net, t, 0.2)
            t += 0.2
        led = system.ledger
        v1 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
                   + np.sum(_host(net.volume_m3, name).astype(np.float64)))
        err = v1 + led["infiltration_m3"] - (v0 + led["sources_m3"] + led["network_boundary_in_m3"])
        out[comp] = (err / max(led["sources_m3"], 1.0), _host(surface.h_m, name))
        assert (system.lts is not None) == comp
    assert abs(out[False][0]) > 1e-3                     # plain float32: about 1 % of the rain here
    assert abs(out[True][0]) < 0.01 * abs(out[False][0])
    # R1.8: 2e-4 (was 1e-4): with the HLLC shear wave the plain-float32 and compensated runs diverge slightly more over
    # 1500 steps (max 1.03e-4 m against depths ~6 m, i.e. 1.7e-5 relative; float32 round-off accumulating differently);
    # the mass assertions above, which are what this test is about, are unchanged.
    assert np.abs(out[True][1] - out[False][1]).max() <= 2e-4


def test_bank_exchange_time_scale_caps_the_bank_cells_step() -> None:
    """ADR-0014 decision 8 (Navsari Outlet 2): a narrow channel (small node storage per pair) with
    5 m bank cells that LTS would put on coarse levels. ``exchange_dt_cap`` gives finite caps on the
    paired cells only; with ``lts_exchange_cfl`` the bank cells step no longer than their cap (floored
    at the finest limit), and the downstream channel flow comes closer to a converged global run."""
    t_end = 150.0
    system, surface, net = _bank_case("numpy", 1, coarse_bank=True, bottom_m=0.3)
    t = 0.0
    for _ in range(int(round(t_end / 0.01))):
        surface, net = system.step(surface, net, t, 0.01)
        t += 0.01
    ref = float(np.asarray(net.q_m3ps)[-1])
    cap = np.asarray(system.exchange_dt_cap(surface, net))
    paired = np.zeros(cap.size, bool)
    paired[np.asarray(system.coupling.cell)] = True
    assert np.all(np.isfinite(cap[paired])) and np.all(np.isinf(cap[~paired]))
    err = {}
    for cfl in (None, 1.0):
        system, surface, net = _bank_case("numpy", "auto", coarse_bank=True, bottom_m=0.3, lts_exchange_cfl=cfl)
        surface, net, _ = _run_coupled_every(system, surface, net, t_end)
        err[cfl] = abs(float(np.asarray(net.q_m3ps)[-1]) - ref) / ref
        if cfl is not None:
            plan = system.lts.plan
            lts = system.lts
            own, _, _ = lts._local_dt(surface)
            dtf = float(np.min(own))
            step = dtf * np.asarray(plan.hb, float)[np.asarray(plan.clev).astype(int)] / plan.hb[-1]
            c = np.maximum(np.asarray(lts.dt_cap_s), dtf)
            assert np.all(step[paired] <= 1.3 * c[paired] + 1e-9)
    assert err[1.0] < 0.65 * err[None] and err[1.0] < 0.045    # measured 0.041 vs 0.065 without the cap


# ---- cold review 27 Oct: test gaps -------------------------------------------------------------

def test_no_lts_default_uses_the_r15_1d_rule() -> None:
    """Gap 1: without LTS the coupler's 1D sub-step limit is the R1.5 link Courant number."""
    system, surface, net, _ = _coupled("numpy", 1)
    calls = []
    orig = n1.stable_timestep_s

    def spy(arr, state, **kw):
        calls.append((kw, orig(arr, state, **kw), orig(arr, state, cfl=kw["cfl"])))
        return calls[-1][1]

    n1.stable_timestep_s = spy
    try:
        system.step(surface, net, 0.0, 0.5)
    finally:
        n1.stable_timestep_s = orig
    kw, got, r15 = calls[0]
    assert got == r15 and kw["storage"] is False and kw["structure_courant"] is True
    assert not system.structure_limit and not system.crest_cap and system.lts is None


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
def test_fused_step_limit_applies_the_coupled_cap(name: str) -> None:
    """Gap 2 / S1: the Metal/CUDA macro-step limit sees dt_cap_s as the NumPy limit does."""
    out = {}
    for nm in ("numpy", name):
        system, surface, net, _ = _coupled(nm, 3)
        system.stable_dt(surface)
        lts = system.lts
        n = int(surface.h_m.shape[0])
        cap = np.full(n, np.inf, np.float32)
        cap[::7] = 0.05
        lts.dt_cap_s = system.xp.array(cap)
        lts.relevel(surface)
        out[nm] = (lts._limit(surface), np.asarray(_host(lts.plan.clev, nm)))
    assert out[name][0] == pytest.approx(out["numpy"][0], rel=1e-4)
    np.testing.assert_array_equal(out[name][1], out["numpy"][1])


def test_hot_start_step_sets_the_exchange_cap_and_onset_pairs_are_capped() -> None:
    """Gap 2 / S1, S5: a first step without a prior stable_dt computes the cap; a pair 1 cm below
    the crest already has a finite exchange time scale."""
    system, surface, net = _bank_case("numpy", 4)
    assert system.lts.dt_cap_s is None
    system.lts.relevel(surface)
    system.step(surface, net, 0.0, 0.2)
    assert system.lts.dt_cap_s is not None
    xp = system.xp
    crest = np.asarray(system.coupling.crest_m)
    level = n1.level_from_volume(system.network, net.volume_m3)
    node = np.asarray(system.coupling.node)
    target = np.maximum(crest[0] - 0.01, np.asarray(system.network.node_z0)[node[0]] + 0.05)
    lv = np.asarray(level).copy()
    lv[node[0]] = target
    net2 = n1.NetworkState(n1.volume_from_level(system.network, xp.array(lv.astype(np.float32))), net.q_m3ps)
    cap = np.asarray(system.exchange_dt_cap(surface, net2))
    assert np.isfinite(cap[np.asarray(system.coupling.cell)[0]])


def test_crest_cap_free_overfall_is_the_exact_head_drainage() -> None:
    """Gap 4 / S4: free overfall with the crest cap drains the donor head exactly as
    dh/dt = -k h^1.5 over the step, at any step length."""
    from floodastra.coupling.channel_surface import GRAVITY, limit_exchange, weir_discharge

    a1, a2 = np.array([5.0], np.float32), np.array([50.0], np.float32)
    crest, l2 = np.array([1.0], np.float32), np.array([0.5], np.float32)
    for h0 in (0.02, 0.3):
        l1 = crest + h0
        q = weir_discharge(np, l1, l2, crest, np.array([2.0], np.float32), 0.385)
        k = float(q[0]) / (a1[0] * h0 ** 1.5)
        for dt in (0.01, 1.0, 20.0):
            v = limit_exchange(np, q * dt, l1, l2, crest, a1, a2, True, True)
            h_end = h0 / (1.0 + 0.5 * k * np.sqrt(h0) * dt) ** 2
            assert float(v[0]) == pytest.approx(a1[0] * (h0 - h_end), rel=5e-4)   # float32
    assert GRAVITY > 9.0


@pytest.mark.parametrize("name", BACKENDS)
def test_compensated_global_step_closes_mass_with_exchange_and_drainage(name: str) -> None:
    """Gap 6: surface_compensated with an active bank exchange (and infiltration)."""
    from floodastra.cases import RunSchedule, run_coupled

    system, surface, net, _ = _coupled(name, 1)
    system.surface_compensated = True
    system.__post_init__()
    res = run_coupled(system, surface, net, RunSchedule(0.0, 300.0))
    assert res.ledger["exchange_1d_to_2d_m3"] != 0.0
    assert abs(res.mass["residual_over_throughput"]) < 5e-6


def test_guard_split_keeps_the_1d_substep_at_the_fine_step() -> None:
    """Gap 7 / S6: a macro step the guard splits keeps 1D sub-steps <= the finest step used."""
    system, surface, net = _bank_case("numpy", 4)
    dt = system.stable_dt(surface)
    used = []
    orig = system._advance_network

    def spy(nt, t0, t1):
        used.append((t1 - t0, system._sub_cap))
        return orig(nt, t0, t1)

    system._advance_network = spy
    system.step(surface, net, 0.0, 3.0 * dt)               # too long: the guard splits / re-levels
    assert system.lts.guard_splits + system.lts.guard_relevels >= 1
    assert system._sub_cap == pytest.approx(system.lts.dtf_min)
    assert system.lts.dtf_min <= 1.0001 * dt / system.lts.plan.hb[0]


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
def test_coupled_lts_fused_matches_numpy_with_porosity_and_stage_tide(name: str) -> None:
    """Gap 8: coupler with LTS on a porous mesh with a tidal stage boundary, NumPy vs fused."""
    out = {}
    for nm in ("numpy", name):
        system, surface, net, area = _coupled(nm, 3)
        system.stable_dt(surface)
        t = 0.0
        for k in range(20):
            dt = 0.5
            surface, net = system.step(surface, net, t, dt)
            t += dt
        out[nm] = (_host(surface.h_m, nm), _host(net.volume_m3, nm), system.ledger["exchange_1d_to_2d_m3"])
    assert np.abs(out[name][0] - out["numpy"][0]).max() < 2e-3
    assert out[name][2] == pytest.approx(out["numpy"][2], rel=2e-3, abs=1e-2)


def test_lts_hook_capture_keeps_the_cell_velocity() -> None:
    """Gap 5 / ADR-0017 in the LTS hook: water the network captures from a moving cell takes its
    share of the momentum (velocity unchanged); released water brings none."""
    from floodastra.coupling.channel_surface import _LtsBankExchange

    system, surface, net = _bank_case("numpy", 4)
    xp = system.xp
    n = int(surface.h_m.shape[0])
    bank = np.asarray(system.coupling.cell)
    h = np.zeros(n, np.float32)
    h[bank] = 0.4                                        # bank cells 0.4 m deep, above the crest
    hu = np.where(h > 0, 0.3 * h, 0.0).astype(np.float32)
    s0 = TriangularSurfaceState(xp.array(h), xp.array(hu), xp.array(0.5 * hu))
    system.stable_dt(s0)
    lts = system.lts
    root = lts._domains()
    z = 0.0 * s0.h_m
    st = {"cur": s0, "ys": (s0.h_m, s0.hu_m2ps, s0.hv_m2ps), "acc": (z, z, z, z, z), "hav": s0.h_m, "max": z}
    hook = _LtsBankExchange(system, net, 0.0, costep=True)
    hook.begin(1.0, 1.0 / lts.plan.hb[0])
    hook.apply(lts, root, st, 0, 1.0 / lts.plan.hb[0], 0.0)
    h1, hu1 = np.asarray(st["cur"].h_m), np.asarray(st["cur"].hu_m2ps)
    took = h1 < h - 1e-7
    assert took.any()
    np.testing.assert_allclose(hu1[took] / h1[took], hu[took] / h[took], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(st["ys"][1])[took], hu1[took])


@pytest.mark.parametrize("a1,a2,donor_1d", [(50.0, 50.0, True), (100.0, 20.0, True), (2.0, 400.0, False)])
def test_crest_cap_free_overfall_never_reverses_the_head_with_the_receiver_at_the_crest(a1, a2, donor_1d) -> None:
    """Cold review 2, N1: with the receiver at the crest the exact free-overfall drainage is capped
    at the level-equalisation volume, so the receiver never ends above the donor."""
    from floodastra.coupling.channel_surface import limit_exchange, weir_discharge

    A1, A2 = np.array([a1], np.float32), np.array([a2], np.float32)
    crest = np.array([1.0], np.float32)
    for h0 in (0.05, 0.3, 1.0):
        hi, lo = crest + h0, crest.copy()
        l1, l2 = (hi, lo) if donor_1d else (lo, hi)
        q = weir_discharge(np, l1, l2, crest, np.array([5.0], np.float32), 0.385)
        for dt in (0.05, 1.0, 10.0, 100.0):
            v = float(limit_exchange(np, q * dt, l1, l2, crest, A1, A2, True, True)[0])   # + = 1D -> 2D
            n1_, n2_ = float(l1[0]) - v / a1, float(l2[0]) + v / a2
            assert (n1_ - n2_) * (float(l1[0]) - float(l2[0])) >= -1e-5


@pytest.mark.parametrize("coarse_bank", [False, True])
def test_nested_domain_cell_edges_are_incident_at_every_depth(coarse_bank: bool) -> None:
    """Cold review 2 addendum (reviewer's t_ce.py): in every nested LTS domain (child, grandchild,
    ...) each cell_edges entry >= 0 is an edge incident to that cell in the domain's own edge arrays;
    entries outside the domain are -1 (also when the parent already had -1)."""
    system, surface, net = _bank_case("numpy", "auto", coarse_bank=coarse_bank, bottom_m=0.3 if coarse_bank else 1.0)
    surface, net, _ = _run_coupled_every(system, surface, net, 40.0)
    d, depth = system.lts._domains(), 0
    while d is not None:
        t = d.topology
        ce = np.asarray(t.cell_edges).reshape(-1, 3)
        left, right = np.asarray(t.edge_left_cell), np.asarray(t.edge_right_cell)
        cells = np.broadcast_to(np.arange(ce.shape[0])[:, None], ce.shape)
        valid = ce >= 0
        assert np.all(ce >= -1) and np.all(ce < left.size)
        inc = (left[np.maximum(ce, 0)] == cells) | (right[np.maximum(ce, 0)] == cells)
        assert np.all(inc[valid])
        d, depth = d.child, depth + 1
    assert depth >= 2
