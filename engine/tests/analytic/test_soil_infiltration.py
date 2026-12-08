"""Infiltration with finite soil storage: analytic Horton, storage cap, mass balance (all backends)."""

from __future__ import annotations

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
from floodastra.physics.soil_infiltration import (
    InfiltrationParams,
    SoilInfiltration,
    equivalent_time_s,
    horton_cumulative_m,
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

MMHR = 1.0 / 3.6e6
F0, FC, K = 60.0 * MMHR, 6.0 * MMHR, 4.0 / 3600.0      # Horton: 60 -> 6 mm/h, k = 4 1/h
S_MAX = 0.03                                            # reached after about 2.6 h of ponding
CREST, BED_2D = 2.2, 2.0


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _grid(nx: int = 6, ny: int = 4, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def _analytic_f(t_s):
    return np.minimum(horton_cumulative_m(t_s, F0, FC, K), S_MAX)


def test_equivalent_time_inverts_cumulative_horton() -> None:
    t = np.array([0.0, 1.0, 600.0, 3600.0, 36000.0])
    f = horton_cumulative_m(t, F0, FC, K)
    np.testing.assert_allclose(equivalent_time_s(f, F0, FC, K), t, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("dt", [0.5, 7.0, 300.0])
def test_ponded_operator_matches_analytic_horton_float64(dt: float) -> None:
    op = SoilInfiltration(InfiltrationParams(F0, FC, K, S_MAX), np.ones(2), np)
    h, z = np.full(2, 1.0), np.zeros(2)
    t = 0.0
    while t < 4 * 3600.0 - 1e-9:
        h, _, _, _ = op.apply(h, z, z, dt)
        t += dt
        if abs(t / 1800.0 - round(t / 1800.0)) < 1e-9:
            assert op.cumulative_m[0] == pytest.approx(_analytic_f(t), rel=1e-12)
    assert op.cumulative_m[0] == pytest.approx(S_MAX, rel=1e-12)
    assert h[0] == pytest.approx(1.0 - S_MAX, rel=1e-12)


def test_intermittent_ponding_is_time_step_independent() -> None:
    """Rain below and above capacity, dry spells: F depends on F only, not on dt."""

    def run(dt: float) -> tuple[float, float]:
        op = SoilInfiltration(InfiltrationParams(F0, FC, K, 1.0), np.ones(1), np)
        h, z, t = np.zeros(1), np.zeros(1), 0.0
        while t < 3 * 3600.0 - 1e-9:
            rain = (20.0 * MMHR if (t // 1800) % 2 == 0 else 0.0) + (100.0 * MMHR if 3600 <= t < 5400 else 0.0)
            h, _, _, _ = op.apply(h + rain * dt, z, z, dt)
            t += dt
        return float(op.cumulative_m[0]), float(h[0])

    ref = run(1.0)
    for dt in (10.0, 60.0):
        assert run(dt) == pytest.approx(ref, rel=1e-9)
    assert 0.0 < ref[0] < horton_cumulative_m(3 * 3600.0, F0, FC, K)


@pytest.mark.parametrize("name", BACKENDS)
def test_ponded_closed_basin_follows_cumulative_horton_and_stops_at_s_max(name: str) -> None:
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = _grid(dx=100.0)
    n_cells = tris.shape[0]
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(n_cells),
                                                  manning_n=0.03, boundary_mode="closed")
    topo = triangular_topology_to_backend(topo_host, backend)
    area = np.asarray(topo_host.cell_area_m2, dtype=np.float64)
    op = SoilInfiltration(InfiltrationParams(F0, FC, K, S_MAX), topo.cell_area_m2, xp)
    h0 = 0.2
    zeros = xp.zeros((n_cells,), dtype=xp.float32)
    state = TriangularSurfaceState(h_m=xp.full((n_cells,), h0, dtype=xp.float32), hu_m2ps=zeros, hv_m2ps=zeros)
    forcing = TriangularSurfaceForcing()
    infiltrated, t = 0.0, 0.0
    for t_check in np.arange(1800.0, 4 * 3600.0 + 1.0, 1800.0):
        while t < t_check - 1e-9:
            dt = float(min(stable_triangular_timestep_s(topo, state), 20.0, t_check - t))
            state, _ = step_triangular_surface(state, topo, forcing, dt)
            h, hu, hv, vol = op.apply(state.h_m, state.hu_m2ps, state.hv_m2ps, dt)
            state = TriangularSurfaceState(h_m=h, hu_m2ps=hu, hv_m2ps=hv)
            infiltrated += float(_host(vol, name))
            t += dt
        f = _host(op.cumulative_m, name).astype(np.float64)
        np.testing.assert_allclose(f, _analytic_f(t), rtol=2e-6)
    assert np.all(f <= S_MAX * (1 + 1e-6))
    h = _host(state.h_m, name).astype(np.float64)
    np.testing.assert_allclose(h, h0 - S_MAX, rtol=1e-5)
    assert infiltrated == pytest.approx(S_MAX * area.sum(), rel=1e-5)
    assert op.cumulative_m.dtype == xp.float32 and state.h_m.dtype == xp.float32


def _system(name: str, infiltration: InfiltrationParams | None, rain_mmhr: float = 0.0):
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    nodes, tris = _grid(20, 10)
    n_cells = tris.shape[0]
    bed = BED_2D + 0.002 * nodes[tris].mean(axis=1)[:, 0]          # gentle slope towards the channel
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
        surface_forcing=SurfaceForcingBuilder(topo_host, centroids,
                                              rainfall_mps=TimeSeries.constant(rain_mmhr * MMHR)),
        network=arr, coupling=coupling, xp=xp, infiltration=infiltration)
    h0 = np.full(n_cells, 0.05, np.float32)
    surface = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.zeros((n_cells,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n_cells,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), 2.5, dtype=xp.float32)),
                          xp.zeros((10,), dtype=xp.float32))
    area = np.asarray(topo_host.cell_area_m2, dtype=np.float64)
    return system, surface, net, area, centroids


def _run(system, surface, net, t_end, dt=2.0):
    t = 0.0
    while t < t_end - 1e-9:
        step = min(dt, t_end - t)
        surface, net = system.step(surface, net, t, step)
        t += step
    return surface, net


@pytest.mark.parametrize("name", BACKENDS)
def test_cells_without_loss_are_returned_bit_for_bit(name: str) -> None:
    xp = get_array_backend(BackendConfig(name=name)).xp
    rng = np.random.default_rng(3)
    h = rng.uniform(0.0, 2.0, 1000).astype(np.float32)
    h[::7] = 0.0
    h[::11] = 5.0e-6                                               # below min_depth, momentum kept
    hu = rng.normal(0.0, 1.0, 1000).astype(np.float32)
    hv = rng.normal(0.0, 1.0, 1000).astype(np.float32)
    s_max = np.where(np.arange(1000) % 2 == 0, 0.0, 0.05)          # even cells: S_max = 0
    op = SoilInfiltration(InfiltrationParams(F0, FC, K, s_max), xp.ones((1000,), dtype=xp.float32), xp)
    h1, hu1, hv1, _ = op.apply(xp.array(h), xp.array(hu), xp.array(hv), 30.0)
    for before, after in ((h, h1), (hu, hu1), (hv, hv1)):
        np.testing.assert_array_equal(_host(after, name)[0::2], before[0::2])
    assert np.all(_host(op.cumulative_m, name)[0::2] == 0.0)
    assert np.all(_host(h1, name)[1::2] <= h[1::2])


def test_infiltration_off_and_zero_storage_leave_the_coupled_run_unchanged() -> None:
    """NumPy is deterministic; the GPU flux kernels use atomics (run-to-run round-off),
    so the GPU backends are covered by the operator-level bit-for-bit test above."""
    name = "numpy"
    system_off, s_off, net_off, _, _ = _system(name, None, rain_mmhr=40.0)
    assert system_off.soil_infiltration is None
    s_off, net_off = _run(system_off, s_off, net_off, 300.0)
    assert "infiltration_m3" not in system_off.ledger
    system_zero, s_zero, net_zero, _, _ = _system(name, InfiltrationParams(F0, FC, K, 0.0), rain_mmhr=40.0)
    s_zero, net_zero = _run(system_zero, s_zero, net_zero, 300.0)
    for a, b in ((s_off.h_m, s_zero.h_m), (s_off.hu_m2ps, s_zero.hu_m2ps), (s_off.hv_m2ps, s_zero.hv_m2ps),
                 (net_off.volume_m3, net_zero.volume_m3), (net_off.q_m3ps, net_zero.q_m3ps)):
        np.testing.assert_array_equal(_host(a, name), _host(b, name))
    assert system_zero.ledger["infiltration_m3"] == 0.0


@pytest.mark.parametrize("name", BACKENDS)
def test_coupled_mass_balance_closes_with_infiltration_ledger(name: str) -> None:
    # Land cover: left third soil, middle grass, right third paved (S_max = 0).
    _, _, _, _, centroids = _system("numpy", None)
    cover = np.digitize(centroids[:, 0], [70.0, 140.0])
    params = InfiltrationParams.from_classes(cover, {
        0: (80.0 * MMHR, 10.0 * MMHR, 3.0 / 3600.0, 0.02),
        1: (40.0 * MMHR, 5.0 * MMHR, 4.0 / 3600.0, 0.004),
        2: (40.0 * MMHR, 5.0 * MMHR, 4.0 / 3600.0, 0.0),
    }, initial_storage_fraction=0.25)
    system, surface, net, area, _ = _system(name, params, rain_mmhr=30.0)
    v0 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
               + np.sum(_host(net.volume_m3, name).astype(np.float64)))
    surface, net = _run(system, surface, net, 1800.0)
    ledger = system.ledger
    v1 = float(np.sum(_host(surface.h_m, name).astype(np.float64) * area)
               + np.sum(_host(net.volume_m3, name).astype(np.float64)))
    f = _host(system.soil_infiltration.cumulative_m, name).astype(np.float64)
    f_init = 0.25 * np.choose(cover, [0.02, 0.004, 0.0])
    assert ledger["infiltration_m3"] > 0.0
    assert ledger["infiltration_m3"] == pytest.approx(np.sum((f - f_init) * area), rel=1e-5)
    assert v1 + ledger["infiltration_m3"] == pytest.approx(v0 + ledger["sources_m3"], rel=1e-5)
    assert np.all(f[cover == 2] == 0.0)                              # paved: no loss
    assert np.all(f[cover == 1] <= 0.004 * (1 + 1e-6))               # storage cap holds
    assert np.any(f[cover == 1] > 0.004 * (1 - 1e-4))                # and is reached by the grass cells
    assert surface.h_m.dtype == system.xp.float32


def test_parameter_validation() -> None:
    with pytest.raises(ValueError):
        InfiltrationParams(F0, 2 * F0, K, S_MAX)
    with pytest.raises(ValueError):
        InfiltrationParams(F0, FC, 0.0, S_MAX)
    with pytest.raises(ValueError):
        InfiltrationParams(F0, FC, K, -1.0)
    with pytest.raises(ValueError):
        InfiltrationParams(F0, FC, K, S_MAX, initial_storage_fraction=1.5)
    InfiltrationParams(FC, FC, 0.0, S_MAX)                          # constant rate: k unused
