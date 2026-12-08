"""Storm-drain network coupled to the 2D surface: inlet theory, surcharge, mass balance (ADR-0010)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.pipe_kernels import preissmann_slot_area_m2
from floodastra.core.triangular_backend import (
    TriangularSurfaceState,
    build_triangular_surface_topology,
    triangular_topology_to_backend,
)
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import SurfaceForcingBuilder, TimeSeries
from floodastra.physics import network1d as n1
from floodastra.physics.drain_network import DrainNetwork, DrainNetworkSpec
from floodastra.physics.soil_infiltration import InfiltrationParams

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

G = 9.80665
MMHR = 1.0 / 3.6e6
CREST, BED_2D = 2.2, 2.0


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _xp(name):
    return get_array_backend(BackendConfig(name=name)).xp


def _single_inlet(xp, dtype, perimeter, orifice_area=0.15, area=1.0e4, bed=10.0):
    """One ponded cell, one inlet node, a short wide pipe to a free outfall."""
    spec = DrainNetworkSpec(
        node_invert_m=[0.0, -1.0], node_rim_m=[bed, 0.0], node_storage_area_m2=[1.0, 1.0],
        node_cell=[0, -1], node_is_outfall=[False, True],
        link_from=[0], link_to=[1], link_length_m=[10.0], link_manning_n=[0.013],
        link_geometry_code=[1], link_diameter_m=[2.0], link_from_invert_m=[0.0], link_to_invert_m=[-1.0],
        inlet_orifice_area_m2=orifice_area, inlet_weir_perimeter_m=perimeter)
    a_s = xp.array(np.array([area], dtype=dtype))
    drain = DrainNetwork(spec, a_s, xp.array(np.array([bed], dtype=dtype)), xp)
    return drain


def _drain_down(name, dtype, perimeter, h0, t_end, dt=1.0):
    xp = _xp(name)
    drain = _single_inlet(xp, dtype, perimeter)
    h = xp.array(np.array([h0], dtype=dtype))
    hu = xp.zeros((1,), dtype=h.dtype)
    hv = xp.zeros((1,), dtype=h.dtype)
    t, capture, outfall, first = 0.0, 0.0, 0.0, None
    while t < t_end - 1e-9:
        n = drain.substeps(dt)
        for _ in range(n):
            h, hu, hv, dv = drain.step(h, hu, hv, t, dt / n)
            capture, outfall = capture + dv["capture_m3"], outfall + dv["outfall_m3"]   # device sums
            if first is None:
                first = float(_host(dv["capture_m3"], name)) / (dt / n)
        if name == "mlx":
            drain.xp.eval(h, capture, outfall, *drain.device_arrays())
        t += dt
    capture, outfall = float(_host(capture, name)), float(_host(outfall, name))
    return drain, float(_host(h, name)[0]), capture, outfall, first


@pytest.mark.parametrize("name", BACKENDS)
def test_inlet_weir_regime_matches_weir_drawdown(name: str) -> None:
    """Shallow ponding: capture = C_w P h sqrt(2 g h); A dh/dt = -k h^1.5 has
    h(t) = (h0^-1/2 + k t / (2 A))^-2."""
    dtype = np.float64 if name == "numpy" else np.float32
    p, h0, area, t_end = 1.5, 0.05, 1.0e4, 3000.0
    drain, h, capture, outfall, q0 = _drain_down(name, dtype, p, h0, t_end)
    k = 0.45 * p * math.sqrt(2 * G)
    assert q0 == pytest.approx(k * h0 ** 1.5, rel=1e-9 if dtype == np.float64 else 1e-5)
    h_exact = (h0 ** -0.5 + k * t_end / (2 * area)) ** -2
    assert h == pytest.approx(h_exact, rel=5e-5)
    storage = float(_host(drain.storage_m3(), name))
    assert capture == pytest.approx((h0 - h) * area, rel=1e-5)
    assert capture == pytest.approx(outfall + storage, rel=1e-5)
    assert outfall > 0.9 * capture


@pytest.mark.parametrize("name", BACKENDS)
def test_inlet_orifice_regime_matches_orifice_drawdown(name: str) -> None:
    """Deep ponding, wide grate: capture = C_o A_o sqrt(2 g (z_b + h - H_n)); with H_n near
    the node invert, sqrt(h + dz) falls linearly: sqrt(h0 + dz) - c t / (2 A)."""
    dtype = np.float64 if name == "numpy" else np.float32
    h0, area, t_end, dz = 1.0, 1.0e4, 3000.0, 10.0
    drain, h, capture, outfall, q0 = _drain_down(name, dtype, 50.0, h0, t_end)
    c = 0.62 * 0.15 * math.sqrt(2 * G)
    assert q0 == pytest.approx(c * math.sqrt(h0 + dz), rel=1e-9 if dtype == np.float64 else 1e-5)
    h_exact = (math.sqrt(h0 + dz) - c * t_end / (2 * area)) ** 2 - dz
    # the node head stays within millimetres of its invert while the pipe runs
    assert (h0 - h) == pytest.approx(h0 - h_exact, rel=2e-4)
    assert capture == pytest.approx((h0 - h) * area, rel=1e-5)
    assert capture == pytest.approx(outfall + float(_host(drain.storage_m3(), name)), rel=1e-5)


@pytest.mark.parametrize("name", BACKENDS)
def test_full_bore_pipe_surcharges_and_returns_water_to_the_surface(name: str) -> None:
    """Reservoir cell -> inlet -> sealed node U -> 0.3 m pipe -> dead-end node D in a hollow.
    At steady state the pipe runs full, D sits at its rim, the surcharge returned to D's
    cell equals the pipe flow, and the flow follows Manning full-bore friction
    Q = A R^(2/3) S^(1/2) / n (the steady state of the local inertial update)."""
    xp = _xp(name)
    dtype = np.float64 if name == "numpy" else np.float32
    d_pipe, length, n_man, dt = 0.3, 100.0, 0.013, 0.5
    spec = DrainNetworkSpec(
        node_invert_m=[8.0, 3.0], node_rim_m=[10.0, 5.0], node_storage_area_m2=[1.0, 1.0],
        node_cell=[-1, 1], link_from=[0], link_to=[1], link_length_m=[length], link_manning_n=[n_man],
        link_geometry_code=[1], link_diameter_m=[d_pipe],
        inlet_node=[0], inlet_cell=[0], inlet_orifice_area_m2=0.1, inlet_weir_perimeter_m=50.0)
    area = np.array([1.0e8, 1.0e8], dtype=dtype)
    drain = DrainNetwork(spec, xp.array(area), xp.array(np.array([10.0, 5.0], dtype=dtype)), xp)
    h = xp.array(np.array([2.0, 0.0], dtype=dtype))
    hu = xp.zeros((2,), dtype=h.dtype)
    hv = xp.zeros((2,), dtype=h.dtype)
    v0 = float(np.sum(_host(h, name).astype(np.float64) * area))
    t, ret, ret_last = 0.0, 0.0, 0.0
    while t < 600.0 - 1e-9:
        head_before = _host(drain.node_head(), name).astype(np.float64)
        h, hu, hv, dv = drain.step(h, hu, hv, t, dt)
        ret_last = float(_host(dv["return_m3"], name))
        ret += ret_last
        t += dt
    q = float(_host(drain.link_flow_m3ps, name)[0])
    # heads seen by the link update: U after this step's inlet capture (= Q dt at steady
    # state), D at its rim after the previous step's surcharge return
    h_u, h_d = head_before[0] + q * dt / 1.0, head_before[1]
    depth = 0.5 * ((h_u - 8.0) + (h_d - 3.0))
    assert depth > d_pipe and h_d > 3.0 + d_pipe and h_u > 8.0 + d_pipe   # pressurised along the pipe
    assert h_d == pytest.approx(5.0, abs=1e-4)                       # D held at its rim
    a = float(preissmann_slot_area_m2(np.array([depth]), np.array([d_pipe]))[0])
    q_manning = a * (d_pipe / 4.0) ** (2.0 / 3.0) * math.sqrt((h_u - h_d) / length) / n_man
    assert q == pytest.approx(q_manning, rel=1e-8 if dtype == np.float64 else 1e-5)
    assert ret_last / dt == pytest.approx(q, rel=1e-8 if dtype == np.float64 else 1e-5)
    assert float(_host(drain.node_overflow_m3, name)[1]) == pytest.approx(ret, rel=1e-6)
    v1 = float(np.sum(_host(h, name).astype(np.float64) * area)) + float(_host(drain.storage_m3(), name))
    assert v1 == pytest.approx(v0, rel=1e-7 if dtype == np.float64 else 1e-6)
    assert float(_host(h, name)[1]) * area[1] == pytest.approx(ret, rel=1e-4 if dtype == np.float64 else 5e-2)


def test_flap_gate_and_fixed_tailwater() -> None:
    """A fixed outfall head above the network: no inflow with the flap gate, backflow without."""
    for flap, expect_in in ((True, False), (False, True)):
        spec = DrainNetworkSpec(
            node_invert_m=[0.0, -1.0], node_rim_m=[5.0, 0.0], node_storage_area_m2=[10.0, 1.0],
            node_cell=[0, -1], node_is_outfall=[False, True], link_from=[0], link_to=[1],
            link_length_m=[20.0], link_manning_n=[0.05], link_geometry_code=[2],
            link_rect_width_m=[1.0], link_rect_height_m=[2.0], link_invert_m=[0.0],
            inlet_node=[], outfall_head_m={1: 1.0}, outfall_flap_gate=flap)
        drain = DrainNetwork(spec, np.ones(1), np.full(1, 5.0), np)
        h, z = np.zeros(1), np.zeros(1)
        out = 0.0
        for _ in range(4000):                                       # 1000 s: the U-tube sloshing decays
            h, _, _, dv = drain.step(h, z, z, 0.0, 0.25)
            out += float(dv["outfall_m3"])
        stored = float(drain.storage_m3())
        if expect_in:
            assert out < 0.0 and stored == pytest.approx(-out, rel=1e-9)
            assert drain.node_head()[0] == pytest.approx(1.0, abs=0.05)
        else:
            assert out == 0.0 and stored == 0.0


def test_spec_from_case_arrays_and_outfall_heads() -> None:
    arrays = {
        "node_invert_m": np.array([1.0, 0.5, 0.0], np.float32), "node_rim_m": np.array([3.0, 3.0, 2.0], np.float32),
        "node_storage_area_m2": np.array([0.01, 2.0, 1.0], np.float32), "node_cell": np.array([0, 1, 2]),
        "node_is_outfall": np.array([False, False, True]), "node_x_m": np.zeros(3),
        "link_from": np.array([0, 1]), "link_to": np.array([1, 2]), "link_length_m": np.array([10.0, 10.0]),
        "link_manning_n": np.array([0.015, 0.015]), "link_geometry_code": np.array([2, 2], np.int16),
        "link_diameter_m": np.ones(2), "link_rect_width_m": np.array([1.0, 2.0]),
        "link_rect_height_m": np.ones(2), "link_invert_m": np.array([1.0, 0.5]),
        "link_capacity_m3ps": np.array([1.0, 2.0]), "link_family": np.array(["storm", "trunk"]),
    }
    spec = DrainNetworkSpec.from_arrays(arrays, inlet_mask=np.ones(3, bool), outfall_head_m={2: 0.7},
                                        link_storage_to_nodes=True)
    drain = DrainNetwork(spec, np.ones(3), np.full(3, 3.0), np)
    assert drain.n_inlets == 2                                       # the outfall node gets no inlet
    np.testing.assert_allclose(drain.host.node_area, [0.01 + 5.0, 2.0 + 5.0 + 10.0, 1.0])
    assert drain.node_head()[2] == pytest.approx(0.7)
    np.testing.assert_allclose(drain.host.z_from, [1.0, 0.5])
    free = DrainNetwork(DrainNetworkSpec.from_arrays(arrays), np.ones(3), np.full(3, 3.0), np)
    assert free.node_head()[2] == pytest.approx(0.0)               # free outfall: head at invert
    with pytest.raises(ValueError):                                 # node 1 is not an outfall
        DrainNetwork(DrainNetworkSpec.from_arrays(arrays, outfall_head_m={1: 0.7}), np.ones(3), np.ones(3), np)


# --------------------------------------------------------------------------- coupled runs
def _grid(nx: int = 20, ny: int = 10, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return nodes, tris


def _drain_spec(centroids, bed, inactive: bool = False) -> DrainNetworkSpec:
    """A chain of 8 nodes along y = 55 m, x = 15..155 m, to a free outfall; one 0.3 m pipe
    section in the middle that surcharges."""
    xs = np.arange(8) * 20.0 + 15.0
    cells = np.array([int(np.argmin(np.hypot(*(centroids - (x, 55.0)).T))) for x in xs])
    inv = bed[cells] - 1.5
    inv_out = inv[-1] - 0.3
    n = 9
    diam = np.where(np.arange(8) == 3, 0.3, 0.6)
    return DrainNetworkSpec(
        node_invert_m=np.append(inv, inv_out), node_rim_m=np.append(bed[cells], inv_out + 1.0),
        node_storage_area_m2=np.full(n, 1.5), node_cell=np.append(cells, -1),
        node_is_outfall=np.arange(n) == n - 1, link_from=np.arange(8), link_to=np.arange(1, 9),
        link_length_m=np.full(8, 20.0), link_manning_n=np.full(8, 0.014),
        link_geometry_code=np.where(np.arange(8) >= 6, 2, 1), link_diameter_m=diam,
        link_rect_width_m=np.full(8, 0.8), link_rect_height_m=np.full(8, 1.0),
        inlet_orifice_area_m2=0.0 if inactive else 0.15, inlet_weir_perimeter_m=0.0 if inactive else None,
        initial_node_depth_m=0.0 if inactive else 0.2)


def _system(name, drain: str | None, rain_mmhr=40.0, infiltration=None):
    xp = _xp(name)
    backend = get_array_backend(BackendConfig(name=name))
    nodes, tris = _grid()
    n_cells = tris.shape[0]
    centroids = nodes[tris].mean(axis=1)
    bed = BED_2D + 0.002 * centroids[:, 0] + 0.004 * np.abs(centroids[:, 1] - 55.0)
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.04,
                                                  boundary_mode="closed")
    sections = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=0.0, height_m=3.0) for _ in range(11)]
    arr = n1.to_arrays(n1.chain_network(sections, spacing_m=20.0, manning_n=0.03), xp)
    node_xy = np.column_stack([np.arange(11) * 20.0, np.full(11, -10.0)])
    coupling = couple_nodes_to_cells(node_xy, np.full(11, 20.0), centroids, np.full(11, CREST), radius_m=17.0)
    topo = triangular_topology_to_backend(topo_host, backend)
    spec = None if drain is None else _drain_spec(centroids, bed, inactive=drain == "inactive")
    system = CoupledChannelSurface(
        surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(topo_host, centroids,
                                              rainfall_mps=TimeSeries.constant(rain_mmhr * MMHR)),
        network=arr, coupling=coupling, xp=xp, infiltration=infiltration, drain_network=spec)
    surface = TriangularSurfaceState(h_m=xp.array(np.full(n_cells, 0.05, np.float32)),
                                     hu_m2ps=xp.zeros((n_cells,), dtype=xp.float32),
                                     hv_m2ps=xp.zeros((n_cells,), dtype=xp.float32))
    net = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), 2.5, dtype=xp.float32)),
                          xp.zeros((10,), dtype=xp.float32))
    return system, surface, net, np.asarray(topo_host.cell_area_m2, dtype=np.float64)


def _run(system, surface, net, t_end, dt=2.0):
    t = 0.0
    while t < t_end - 1e-9:
        step = min(dt, t_end - t)
        surface, net = system.step(surface, net, t, step)
        t += step
    return surface, net


def test_drain_off_and_inactive_network_leave_the_coupled_run_unchanged() -> None:
    """NumPy is deterministic; GPU flux kernels use atomics (see ADR-0008)."""
    name = "numpy"
    off, s_off, n_off, _ = _system(name, None)
    assert off.drain is None
    s_off, n_off = _run(off, s_off, n_off, 300.0)
    assert not any(k.startswith("drain_") for k in off.ledger)
    on, s_on, n_on, _ = _system(name, "inactive")
    s_on, n_on = _run(on, s_on, n_on, 300.0)
    for a, b in ((s_off.h_m, s_on.h_m), (s_off.hu_m2ps, s_on.hu_m2ps), (s_off.hv_m2ps, s_on.hv_m2ps),
                 (n_off.volume_m3, n_on.volume_m3), (n_off.q_m3ps, n_on.q_m3ps)):
        np.testing.assert_array_equal(_host(a, name), _host(b, name))
    led = on.ledger
    assert led["drain_capture_m3"] == 0.0 and led["drain_return_m3"] == 0.0 and led["drain_storage_m3"] == 0.0


@pytest.mark.parametrize("name", BACKENDS)
def test_coupled_mass_balance_closes_with_drain_ledger(name: str) -> None:
    infil = InfiltrationParams(30 * MMHR, 5 * MMHR, 4.0 / 3600.0, 0.005)
    system, surface, net, area = _system(name, "on", rain_mmhr=60.0, infiltration=infil)
    led0 = system.ledger

    def volume(s, nt):
        return float(np.sum(_host(s.h_m, name).astype(np.float64) * area)
                     + np.sum(_host(nt.volume_m3, name).astype(np.float64)))

    v0 = volume(surface, net) + led0["drain_initial_storage_m3"]
    surface, net = _run(system, surface, net, 1200.0)
    led = system.ledger
    v1 = volume(surface, net) + led["drain_storage_m3"]
    assert led["drain_capture_m3"] > 0.0 and led["drain_outfall_m3"] > 0.0 and led["drain_return_m3"] > 0.0
    assert float(np.sum(_host(system.drain.node_overflow_m3, name))) > 0.0      # the 0.3 m pipe surcharges
    lhs = v1 + led["drain_outfall_m3"] + led["infiltration_m3"]
    assert lhs == pytest.approx(v0 + led["sources_m3"], rel=5e-6)
    assert led["drain_outfall_m3"] == pytest.approx(float(np.sum(_host(system.drain.outfall_volume_m3, name))),
                                                    rel=1e-5)
    assert surface.h_m.dtype == system.xp.float32
