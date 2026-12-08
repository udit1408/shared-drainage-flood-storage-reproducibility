"""Semi-implicit 1D network step (ADR-0018): still water, exact volume balance, stability far
beyond the explicit limit, agreement with the explicit scheme on a tidal creek, coupled ledger."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.physics import network1d as n1
from floodastra.physics import structures as st
from floodastra.physics.network_implicit import ImplicitStats, semi_implicit_step

pytestmark = pytest.mark.analytic


def _creek(stub: float | None = 0.3):
    secs = [n1.SectionTable.trapezoid(6.0, 1.5, invert_m=-0.002 * i, height_m=4.0, levels=48) for i in range(41)]
    net = n1.chain_network(secs, spacing_m=50.0, manning_n=0.03)
    L = np.full(40, 50.0)
    if stub is not None:
        L[20] = stub
    net = n1.ChannelNetwork(net.node_invert_m, net.node_plan_length_m, net.node_tables, net.link_up, net.link_dn, L,
                            net.link_manning_n, net.link_tables)
    return n1.to_arrays(net, np)


def test_still_water_stays_still() -> None:
    arr = _creek()
    s = n1.NetworkState(n1.volume_from_level(arr, np.full(41, 1.2, np.float32)), np.zeros(40, np.float32))
    for _ in range(20):
        s, _ = semi_implicit_step(arr, s, 60.0)
    np.testing.assert_allclose(n1.level_from_volume(arr, s.volume_m3), 1.2, atol=1e-5)
    assert np.abs(s.q_m3ps).max() <= 1e-4


def _tidal(arr, solver: str, dt: float, T: float = 7200.0):
    s = n1.NetworkState(n1.volume_from_level(arr, np.full(41, 1.5, np.float32)), np.zeros(40, np.float32))
    fx = np.array([0], np.int32)
    inflow = np.zeros(41, np.float32)
    inflow[-1] = 3.0
    def tide(t):
        return 1.5 + 0.8 * np.sin(2 * np.pi * t / 1800.0)
    t, b, levels, stats = 0.0, 0.0, [], ImplicitStats()
    while t < T - 1e-9:
        if solver == "explicit":
            dt1 = 0.9 * n1.stable_timestep_s(arr, s, cfl=0.7)
            n = int(np.ceil(dt / dt1))
            for k in range(n):
                s, d = n1.step(arr, s, dt / n, node_inflow_m3ps=inflow, fixed_level_nodes=fx,
                               fixed_level_m=np.array([tide(t + (k + 1) * dt / n)], np.float32))
                b += float(d["boundary_in_m3"])
        else:
            s, d = semi_implicit_step(arr, s, dt, node_inflow_m3ps=inflow, fixed_level_nodes=fx,
                                      fixed_level_m=np.array([tide(t + dt)], np.float32), stats=stats)
            b += float(d["boundary_in_m3"])
        t += dt
        if abs(t / 600.0 - round(t / 600.0)) < 1e-9:
            levels.append(n1.level_from_volume(arr, s.volume_m3).astype(np.float64))
    return np.array(levels), s, b


def test_tidal_creek_matches_explicit_and_conserves_volume() -> None:
    arr = _creek(stub=0.3)        # a 0.3 m link: explicit Courant step about 0.05 s
    assert n1.stable_timestep_s(arr, n1.NetworkState(n1.volume_from_level(arr, np.full(41, 2.3, np.float32)),
                                                     np.zeros(40, np.float32))) < 0.1
    ref, _, _ = _tidal(arr, "explicit", 1.0)
    v0 = float(n1.volume_from_level(arr, np.full(41, 1.5, np.float32)).astype(np.float64).sum())
    for dt, tol in ((1.0, 0.02), (5.0, 0.04), (30.0, 0.25)):
        lv, s, b = _tidal(arr, "semi_implicit", dt)
        assert np.all(np.isfinite(lv))
        assert np.abs(lv - ref).max() <= tol
        balance = float(s.volume_m3.astype(np.float64).sum()) - v0 - b - 3.0 * 7200.0
        assert abs(balance) <= 1e-5 * (v0 + 3.0 * 7200.0)


def test_structures_and_drying() -> None:
    """A flap weir and a culvert at time-n heads; a node drains dry without negative volume."""
    arr = _creek(stub=None)
    sa = st.to_arrays(st.Structures(np.array([10, 30]), np.array([st.FLAP_WEIR, st.CULVERT]), np.array([0.6, 0.0]),
                                    np.array([3.0, 2.0]), np.array([0.385, 1.5]), np.array([0.0, 1.0]),
                                    np.zeros(2)), np)
    lvl = np.linspace(2.0, 0.1, 41).astype(np.float32)
    s = n1.NetworkState(n1.volume_from_level(arr, lvl), np.zeros(40, np.float32))
    inflow = np.zeros(41, np.float32)
    inflow[40] = -2.0                     # pumped out downstream
    v0 = float(s.volume_m3.astype(np.float64).sum())
    for _ in range(200):
        s, _ = semi_implicit_step(arr, s, 10.0, node_inflow_m3ps=inflow, structures=sa)
    assert float(s.volume_m3.min()) >= 0.0
    q_flap = s.q_m3ps[10]
    assert q_flap >= 0.0
    removed = v0 - float(s.volume_m3.astype(np.float64).sum())
    assert 0.0 < removed <= 2.0 * 2000.0 + 1e-3
