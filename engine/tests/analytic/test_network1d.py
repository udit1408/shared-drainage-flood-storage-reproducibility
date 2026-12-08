"""Analytic checks for the 1D open-channel network (all backends)."""

from __future__ import annotations

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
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


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _xp(name):
    return get_array_backend(BackendConfig(name=name)).xp


def test_trapezoid_table_matches_closed_form() -> None:
    stations = np.array([0.0, 10.0, 20.0, 30.0])  # 10 m bottom, side slope 2:1, 5 m high
    elevations = np.array([5.0, 0.0, 0.0, 5.0])
    area, width, perim = n1.section_properties(stations, elevations, np.array([3.0]))
    assert area[0] == pytest.approx((10 + 2 * 3) * 3, rel=1e-12)
    assert width[0] == pytest.approx(10 + 2 * 2 * 3, rel=1e-12)
    assert perim[0] == pytest.approx(10 + 2 * 3 * np.sqrt(5), rel=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("advection", [False, True])
def test_still_water_stays_still_over_irregular_sections(name: str, advection: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(n1, "ADVECTION", advection)
    rng = np.random.default_rng(3)
    sections = []
    for _ in range(30):
        st = np.sort(rng.uniform(0, 60, 9))
        st[0], st[-1] = 0.0, 60.0
        el = rng.uniform(0.0, 3.0, 9) + np.array([6, 3, 1, 0, 0, 0, 1, 3, 6])
        sections.append(n1.SectionTable.from_section(st, el, top_m=12.0))
    net = n1.chain_network(sections, spacing_m=50.0, manning_n=0.03)
    xp = _xp(name)
    arr = n1.to_arrays(net, xp)
    level = xp.full((arr.n_nodes,), 7.0, dtype=xp.float32)
    state = n1.NetworkState(n1.volume_from_level(arr, level), xp.zeros((arr.n_links,), dtype=xp.float32))
    v0 = float(_host(xp.sum(state.volume_m3), name))
    for _ in range(500):
        state, diag = n1.step(arr, state, dt=1.0)
    q = _host(state.q_m3ps, name)
    h = _host(n1.level_from_volume(arr, state.volume_m3), name)
    assert np.max(np.abs(q)) < 1e-3
    assert np.max(np.abs(h - 7.0)) < 2e-3
    assert float(_host(xp.sum(state.volume_m3), name)) == pytest.approx(v0, rel=1e-5)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("advection", [False, True])
def test_steady_uniform_flow_reaches_manning_normal_depth(name: str, advection: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(n1, "ADVECTION", advection)
    b, z, n, s0, q_in, dx = 10.0, 2.0, 0.03, 5e-4, 40.0, 100.0
    nodes = 60
    sections = [n1.SectionTable.trapezoid(b, z, invert_m=-s0 * dx * i, height_m=6.0) for i in range(nodes)]
    net = n1.chain_network(sections, spacing_m=dx, manning_n=n)

    def manning_q(y):
        a = (b + z * y) * y
        r = a / (b + 2 * y * np.sqrt(1 + z * z))
        return a * r ** (2 / 3) * np.sqrt(s0) / n

    lo, hi = 1e-3, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if manning_q(mid) < q_in else (lo, mid)
    y_normal = 0.5 * (lo + hi)

    xp = _xp(name)
    arr = n1.to_arrays(net, xp)
    inverts = np.array([t.invert_m for t in sections])
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array((inverts + y_normal).astype(np.float32))),
                            xp.full((arr.n_links,), q_in, dtype=xp.float32))
    inflow = np.zeros(nodes, np.float32)
    inflow[0] = q_in
    inflow = xp.array(inflow)
    fixed = xp.array(np.array([nodes - 1], np.int32))
    fixed_level = xp.array(np.array([inverts[-1] + y_normal], np.float32))
    t = 0.0
    while t < 4 * 3600:
        dt = n1.stable_timestep_s(arr, state, cfl=0.7)
        state, _ = n1.step(arr, state, dt, node_inflow_m3ps=inflow, fixed_level_nodes=fixed,
                           fixed_level_m=fixed_level)
        t += dt
    h = _host(n1.level_from_volume(arr, state.volume_m3), name) - inverts
    q = _host(state.q_m3ps, name)
    middle = slice(15, 45)
    assert np.allclose(h[middle], y_normal, rtol=0.02)   # engineering tolerance: 2 %
    assert np.allclose(q[middle], q_in, rtol=0.01)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("advection", [False, True])
def test_junction_network_conserves_mass_with_inflow(name: str, advection: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(n1, "ADVECTION", advection)
    rng = np.random.default_rng(5)
    secs = [n1.SectionTable.trapezoid(6.0, 1.5, invert_m=float(rng.uniform(0, 0.5)), height_m=4.0)
            for _ in range(7)]
    # Y network: 0-1-2 (branch A), 3-4-2 (branch B), 2-5-6 (stem)
    up = np.array([0, 1, 3, 4, 2, 5])
    dn = np.array([1, 2, 4, 2, 5, 6])
    links = [secs[u] for u in up]
    net = n1.ChannelNetwork(np.array([s.invert_m for s in secs]), np.full(7, 80.0), secs, up, dn,
                            np.full(6, 80.0), np.full(6, 0.035), links)
    xp = _xp(name)
    arr = n1.to_arrays(net, xp)
    level = xp.array(np.array([3.0, 2.5, 2.0, 1.2, 1.5, 1.8, 1.0], np.float32))
    state = n1.NetworkState(n1.volume_from_level(arr, level), xp.zeros((6,), dtype=xp.float32))
    v0 = float(_host(xp.sum(state.volume_m3), name))
    inflow = xp.array(np.array([2.0, 0, 0, 1.0, 0, 0, 0], np.float32))
    t = 0.0
    while t < 1800.0:
        dt = min(n1.stable_timestep_s(arr, state), 1800.0 - t)
        state, _ = n1.step(arr, state, dt, node_inflow_m3ps=inflow)
        t += dt
    v1 = float(_host(xp.sum(state.volume_m3), name))
    assert v1 - v0 == pytest.approx(3.0 * 1800.0, rel=1e-4)


@pytest.mark.parametrize("name", BACKENDS)
def test_short_tidal_channel_follows_downstream_tide(name: str) -> None:
    secs = [n1.SectionTable.trapezoid(20.0, 2.0, invert_m=-3.0, height_m=8.0) for _ in range(11)]
    net = n1.chain_network(secs, spacing_m=100.0, manning_n=0.025)
    xp = _xp(name)
    arr = n1.to_arrays(net, xp)
    state = n1.NetworkState(n1.volume_from_level(arr, xp.full((11,), 1.0, dtype=xp.float32)),
                            xp.zeros((10,), dtype=xp.float32))
    fixed = xp.array(np.array([10], np.int32))
    period = 12.42 * 3600
    t, errors = 0.0, []
    while t < period:
        dt = min(n1.stable_timestep_s(arr, state), 30.0)
        tide = 1.0 + 1.5 * np.sin(2 * np.pi * (t + dt) / period)
        state, diag = n1.step(arr, state, dt, fixed_level_nodes=fixed,
                              fixed_level_m=xp.array(np.array([tide], np.float32)))
        t += dt
        if t > 0.25 * period:
            h = _host(n1.level_from_volume(arr, state.volume_m3), name)
            errors.append(abs(h[0] - tide))
    assert max(errors) < 0.03  # 1 km channel follows a semidiurnal tide within 3 cm


@pytest.mark.parametrize("name", BACKENDS)
def test_tabulated_conveyance_equals_manning_path(name: str) -> None:
    """A conveyance table built from the same geometry and n must give the same flow."""
    n_val = 0.04
    base = [n1.SectionTable.trapezoid(8.0, 1.5, invert_m=-0.001 * 100 * i, height_m=5.0) for i in range(20)]
    with_k = [n1.SectionTable(t.invert_m, t.dz_m, t.area_m2, t.width_m, t.radius_m,
                              t.area_m2 * t.radius_m ** (2.0 / 3.0) / n_val) for t in base]
    xp = _xp(name)
    results = []
    for tables in (base, with_k):
        net = n1.chain_network(tables, spacing_m=100.0, manning_n=n_val)
        net.link_tables = [n1.SectionTable(t.invert_m, t.dz_m, t.area_m2, t.width_m, t.radius_m,
                                           None if tables is base else t.area_m2 * t.radius_m ** (2 / 3) / n_val)
                           for t in net.link_tables]
        arr = n1.to_arrays(net, xp)
        state = n1.NetworkState(n1.volume_from_level(arr, xp.full((20,), 3.0, dtype=xp.float32)),
                                xp.zeros((19,), dtype=xp.float32))
        inflow = np.zeros(20, np.float32)
        inflow[0] = 10.0
        for _ in range(400):
            state, _ = n1.step(arr, state, 2.0, node_inflow_m3ps=xp.array(inflow))
        results.append(_host(state.q_m3ps, name))
    assert np.allclose(results[0], results[1], rtol=1e-3, atol=1e-3)


def test_from_processed_resamples_trapezoid() -> None:
    t = n1.SectionTable.trapezoid(10.0, 2.0, invert_m=1.0, height_m=4.0, levels=200)
    lv = t.invert_m + t.dz_m * np.arange(len(t.area_m2))
    p = n1.SectionTable.from_processed(lv[::7], t.area_m2[::7], t.width_m[::7], t.radius_m[::7],
                                       t.area_m2[::7] * t.radius_m[::7] ** (2 / 3) / 0.03, levels=64)
    probe = 3.0
    i = int((probe - p.invert_m) / p.dz_m)
    level_i = p.invert_m + i * p.dz_m
    assert p.area_m2[i] == pytest.approx((10 + 2 * (level_i - 1.0)) * (level_i - 1.0), rel=0.01)
    assert p.conveyance is not None and p.conveyance[i] > 0


def test_from_processed_continues_with_vertical_walls_above_top() -> None:
    """Above the top processed level a section continues with vertical walls (as in
    section_properties): width = top width, dA/dh = width (storage consistent with flow area),
    R = A / (P_top + 2 dh), K = K_top (A/A_top) (R/R_top)^(2/3). The R1.0 behaviour ("linear")
    kept extrapolating the bank widening, so storage width exceeded dA/dh above the section top
    (in a coupled model: floodplain storage counted again on top of the 2D mesh)."""
    n = 0.03
    t = n1.SectionTable.trapezoid(10.0, 2.0, invert_m=1.0, height_m=4.0, levels=241)
    lv = t.invert_m + t.dz_m * np.arange(len(t.area_m2))
    keep = lv <= 5.0 + 1e-9                     # processed data up to the bank top (level 5)
    lv, a, w, r = lv[keep], t.area_m2[keep], t.width_m[keep], t.radius_m[keep]
    k = a * r ** (2 / 3) / n
    top_w, top_a, top_p = w[-1], a[-1], a[-1] / r[-1]
    assert top_w == pytest.approx(26.0, rel=1e-3)
    probe = np.array([5.5, 6.0, 6.8])
    dh = probe - 5.0
    walls = n1.SectionTable.from_processed(lv, a, w, r, k, levels=200)
    area = top_a + top_w * dh
    radius = area / (top_p + 2 * dh)
    assert walls.at(probe, "width_m") == pytest.approx(np.full(3, top_w), rel=1e-6)
    assert walls.at(probe, "area_m2") == pytest.approx(area, rel=1e-6)
    assert walls.at(probe, "radius_m") == pytest.approx(radius, rel=1e-3)
    assert walls.at(probe, "conveyance") == pytest.approx(area * radius ** (2 / 3) / n, rel=1e-3)
    # storage consistency: integral of width over level equals the area gained above the top
    fine = np.linspace(5.0, 6.8, 400)
    wf = walls.at(fine, "width_m")
    stored = float(np.sum(0.5 * (wf[1:] + wf[:-1]) * np.diff(fine)))
    assert stored == pytest.approx(float(walls.at(np.array([6.8]), "area_m2")[0] - top_a), rel=1e-3)
    # the legacy linear continuation widens the section (defect reproduced, kept as an option)
    legacy = n1.SectionTable.from_processed(lv, a, w, r, k, levels=200, above_top="linear")
    assert legacy.at(np.array([6.8]), "width_m")[0] > 1.1 * top_w
    lw = legacy.at(fine, "width_m")
    legacy_stored = float(np.sum(0.5 * (lw[1:] + lw[:-1]) * np.diff(fine)))
    assert legacy_stored > 1.05 * float(legacy.at(np.array([6.8]), "area_m2")[0] - top_a)
    with pytest.raises(ValueError):
        n1.SectionTable.from_processed(lv, a, w, r, k, above_top="nope")


@pytest.mark.parametrize("name", BACKENDS)
def test_advection_gives_bernoulli_drawdown_in_a_contraction(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Steady subcritical flow through a smooth width contraction (near frictionless): with the
    convective term the level drops by the velocity-head change (Bernoulli); without it, it does not."""
    q_in, h_out, dx, nodes = 30.0, 2.0, 50.0, 41
    x = np.arange(nodes) * dx
    width = 20.0 - 10.0 * np.exp(-(((x - x.mean()) / 300.0) ** 2))      # 20 m -> 10 m -> 20 m
    sections = [n1.SectionTable.trapezoid(float(b), 0.01, invert_m=0.0, height_m=5.0) for b in width]
    links = [n1.SectionTable.trapezoid(float(0.5 * (width[i] + width[i + 1])), 0.01, invert_m=0.0, height_m=5.0)
             for i in range(nodes - 1)]
    net = n1.ChannelNetwork(np.zeros(nodes), np.full(nodes, dx), sections, np.arange(nodes - 1), np.arange(1, nodes),
                            np.full(nodes - 1, dx), np.full(nodes - 1, 1e-4), links)

    def run(advection: bool) -> np.ndarray:
        monkeypatch.setattr(n1, "ADVECTION", advection)
        xp = _xp(name)
        arr = n1.to_arrays(net, xp)
        state = n1.NetworkState(n1.volume_from_level(arr, xp.full((nodes,), h_out, dtype=xp.float32)),
                                xp.full((nodes - 1,), q_in, dtype=xp.float32))
        inflow = np.zeros(nodes, np.float32)
        inflow[0] = q_in
        inflow = xp.array(inflow)
        fixed, level = xp.array(np.array([nodes - 1], np.int32)), xp.array(np.array([h_out], np.float32))
        t = 0.0
        while t < 3600.0:
            dt = n1.stable_timestep_s(arr, state, cfl=0.5)
            state, _ = n1.step(arr, state, dt, node_inflow_m3ps=inflow, fixed_level_nodes=fixed, fixed_level_m=level)
            t += dt
        return _host(n1.level_from_volume(arr, state.volume_m3), name)

    def bernoulli_depth(b: float, energy: float) -> float:
        lo, hi = 0.8, 3.0   # subcritical root
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            e = mid + q_in ** 2 / (2 * 9.80665 * b * b * mid * mid)
            lo, hi = (lo, mid) if e > energy else (mid, hi)
        return 0.5 * (lo + hi)

    mid = nodes // 2
    with_adv, without = run(True), run(False)
    energy = h_out + q_in ** 2 / (2 * 9.80665 * width[-1] ** 2 * h_out ** 2)
    expected_drop = h_out - bernoulli_depth(float(width[mid]), energy)
    drop_adv = with_adv[-3] - with_adv[mid]
    drop_none = without[-3] - without[mid]
    assert expected_drop > 0.01
    assert drop_adv == pytest.approx(expected_drop, rel=0.25)   # captures the velocity-head drawdown
    assert abs(drop_none) < 0.25 * expected_drop                 # local inertial misses it


def test_series_link_table_identical_sections_and_sill() -> None:
    a = n1.SectionTable.trapezoid(10.0, 2.0, invert_m=0.0, height_m=5.0)
    same = n1.SectionTable.series(a, a, manning_n=0.03)
    lv = np.array([1.0, 2.5, 4.0])
    k_a = a.at(lv, "area_m2") * a.at(lv, "radius_m") ** (2 / 3) / 0.03
    assert np.allclose(same.at(lv, "conveyance"), k_a, rtol=5e-3)            # identical ends: plain K
    sill = n1.SectionTable.trapezoid(10.0, 2.0, invert_m=3.0, height_m=2.0)
    s = n1.SectionTable.series(a, sill, manning_n=0.03)
    assert s.invert_m == pytest.approx(3.0)                                   # the sill controls
    k_sill = sill.at(np.array([3.5]), "area_m2") * sill.at(np.array([3.5]), "radius_m") ** (2 / 3) / 0.03
    assert s.at(np.array([3.5]), "conveyance")[0] < 1.5 * k_sill[0]           # dominated by the sill


def test_froude_cap_limits_discharge_and_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert n1.FROUDE_LIMIT is None
    sections = [n1.SectionTable.trapezoid(5.0, 1.0, invert_m=-0.01 * i, height_m=3.0) for i in range(20)]
    net = n1.chain_network(sections, spacing_m=20.0, manning_n=0.012)
    arr = n1.to_arrays(net, np)
    level = np.array([2.0] + [0.3 - 0.01 * i for i in range(1, 20)], np.float32)
    state = n1.NetworkState(n1.volume_from_level(arr, level), np.zeros(arr.n_links, np.float32))
    monkeypatch.setattr(n1, "FROUDE_LIMIT", 1.0)
    for _ in range(20):
        state, _ = n1.step(arr, state, 0.5)
    face = np.maximum(n1.level_from_volume(arr, state.volume_m3)[:-1], n1.level_from_volume(arr, state.volume_m3)[1:])
    a = np.array([t.at(np.array([f]), "area_m2")[0] for t, f in zip(net.link_tables, face)])
    b = np.array([t.at(np.array([f]), "width_m")[0] for t, f in zip(net.link_tables, face)])
    q_crit = a * np.sqrt(9.80665 * a / np.maximum(b, 1e-3))
    assert np.all(np.abs(state.q_m3ps) <= q_crit * 1.05 + 1e-6)


def test_storage_bound_ignores_dry_v_nodes_and_is_off_by_default() -> None:
    """Cold review B1: a dry node on a V section (zero width at its bed) must not collapse the
    storage bound; the default rule is the R1.5 link Courant number."""
    secs = [n1.SectionTable.trapezoid(0.001, 1.0, invert_m=-0.01 * i, height_m=2.0) for i in range(6)]
    arr = n1.to_arrays(n1.chain_network(secs, spacing_m=10.0, manning_n=0.03), np)
    lvl = np.array([0.8, 0.7, 0.6, -0.03, -0.04, -0.05], np.float32)     # nodes 3-5 dry (at their bed)
    lvl = np.maximum(lvl, np.asarray(arr.node_z0, np.float32))
    st = n1.NetworkState(n1.volume_from_level(arr, lvl), np.zeros(5, np.float32))
    base = n1.stable_timestep_s(arr, st)
    assert base == n1.stable_timestep_s(arr, st, storage=False)
    wet_only = n1.stable_timestep_s(arr, st, storage=True)
    assert wet_only > 0.2 * base                                          # no collapse from the dry nodes
    full = n1.NetworkState(n1.volume_from_level(arr, np.full(6, 0.8, np.float32)), np.zeros(5, np.float32))
    assert n1.stable_timestep_s(arr, full, storage=True) <= n1.stable_timestep_s(arr, full) + 1e-12
