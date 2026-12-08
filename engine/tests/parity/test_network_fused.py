"""Fused multistep 1D network kernel (ADR-0016) against the reference ``network1d.step`` loop."""

from __future__ import annotations

import numpy as np
import pytest

BACKENDS = []
try:
    import cupy  # noqa: F401

    BACKENDS.append("cupy")
except ImportError:
    pass
try:
    import mlx.core as _mx

    if not getattr(_mx, "__floodastra_cupy_shim__", False):
        BACKENDS.append("mlx")
except ImportError:
    pass
if not BACKENDS:
    pytest.skip("no GPU backend", allow_module_level=True)

from floodastra.core.backends import get_array_backend  # noqa: E402
from floodastra.core.config import BackendConfig  # noqa: E402
from floodastra.physics import network1d as n1  # noqa: E402
from floodastra.physics import structures as st  # noqa: E402

pytestmark = pytest.mark.parity


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _network(with_conveyance: bool):
    """A 40-node main reach with a 20-node side branch joining at node 20 (short links down to
    0.5 m), every structure kind, and processed tables with conveyance when asked."""
    rng = np.random.default_rng(0)
    secs = [n1.SectionTable.trapezoid(rng.uniform(3, 8), 1.5, invert_m=-0.01 * i, height_m=3.0, levels=32)
            for i in range(60)]
    if with_conveyance:
        secs = [n1.SectionTable(t.invert_m, t.dz_m, t.area_m2, t.width_m, t.radius_m,
                                t.area_m2 * t.radius_m ** (2.0 / 3.0) / 0.03) for t in secs]
    base = n1.chain_network(secs[:40], spacing_m=25.0, manning_n=0.03)
    up, dn, lt = list(base.link_up), list(base.link_dn), list(base.link_tables)
    if with_conveyance:
        lt = secs[1:40]
    for j in range(40, 60):
        up.append(j)
        dn.append(20 if j == 40 else j - 1)
        lt.append(secs[j])
    net = n1.ChannelNetwork(np.array([t.invert_m for t in secs]), np.full(60, 25.0), secs, np.array(up),
                            np.array(dn), np.r_[np.full(39, 25.0), rng.uniform(0.5, 30, 20)], np.full(59, 0.03), lt)
    s = st.Structures(np.array([5, 30, 45, 50, 52, 55]), np.array([1, 2, 3, 4, 5, 6]),
                      np.array([0.5, 0.4, 0.2, 0.3, 0.1, 0.6]), np.array([3.0, 2.0, 1.5, 1.0, 1.2, 0.0]),
                      np.array([0.385, 0.385, 0.6, 0.6, 2.0, 0.0]), np.array([0, 0, 0.5, 0.4, 0.8, 0]),
                      np.array([0, 0, 0, 0, 0, 0.3]))
    return net, s


def _run(name, net, structs, fused, steps=40, n_sub=8, dt=0.5, structure_limit=False):
    xp = get_array_backend(BackendConfig(name=name)).xp
    arr = n1.to_arrays(net, xp)
    sa = st.to_arrays(structs, xp)
    lvl = np.linspace(1.6, 0.8, arr.n_nodes).astype(np.float32)
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array(lvl)), xp.zeros((arr.n_links,), dtype=xp.float32))
    inflow = xp.array(np.r_[2.0, np.zeros(arr.n_nodes - 2), -0.05].astype(np.float32))
    fixed = xp.array(np.array([39], np.int32))
    b_total = 0.0
    for k in range(steps):
        state, b = n1.advance(arr, state, dt / n_sub, n_sub, node_inflow_m3ps=inflow, fixed_level_nodes=fixed,
                              fixed_start_m=xp.array(np.array([0.8 + 0.01 * k], np.float32)),
                              fixed_end_m=xp.array(np.array([0.81 + 0.01 * k], np.float32)),
                              structures=sa, fused=fused, structure_limit=structure_limit)
        b_total += float(_host(b, name))
    return _host(state.volume_m3, name), _host(state.q_m3ps, name), b_total


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("advection", [False, True])
@pytest.mark.parametrize("conveyance", [False, True])
@pytest.mark.parametrize("face", ["max", "upwind"])
def test_fused_network_matches_the_step_loop(name: str, advection: bool, conveyance: bool, face: str,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(n1, "ADVECTION", advection)
    monkeypatch.setattr(n1, "FACE_LEVEL_MODE", face)
    if conveyance:
        monkeypatch.setattr(n1, "FROUDE_LIMIT", 0.9)
    net, structs = _network(conveyance)
    v0, q0, b0 = _run(name, net, structs, fused=False)
    v1, q1, b1 = _run(name, net, structs, fused=True)
    assert float(np.abs(v1 - v0).max()) <= 2e-6 * float(np.abs(v0).max())
    assert float(np.abs(q1 - q0).max()) <= 5e-5 * float(np.abs(q0).max())
    assert b1 == pytest.approx(b0, rel=2e-5)
    # fused runs are bit-reproducible (gathers, no atomics)
    v2, q2, _ = _run(name, net, structs, fused=True)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(q1, q2)


@pytest.mark.parametrize("name", BACKENDS)
def test_fused_network_conserves_mass(name: str) -> None:
    net, structs = _network(False)
    xp = get_array_backend(BackendConfig(name=name)).xp
    arr = n1.to_arrays(net, xp)
    sa = st.to_arrays(structs, xp)
    lvl = np.linspace(1.6, 0.8, arr.n_nodes).astype(np.float32)
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array(lvl)), xp.zeros((arr.n_links,), dtype=xp.float32))
    v0 = float(np.sum(_host(state.volume_m3, name).astype(np.float64)))
    inflow = np.r_[1.0, np.zeros(arr.n_nodes - 1)].astype(np.float32)
    state, _ = n1.advance(arr, state, 0.05, 400, node_inflow_m3ps=xp.array(inflow), structures=sa, fused=True)
    v1 = float(np.sum(_host(state.volume_m3, name).astype(np.float64)))
    assert v1 == pytest.approx(v0 + 1.0 * 20.0, rel=2e-6)


@pytest.mark.parametrize("name", BACKENDS)
def test_fused_network_large_uses_a_full_threadgroup(name: str) -> None:
    """A 3000-node chain: the kernel runs at its largest block size (CUDA caps it by registers)."""
    secs = [n1.SectionTable.trapezoid(4.0, 1.0, invert_m=-0.001 * i, height_m=2.0, levels=16) for i in range(3000)]
    net = n1.chain_network(secs, spacing_m=20.0, manning_n=0.03)
    out = []
    for fused in (False, True):
        xp = get_array_backend(BackendConfig(name=name)).xp
        arr = n1.to_arrays(net, xp)
        lvl = np.linspace(1.2, 0.5, arr.n_nodes).astype(np.float32)
        s = n1.NetworkState(n1.volume_from_level(arr, xp.array(lvl)), xp.zeros((arr.n_links,), dtype=xp.float32))
        s, _ = n1.advance(arr, s, 0.5, 20, fused=fused)
        out.append((_host(s.volume_m3, name), _host(s.q_m3ps, name)))
    assert float(np.abs(out[1][0] - out[0][0]).max()) <= 2e-6 * float(np.abs(out[0][0]).max())
    # near-still water: q is a small difference of large terms (float32 cancellation)
    assert float(np.abs(out[1][1] - out[0][1]).max()) <= 2e-3 * float(np.abs(out[0][1]).max())


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("advection", [False, True])
def test_fused_semi_implicit_matches_the_reference(name: str, advection: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR-0018: the fused Newton-PCG kernel against ``network_implicit.semi_implicit_step``."""
    from floodastra.kernels.network_fused import FusedNetwork, semi_implicit_advance
    from floodastra.physics.network_implicit import semi_implicit_step

    monkeypatch.setattr(n1, "ADVECTION", advection)
    net, structs = _network(False)
    xp = get_array_backend(BackendConfig(name=name)).xp
    out = []
    for fused in (False, True):
        arr = n1.to_arrays(net, xp)
        sa = st.to_arrays(structs, xp)
        lvl = np.linspace(1.6, 0.8, arr.n_nodes).astype(np.float32)
        s = n1.NetworkState(n1.volume_from_level(arr, xp.array(lvl)), xp.zeros((arr.n_links,), dtype=xp.float32))
        inflow = xp.array(np.r_[2.0, np.zeros(arr.n_nodes - 2), -0.05].astype(np.float32))
        fixed = xp.array(np.array([39], np.int32))
        fnet = FusedNetwork(arr, sa, fixed) if fused else None
        for k in range(30):
            a, b = 0.8 + 0.01 * k, 0.81 + 0.01 * k
            if fused:
                s, _ = semi_implicit_advance(fnet, s, 2.0, 1, node_inflow_m3ps=inflow,
                                             fixed_start_m=xp.array(np.array([a], np.float32)),
                                             fixed_end_m=xp.array(np.array([b], np.float32)))
            else:
                s, _ = semi_implicit_step(arr, s, 2.0, node_inflow_m3ps=inflow, fixed_level_nodes=fixed,
                                          fixed_level_m=xp.array(np.array([b], np.float32)), structures=sa)
        out.append((_host(n1.level_from_volume(arr, s.volume_m3), name), _host(s.volume_m3, name)))
    assert float(np.abs(out[1][0] - out[0][0]).max()) <= 2e-3
    v0 = out[0][1].astype(np.float64).sum()
    assert abs(out[1][1].astype(np.float64).sum() - v0) <= 2e-5 * v0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dt", [0.5, 8.0])
def test_fused_structure_limit_matches_the_step_loop(name: str, dt: float) -> None:
    """ADR-0014: structure discharges capped at the level-equalisation volume, fused vs reference,
    at an ordinary and at a long sub-step (where the cap binds)."""
    net, structs = _network(False)
    v0, q0, b0 = _run(name, net, structs, fused=False, steps=10, n_sub=2, dt=dt, structure_limit=True)
    v1, q1, b1 = _run(name, net, structs, fused=True, steps=10, n_sub=2, dt=dt, structure_limit=True)
    assert float(np.abs(v1 - v0).max()) <= 2e-5 * float(np.abs(v0).max())
    assert float(np.abs(q1 - q0).max()) <= 2e-4 * float(np.abs(q0).max())
    v2, q2, _ = _run(name, net, structs, fused=False, steps=10, n_sub=2, dt=dt, structure_limit=False)
    if dt > 1.0:
        assert float(np.abs(q2 - q0).max()) > 0.0       # the cap is active at the long sub-step


def _culvert_chain(n_par: int, xp=np):
    """Reservoir (50 m plan) - culvert - 0.5 m node - n_par parallel culverts - fixed-level node."""
    secs = [n1.SectionTable.trapezoid(2.0, 1.0, invert_m=0.0, height_m=3.0, levels=32) for _ in range(3)]
    up, dn = [0] + [1] * n_par, [1] + [2] * n_par
    m = len(up)
    net = n1.ChannelNetwork(np.zeros(3), np.array([50.0, 0.5, 50.0]), secs, np.array(up), np.array(dn),
                            np.full(m, 1.0), np.full(m, 0.03), [secs[0]] * m)
    s = st.Structures(np.arange(m), np.full(m, 5), np.zeros(m), np.r_[1.5, np.full(n_par, 1.5 / n_par)], np.ones(m),
                      np.full(m, 1.2), np.zeros(m))
    return n1.to_arrays(net, xp), st.to_arrays(s, xp)


def _run_chain(dt, lim, n_par, t_end, xp=np, fused=False):
    arr, sa = _culvert_chain(n_par, xp)
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array(np.array([1.0, 0.9, 0.8], np.float32))),
                            xp.zeros((arr.n_links,), dtype=xp.float32))
    qs, hs = [], []
    inflow = xp.array(np.array([1.0, 0, 0], np.float32))
    for _ in range(int(round(t_end / dt))):
        state, _ = n1.advance(arr, state, dt, 1, node_inflow_m3ps=inflow, fixed_level_nodes=xp.array(np.array([2], np.int32)),
                              fixed_start_m=xp.array(np.array([0.8], np.float32)), fixed_end_m=xp.array(np.array([0.8], np.float32)),
                              structures=sa, fused=fused, structure_limit=lim)
        nm = "cupy" if xp.__name__ == "cupy" else ("mlx" if xp.__name__ == "mlx.core" else "numpy")
        qs.append(float(np.sum(_host(state.q_m3ps, nm)[1:])))
        hs.append(_host(n1.level_from_volume(arr, state.volume_m3), nm))
    q, h = np.array(qs[len(qs) // 2:]), np.array(hs[len(hs) // 2:])
    return q, h


@pytest.mark.parametrize("n_par", [1, 3])
def test_structure_limit_stops_culvert_chatter_between_small_nodes(n_par: int) -> None:
    """Cold review S2/S3: culverts in series through a 0.5 m node, the second as n_par parallel
    culverts. At 0.2 s the unlimited culverts chatter (std ~5 m3/s about the 1 m3/s through-flow);
    capped (head-closure cap with the other flows, shared by the parallel group) the flow is the
    through-flow within 0.2 m3/s; at 0.01-0.05 s the steady heads equal the unlimited converged
    ones within 0.5 mm (no steady-state bias)."""
    q, _ = _run_chain(0.2, False, n_par, 120.0)
    assert q.std() > 2.0
    q, h = _run_chain(0.2, True, n_par, 600.0)
    assert q.std() < 0.2 and abs(q.mean() - 1.0) < 0.01
    _, href = _run_chain(0.005, False, n_par, 600.0)
    for dt in (0.01, 0.05):
        _, hc = _run_chain(dt, True, n_par, 600.0)
        assert np.abs(hc[-1] - href[-1]).max() < 5e-4
    assert np.abs(h[-50:].astype(np.float64).mean(0) - href[-1]).max() < 0.02    # 0.2 s: within 2 cm


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
def test_fused_structure_cap_matches_the_reference_on_series_and_parallel_culverts(name: str) -> None:
    xp = get_array_backend(BackendConfig(name=name)).xp
    for dt in (0.01, 0.2):
        qa, ha = _run_chain(dt, True, 3, 30.0, xp=xp, fused=False)
        qb, hb = _run_chain(dt, True, 3, 30.0, xp=xp, fused=True)
        assert np.abs(ha - hb).max() < 2e-3 and np.abs(qa - qb).max() < 2e-2 * max(1.0, np.abs(qa).max())


def _series_chain(nser: int, npar: int, xp=np):
    """Reservoir - link - nser 0.5 m nodes joined by npar parallel culverts per stage - link - fixed node."""
    secs = [n1.SectionTable.trapezoid(2.0, 1.0, invert_m=0.0, height_m=3.0, levels=64) for _ in range(nser + 2)]
    nn = nser + 2
    up, dn, length = [0], [1], [25.0]
    for k in range(nser - 1):
        for _ in range(npar):
            up.append(1 + k), dn.append(2 + k), length.append(1.0)
    up.append(nser), dn.append(nser + 1), length.append(25.0)
    plan = np.array([50.0] + [0.5] * nser + [50.0])
    net = n1.ChannelNetwork(np.zeros(nn), plan, secs, np.array(up), np.array(dn), np.array(length),
                            np.full(len(up), 0.03), [secs[0]] * len(up))
    sl = np.arange(1, len(up) - 1)
    s = st.Structures(sl, np.full(sl.size, st.CULVERT), np.zeros(sl.size), np.full(sl.size, 1.5), np.ones(sl.size),
                      np.full(sl.size, 1.2), np.zeros(sl.size))
    return n1.to_arrays(net, xp), st.to_arrays(s, xp), sl, nn


def _run_series(nser, npar, dt, t_end=200.0, xp=np, fused=False, name="numpy"):
    arr, sa, sl, nn = _series_chain(nser, npar, xp)
    s = n1.NetworkState(n1.volume_from_level(arr, xp.array(np.full(nn, 0.8, np.float32))), xp.zeros((arr.n_links,), dtype=xp.float32))
    t, rev, hs = 0.0, 0, []
    fixed = xp.array(np.array([nn - 1], np.int32))
    lv = xp.array(np.array([0.8], np.float32))
    while t < t_end - 1e-9:
        q_in = np.zeros(nn, np.float32)
        q_in[0] = 0.5 + 2.5 * np.exp(-((t - 100.0) / 30.0) ** 2)
        h0 = _host(n1.level_from_volume(arr, s.volume_m3), name)
        s, _ = n1.advance(arr, s, dt, 1, node_inflow_m3ps=xp.array(q_in), fixed_level_nodes=fixed, fixed_start_m=lv,
                          fixed_end_m=lv, structures=sa, fused=fused, structure_limit=True)
        h1 = _host(n1.level_from_volume(arr, s.volume_m3), name)
        upn, dnn = _host(arr.link_up, name)[sl], _host(arr.link_dn, name)[sl]
        d0, d1 = h0[upn] - h0[dnn], h1[upn] - h1[dnn]
        rev += int(np.sum((np.sign(d0) != np.sign(d1)) & (np.abs(d0) > 1e-3) & (np.abs(d1) > 1e-3)))
        hs.append(h1)
        t += dt
    return rev, np.array(hs)


@pytest.mark.parametrize("nser,npar", [(4, 1), (4, 3), (7, 3)])
def test_structure_cap_never_reverses_heads_in_series_chains(nser: int, npar: int) -> None:
    """Cold review 2, N2: culvert chains through 4-7 short nodes, parallel groups, a hydrograph:
    with the converged cap and the final clamp no structure head changes sign at 0.05 or 0.2 s."""
    for dt in (0.05, 0.2):
        rev, _ = _run_series(nser, npar, dt)
        assert rev == 0


@pytest.mark.parametrize("name", [b for b in BACKENDS if b != "numpy"])
def test_fused_structure_cap_matches_the_reference_on_a_series_chain(name: str) -> None:
    xp = get_array_backend(BackendConfig(name=name)).xp
    ra, ha = _run_series(7, 3, 0.05, t_end=60.0, xp=xp, fused=False, name=name)
    rb, hb = _run_series(7, 3, 0.05, t_end=60.0, xp=xp, fused=True, name=name)
    assert ra == 0 and rb == 0
    # bit-equal until the cap's discrete clamp first acts (~10 s); float32 sum order then moves it
    assert np.abs(ha[:200] - hb[:200]).max() < 1e-5
    assert np.abs(ha - hb).max() < 0.02
