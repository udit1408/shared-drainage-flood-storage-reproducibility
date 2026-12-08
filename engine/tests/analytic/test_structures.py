"""Hydraulic structures on 1D links: discharge laws and conservation (all backends)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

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

S2G = math.sqrt(2 * 9.80665)


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _q(name, kind, h_up, h_dn, crest=2.0, width=5.0, coef=0.385, opening=0.0, pump=0.0):
    xp = get_array_backend(BackendConfig(name=name)).xp
    s = st.Structures(np.array([0]), np.array([kind]), np.array([crest]), np.array([width]),
                      np.array([coef]), np.array([opening]), np.array([pump]))
    sa = st.to_arrays(s, xp)
    q = st.structure_discharge(xp, sa, xp.array(np.array([h_up], np.float32)), xp.array(np.array([h_dn], np.float32)))
    return float(_host(q, name)[0])


@pytest.mark.parametrize("name", BACKENDS)
def test_discharge_laws(name: str) -> None:
    # free weir: C b sqrt(2g) h^1.5
    assert _q(name, st.WEIR, 3.0, 1.0) == pytest.approx(0.385 * 5 * S2G * 1.0, rel=1e-5)
    # submerged weir, reverse direction
    assert _q(name, st.WEIR, 2.5, 3.0) == pytest.approx(-0.385 * 5 * S2G * (1 - 0.5 ** 1.5) ** 0.385, rel=1e-5)
    # flap weir blocks reverse flow, passes forward
    assert _q(name, st.FLAP_WEIR, 2.5, 3.0) == 0.0
    assert _q(name, st.FLAP_WEIR, 3.0, 1.0) > 0.0
    # submerged gate: Cd b a sqrt(2g dH)  (both levels above the lip)
    q_gate = _q(name, st.GATE, 5.0, 4.0, crest=2.0, coef=0.6, opening=1.0)
    assert q_gate == pytest.approx(0.6 * 5 * 1.0 * S2G * math.sqrt(1.0), rel=1e-5)
    # closed gate passes nothing; tide (flap) gate blocks reverse
    assert _q(name, st.GATE, 5.0, 4.0, opening=0.0) == 0.0
    assert _q(name, st.FLAP_GATE, 4.0, 5.0, coef=0.6, opening=1.0) == 0.0
    # culvert full: A sqrt(2g dH / K)
    q_c = _q(name, st.CULVERT, 6.0, 5.0, crest=2.0, width=2.0, coef=2.0, opening=1.5)
    assert q_c == pytest.approx(2.0 * 1.5 * S2G * math.sqrt(1.0 / 2.0), rel=1e-5)
    # pump on above start level, off below
    assert _q(name, st.PUMP, 2.5, 4.0, crest=2.0, pump=3.0) == pytest.approx(3.0)
    assert _q(name, st.PUMP, 1.5, 4.0, crest=2.0, pump=3.0) == 0.0


@pytest.mark.parametrize("name", BACKENDS)
def test_tide_gate_drains_creek_but_blocks_tide_and_conserves_mass(name: str) -> None:
    """Creek reach (nodes 0-3) -> flap gate (link 3) -> river (nodes 4-5)."""
    xp = get_array_backend(BackendConfig(name=name)).xp
    secs = [n1.SectionTable.trapezoid(6.0, 1.5, invert_m=0.0, height_m=6.0) for _ in range(6)]
    up = np.array([0, 1, 2, 3, 4])
    dn = np.array([1, 2, 3, 4, 5])
    net = n1.ChannelNetwork(np.zeros(6), np.full(6, 50.0), secs, up, dn, np.full(5, 50.0),
                            np.full(5, 0.03), [secs[i] for i in up])
    arr = n1.to_arrays(net, xp)
    gate = st.to_arrays(st.Structures(np.array([3]), np.array([st.FLAP_GATE]), np.array([0.5]),
                                      np.array([3.0]), np.array([0.6]), np.array([1.0]), np.array([0.0])), xp)
    # creek high (3 m), river low (1 m): gate opens and drains the creek
    level = xp.array(np.array([3, 3, 3, 3, 1, 1], np.float32))
    state = n1.NetworkState(n1.volume_from_level(arr, level), xp.zeros((5,), dtype=xp.float32))
    v0 = float(_host(xp.sum(state.volume_m3), name))
    for _ in range(600):
        state, _ = n1.step(arr, state, 1.0, structures=gate)
    h = _host(n1.level_from_volume(arr, state.volume_m3), name)
    assert h[0] < 2.6  # creek drained through the gate
    assert float(_host(xp.sum(state.volume_m3), name)) == pytest.approx(v0, rel=1e-5)
    # river high (4 m), creek low (1 m): gate must stay shut
    level = xp.array(np.array([1, 1, 1, 1, 4, 4], np.float32))
    state = n1.NetworkState(n1.volume_from_level(arr, level), xp.zeros((5,), dtype=xp.float32))
    for _ in range(600):
        state, _ = n1.step(arr, state, 1.0, structures=gate)
    h = _host(n1.level_from_volume(arr, state.volume_m3), name)
    assert np.allclose(h[:4], 1.0, atol=1e-3)


@pytest.mark.parametrize("name", BACKENDS)
def test_pump_moves_water_until_start_level(name: str) -> None:
    xp = get_array_backend(BackendConfig(name=name)).xp
    secs = [n1.SectionTable.trapezoid(4.0, 1.0, invert_m=0.0, height_m=6.0) for _ in range(2)]
    net = n1.ChannelNetwork(np.zeros(2), np.full(2, 100.0), secs, np.array([0]), np.array([1]),
                            np.array([10.0]), np.array([0.03]), [secs[0]])
    arr = n1.to_arrays(net, xp)
    pump = st.to_arrays(st.Structures(np.array([0]), np.array([st.PUMP]), np.array([1.0]), np.array([0.0]),
                                      np.array([0.0]), np.array([0.0]), np.array([0.5])), xp)
    state = n1.NetworkState(n1.volume_from_level(arr, xp.array(np.array([2.0, 2.0], np.float32))),
                            xp.zeros((1,), dtype=xp.float32))
    v_sump0 = float(_host(state.volume_m3, name)[0])
    for _ in range(100):
        state, _ = n1.step(arr, state, 1.0, structures=pump)
    moved = v_sump0 - float(_host(state.volume_m3, name)[0])
    assert moved == pytest.approx(50.0, rel=1e-4)       # 0.5 m3/s for 100 s while above start
    for _ in range(5000):
        state, _ = n1.step(arr, state, 1.0, structures=pump)
    h = _host(n1.level_from_volume(arr, state.volume_m3), name)
    assert h[0] == pytest.approx(1.0, abs=0.02)          # stops at the start level
