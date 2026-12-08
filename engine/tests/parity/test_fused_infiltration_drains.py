"""Fused soil-infiltration and drain-network kernels vs their reference twins (ADR-0012).

Each fused GPU run (Metal via MLX, CUDA via CuPy) is compared with the array-code reference
on the same backend and with the NumPy float32 reference, over many steps. Agreement is
float32 round-off: the fused-vs-reference differences are of the same size as the
GPU-reference-vs-NumPy differences.
"""

from __future__ import annotations

import dataclasses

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
from floodastra.physics.drain_network import DrainNetwork, DrainNetworkSpec  # noqa: E402
from floodastra.physics.soil_infiltration import InfiltrationParams, SoilInfiltration  # noqa: E402

pytestmark = pytest.mark.parity


def _xp(name: str):
    return get_array_backend(BackendConfig(name=name)).xp


def _host(x) -> np.ndarray:
    if hasattr(x, "get"):
        x = x.get()
    return np.array(x, dtype=np.float64)


def _close(a, b, rel: float, what: str) -> None:
    a, b = _host(a), _host(b)
    scale = max(float(np.abs(b).max()), 1.0e-30)
    err = float(np.abs(a - b).max()) / scale
    assert err <= rel, f"{what}: max |diff| / max |ref| = {err:.2e} > {rel:.0e}"


# ---------------------------------------------------------------------------- infiltration
N_CELLS = 20_000


def _infiltration_params(kind: str, rng: np.random.Generator) -> InfiltrationParams:
    if kind == "scalar":
        return InfiltrationParams(1.7e-5, 1.7e-6, 1.1e-3, 0.03, 0.1)
    if kind == "classes":                       # uint8 code table (land-cover classes), one class S_max = 0
        cover = rng.integers(0, 3, N_CELLS)
        table = {0: (1.7e-5, 1.7e-6, 1.1e-3, 0.03), 1: (3.0e-5, 0.0, 2.0e-3, 0.05), 2: (1.7e-5, 1.7e-6, 1.1e-3, 0.0)}
        return InfiltrationParams.from_classes(cover, table, initial_storage_fraction=0.2)
    return InfiltrationParams(rng.uniform(1e-5, 3e-5, N_CELLS), rng.uniform(0.0, 1e-6, N_CELLS),
                              rng.uniform(5e-4, 2e-3, N_CELLS), rng.uniform(0.0, 0.05, N_CELLS))


@pytest.mark.parametrize("kind,mode", [("scalar", 0), ("classes", 1), ("per_cell", 2)])
@pytest.mark.parametrize("name", BACKENDS)
def test_fused_infiltration_matches_reference(name: str, kind: str, mode: int) -> None:
    xp = _xp(name)
    rng = np.random.default_rng(3)
    params = _infiltration_params(kind, rng)
    area = rng.uniform(20.0, 80.0, N_CELLS).astype(np.float32)
    fused = SoilInfiltration(params, xp.array(area), xp)
    assert fused._fused and fused._mode == mode
    ref = SoilInfiltration(params, xp.array(area), xp, fused=False)
    host = SoilInfiltration(params, area, np)
    h0 = rng.uniform(0.0, 0.02, N_CELLS).astype(np.float32)
    h0[rng.random(N_CELLS) < 0.3] = 0.0
    hu0 = rng.normal(0.0, 0.01, N_CELLS).astype(np.float32)
    hv0 = rng.normal(0.0, 0.01, N_CELLS).astype(np.float32)
    runs = {"fused": (fused, [xp.array(h0), xp.array(hu0), xp.array(hv0)]),
            "ref": (ref, [xp.array(h0), xp.array(hu0), xp.array(hv0)]),
            "numpy": (host, [h0, hu0, hv0])}
    volume = dict.fromkeys(runs, 0.0)
    for step in range(200):                    # intermittent rain, varying dt
        dt = 0.5 + 0.4 * np.sin(step)
        rain = ((rng.random(N_CELLS) < 0.5) * 2.0e-5 * dt * (step % 50 < 30)).astype(np.float32)
        for key, (soil, state) in runs.items():
            h = state[0] + (rain if key == "numpy" else xp.array(rain))
            h, hu, hv, vol = soil.apply(h, state[1], state[2], dt)
            runs[key] = (soil, [h, hu, hv])
            volume[key] += float(vol)
    for key in ("ref", "numpy"):
        soil, state = runs[key]
        f_soil, f_state = runs["fused"]
        for a, b, what in zip(f_state, state, ("h", "hu", "hv"), strict=True):
            _close(a, b, 5.0e-6, f"{key} {what}")
        _close(f_soil.cumulative_m, soil.cumulative_m, 5.0e-6, f"{key} F")
        _close(f_soil.equivalent_time_s, soil.equivalent_time_s, 5.0e-6, f"{key} t_p")
        assert abs(volume["fused"] - volume[key]) <= 1.0e-6 * volume[key]


@pytest.mark.parametrize("name", BACKENDS)
def test_fused_infiltration_keeps_cells_without_loss_bit_for_bit(name: str) -> None:
    xp = _xp(name)
    rng = np.random.default_rng(4)
    cover = rng.integers(0, 2, N_CELLS)
    params = InfiltrationParams.from_classes(cover, {0: (1.7e-5, 1.7e-6, 1.1e-3, 0.03), 1: (1.7e-5, 1.7e-6, 1.1e-3, 0.0)})
    soil = SoilInfiltration(params, xp.array(np.full(N_CELLS, 50.0, np.float32)), xp)
    assert soil._fused
    h = rng.uniform(0.0, 0.05, N_CELLS).astype(np.float32)
    h[::7] = 0.0
    hu, hv = rng.normal(0, 0.1, N_CELLS).astype(np.float32), rng.normal(0, 0.1, N_CELLS).astype(np.float32)
    h2, hu2, hv2, _ = soil.apply(xp.array(h), xp.array(hu), xp.array(hv), 1.0)
    keep = (cover == 1) | (h == 0.0)
    for new, old in ((h2, h), (hu2, hu), (hv2, hv)):
        assert np.array_equal(_host(new)[keep].astype(np.float32).view(np.uint32), old[keep].view(np.uint32))


# ---------------------------------------------------------------------------- drain network
CELLS = 3000


def _drain_spec(rng: np.random.Generator, bed: np.ndarray) -> DrainNetworkSpec:
    """A mixed network: all three link codes, two outfalls (free with flap gate, tailwater
    without), shared cells (several inlets and return nodes on one cell), a node with two
    inlets, sealed nodes, capacity caps and minor losses, small nodes that surcharge."""
    n = 120
    parent = np.maximum((np.arange(n) - 2) // 2, 0)
    parent[1] = 0
    is_out = np.zeros(n, bool)
    is_out[[0, 1]] = True
    links_from = np.arange(2, n)
    links_to = np.where(np.arange(2, n) % 2 == 0, parent[2:], np.where(parent[2:] == 0, 1, parent[2:]))
    m = links_from.size
    cells = rng.choice(CELLS, n, replace=False)
    cells[10:14] = cells[9]                       # five nodes on one cell
    cells[20] = -1                                # sealed nodes
    cells[21] = -1
    depth = np.zeros(n)
    for i in range(2, n):
        depth[i] = depth[parent[i]] + 1
    inv = bed[np.maximum(cells, 0)] - 1.5 - 0.02 * (depth.max() - depth)
    inv[[20, 21]] = inv[[20, 21]] - 0.5
    code = np.array([1, 2, 3])[np.arange(m) % 3]
    capacity = np.where(np.arange(m) % 5 == 0, 0.08, 1.0e3)
    inlet_node = np.concatenate([np.flatnonzero(~is_out & (cells >= 0)), [30]])
    inlet_cell = np.concatenate([cells[inlet_node[:-1]], [cells[31]]])   # node 30 also drains node 31's cell
    return DrainNetworkSpec(
        node_invert_m=inv, node_rim_m=np.where(cells >= 0, bed[np.maximum(cells, 0)], inv + 1.0),
        node_storage_area_m2=rng.uniform(0.5, 3.0, n), node_cell=cells, node_is_outfall=is_out,
        link_from=links_from, link_to=links_to, link_length_m=rng.uniform(10.0, 40.0, m),
        link_manning_n=np.full(m, 0.015), link_geometry_code=code, link_diameter_m=rng.uniform(0.3, 0.6, m),
        link_rect_width_m=rng.uniform(0.4, 1.0, m), link_rect_height_m=rng.uniform(0.3, 0.8, m),
        link_capacity_m3ps=capacity, link_minor_loss=np.where(np.arange(m) % 4 == 0, 0.5, 0.0),
        inlet_node=inlet_node, inlet_cell=inlet_cell, inlet_orifice_area_m2=rng.uniform(0.05, 0.2, inlet_node.size),
        outfall_head_m={1: float(inv[1] + 0.6)}, outfall_flap_gate=[True, False],
        initial_node_depth_m=rng.uniform(0.0, 2.5, n))


def _drain_runs(name: str, head_fn: bool):
    xp = _xp(name)
    rng = np.random.default_rng(5)
    bed = rng.uniform(10.0, 11.0, CELLS)
    spec = _drain_spec(rng, bed)
    if head_fn:
        base = float(spec.node_invert_m[1])
        spec = dataclasses.replace(spec, outfall_head_fn=lambda t: [np.nan, base + 0.4 + 0.3 * np.sin(t / 20.0)])
    area = rng.uniform(30.0, 80.0, CELLS).astype(np.float32)
    bed32 = bed.astype(np.float32)
    nets = {"fused": DrainNetwork(spec, xp.array(area), xp.array(bed32), xp),
            "ref": DrainNetwork(dataclasses.replace(spec, fused_kernels=False), xp.array(area), xp.array(bed32), xp),
            "numpy": DrainNetwork(spec, area, bed32, np)}
    assert nets["fused"].fused and not nets["ref"].fused
    h0 = rng.uniform(0.0, 0.4, CELLS).astype(np.float32)
    h0[rng.random(CELLS) < 0.2] = 0.0
    hu0 = rng.normal(0.0, 0.05, CELLS).astype(np.float32)
    hv0 = rng.normal(0.0, 0.05, CELLS).astype(np.float32)
    states = {k: ([h0, hu0, hv0] if k == "numpy" else [xp.array(h0), xp.array(hu0), xp.array(hv0)]) for k in nets}
    ledger = {k: np.zeros(3) for k in nets}
    initial = float((h0.astype(np.float64) * area).sum() + nets["numpy"].initial_storage_m3)
    sub = min(0.5, nets["numpy"].stable_dt())
    t = 0.0
    for step in range(80):
        n_sub = 1 + step % 4
        for key, net in nets.items():
            h, hu, hv, dv = net.advance(*states[key], t, sub, n_sub)
            states[key] = [h, hu, hv]
            ledger[key] += [float(dv["capture_m3"]), float(dv["return_m3"]), float(dv["outfall_m3"])]
        t += sub * n_sub
    return nets, states, ledger, area, (h0, hu0, hv0), initial


@pytest.mark.parametrize("head_fn", [False, True])
@pytest.mark.parametrize("name", BACKENDS)
def test_fused_drain_network_matches_reference(name: str, head_fn: bool) -> None:
    nets, states, ledger, area, _, initial = _drain_runs(name, head_fn)
    f = nets["fused"]
    assert ledger["fused"][0] > 0 and ledger["fused"][1] > 0       # capture and return (surcharge, backflow)
    for key in ("ref", "numpy"):
        r = nets[key]
        for a, b, what in zip(states["fused"], states[key], ("h", "hu", "hv"), strict=True):
            _close(a, b, 2.0e-5, f"{key} {what}")
        _close(f.node_volume_m3, r.node_volume_m3, 2.0e-5, f"{key} node volume")
        _close(f.link_flow_m3ps, r.link_flow_m3ps, 2.0e-5, f"{key} link flow")
        _close(f.node_overflow_m3, r.node_overflow_m3, 2.0e-5, f"{key} overflow")
        _close(f.outfall_volume_m3, r.outfall_volume_m3, 2.0e-5, f"{key} outfall volume")
        np.testing.assert_allclose(ledger["fused"], ledger[key], rtol=2.0e-5, atol=1.0e-6 * ledger[key].max())
    # mass: surface + nodes + outfall volume conserved to float32 round-off
    for key, net in nets.items():
        total = (_host(states[key][0]) * area).sum() + _host(net.node_volume_m3).sum() + _host(net.outfall_volume_m3).sum()
        assert abs(total - initial) <= 2.0e-6 * total, key


@pytest.mark.parametrize("name", BACKENDS)
def test_fused_drain_network_is_reproducible_and_leaves_other_cells_unchanged(name: str) -> None:
    a = _drain_runs(name, False)
    b = _drain_runs(name, False)
    for x, y in zip(a[1]["fused"], b[1]["fused"], strict=True):                # no atomics: bit-identical
        assert np.array_equal(_host(x), _host(y))
    assert np.array_equal(_host(a[0]["fused"].node_volume_m3), _host(b[0]["fused"].node_volume_m3))
    touched = _host(a[0]["fused"]._cells).astype(np.int64)
    other = np.setdiff1d(np.arange(CELLS), touched)
    for new, old in zip(a[1]["fused"], a[4], strict=True):
        assert np.array_equal(_host(new)[other].astype(np.float32).view(np.uint32), old[other].view(np.uint32))
