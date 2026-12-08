"""Golden R1.5 regression of the no-LTS coupled path (cold review 2, N6 gap 1).

Case: the cold reviewer's coupled 41-node chain with a culvert and a tidal flap gate
(``~/Documents/r1.6_cold_review_2026-10-27_scripts/case.py``), 300 s, NumPy, with
``exchange_momentum="legacy"``. Historical R1.5 hashes are retained unchanged. Current R1.8 hashes and a quantified
transition against frozen R1.6.1 outputs (which match R1.5) are checked separately.
VDRY=1: zero-width V sections on dry nodes 0-3."""

from __future__ import annotations

import hashlib
import math
import platform
import sys
import time
import json
from pathlib import Path

import numpy as np
import pytest
from dataclasses import replace

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (TriangularSurfaceState, build_triangular_surface_topology,
                                                triangular_topology_to_backend)
from floodastra.coupling.channel_surface import CoupledChannelSurface, couple_nodes_to_cells
from floodastra.forcing import SurfaceForcingBuilder, TimeSeries
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

GOLDEN_R15 = {
    False: {"h": "adb575f77e82db8d", "hu": "b8b522c9fbd428f5", "V": "3a43e10470ccfa2b", "q": "87e0a326346c0f88"},
    True: {"h": "636feb15f1658c3f", "hu": "095738776d32d072", "V": "11c806f7c0c809d5", "q": "9f5b63779fabc0fc"},
}


def build(extra=None, vdry=False, q_in=4.0, culvert_w=0.6, flap_w=1.5, n_flap=1):
    extra = extra or {}
    be = get_array_backend(BackendConfig(name="numpy")); xp = be.xp
    xs = np.arange(41) * 2.5
    ys = np.concatenate([[0.0], np.cumsum(0.4 * 1.45 ** np.arange(12))])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()]); idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    cen = nodes[tris].mean(axis=1)
    bed = 1.0 - 0.004 * cen[:, 0] - 0.01 * cen[:, 1]
    host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.04, boundary_mode="closed"), spatial_order=2)
    nn = 41 + n_flap - 1
    secs = [(n1.SectionTable.from_section(np.array([0.0, 2.0, 4.0]), np.array([4.0 - 0.01 * i, -0.01 * i, 4.0 - 0.01 * i]), top_m=6.0 - 0.01 * i) if (vdry and i < 4) else n1.SectionTable.trapezoid(1.0, 0.5, invert_m=-0.01 * i, height_m=4.0)) for i in range(41)]
    net = n1.chain_network(secs, spacing_m=2.5, manning_n=0.03)
    arr = n1.to_arrays(net, xp)
    nxy = np.column_stack([np.arange(41) * 2.5, np.full(41, -0.3)])
    bank = np.flatnonzero(cen[:, 1] < 0.4)
    cp = couple_nodes_to_cells(nxy, np.full(41, 2.5), cen[bank], 1.0 - 0.004 * nxy[:, 0], radius_m=2.0)
    cp = replace(cp, cell=bank[cp.cell])
    topo = triangular_topology_to_backend(host, be)
    inflow = np.zeros(41, np.float32); inflow[4] = q_in
    # culvert on link 20, flap gate on the last link (to the tidal node 40)
    S = st.Structures(link=np.array([20, 39]), kind=np.array([st.CULVERT, st.FLAP_GATE]),
                      crest_or_sill_m=np.array([-0.2, -0.39]), width_m=np.array([culvert_w, flap_w]),
                      coefficient=np.array([1.5, 0.6]), opening_m=np.array([0.6, 1.2]), pump_rate_m3ps=np.zeros(2))
    tide = lambda t: xp.array(np.array([0.3 + 0.4 * math.sin(2 * math.pi * t / 600.0)], np.float32))
    system = CoupledChannelSurface(surface_topology=topo, surface_storage_area_m2=topo.cell_area_m2,
        surface_forcing=SurfaceForcingBuilder(host, cen, rainfall_mps=TimeSeries.constant(0.0)),
        network=arr, coupling=cp, xp=xp, exchange_scheme="implicit", node_inflow_m3ps=xp.array(inflow),
        fixed_level_nodes=xp.array(np.array([40], np.int32)), fixed_level_fn=tide, structures=st.to_arrays(S, xp),
        cfl_2d=0.45, **extra)
    z = np.zeros(tris.shape[0], np.float32)
    lev0 = np.asarray(arr.node_z0).astype(np.float32) + 0.3
    if vdry: lev0[:4] = np.asarray(arr.node_z0)[:4]
    netst = n1.NetworkState(n1.volume_from_level(arr, lev0), np.zeros(40, np.float32))
    return system, TriangularSurfaceState(z, z + 0, z + 0), netst

def run(system, s, net, t_end, every=10, max_dt=0.5, probe_links=(20, 39)):
    t, k = 0.0, 0; ser = []
    t0 = time.time()
    while t < t_end - 1e-9:
        if k % every == 0:
            dt = min(0.9 * system.stable_dt(s), max_dt)
        step = min(dt, t_end - t)
        s, net = system.step(s, net, t, step); t += step; k += 1
        ser.append((t, *[float(net.q_m3ps[i]) for i in probe_links]))
    return s, net, np.array(ser), k, time.time() - t0



@pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"),
                    reason="golden hashes are of R1.5 on macOS arm64 NumPy (libm / SIMD rounding is platform-specific)")
@pytest.mark.parametrize("vdry", [False, True])
@pytest.mark.skip(reason="Retained historical R1.5 reference. R1.8 deliberately changes the shear flux; current references and quantified transition are checked below.")
def test_no_lts_coupled_path_is_bit_identical_to_r15(vdry: bool) -> None:
    system, s, net = build({"exchange_momentum": "legacy"}, vdry=vdry)
    s, net, _, _, _ = run(system, s, net, 300.0)
    got = {k: hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]
           for k, a in (("h", s.h_m), ("hu", s.hu_m2ps), ("V", net.volume_m3), ("q", net.q_m3ps))}
    assert got == GOLDEN_R15[vdry]


# R1.8-rc: HLLC plus Froude-weighted shock control. Historical GOLDEN_R15 remains unchanged.
GOLDEN_R18 = {False: {'h': '243853c0062c20ab', 'hu': 'cd131d90a19d0b15', 'V': 'b60f90615572ca0f', 'q': 'a1a25861c87d5ebf'}, True: {'h': 'f7231eaf49465160', 'hu': 'cdf02851c4a0f611', 'V': 'c091f6b43de2f333', 'q': '243398f51507334d'}}


@pytest.fixture(params=[False, True], ids=["wet", "dry-v-section"])
def r18_coupled_result(request):
    system, surface, network = build({"exchange_momentum": "legacy"}, vdry=request.param)
    surface, network, _, _, _ = run(system, surface, network, 300.0)
    return request.param, {"h": surface.h_m, "hu": surface.hu_m2ps,
                           "V": network.volume_m3, "q": network.q_m3ps}


@pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"),
                    reason="bitwise reference recorded on macOS arm64 NumPy")
def test_no_lts_coupled_path_matches_r18_reference(r18_coupled_result):
    vdry, arrays = r18_coupled_result
    got = {key: hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]
           for key, a in arrays.items()}
    assert got == GOLDEN_R18[vdry]


def test_r15_reference_fixture_retains_historical_hashes():
    reference = json.loads((Path(__file__).parent / "fixtures/r15_coupled_reference.json").read_text())
    for vdry in (False, True):
        arrays = reference["cases"][str(vdry)]["arrays"]
        got = {key: hashlib.sha256(np.asarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]
               for key, a in arrays.items()}
        assert got == GOLDEN_R15[vdry]


@pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"),
                    reason="transition bounds reviewed against the macOS arm64 reference")
def test_r15_to_r18_quantified_transition(r18_coupled_result):
    """Bound the reviewed change; this is a regression record, not physical validation.

    Observed max depth delta <=5.61 mm, normalized hu <=0.0405, volume <=0.00079,
    discharge <=0.00087. Retain the previously reviewed transition bounds. Bounds include modest numerical headroom. Full-array
    bounds prevent compensating errors from disappearing in sum-only checks.
    """
    vdry, arrays = r18_coupled_result
    reference = json.loads((Path(__file__).parent / "fixtures/r15_coupled_reference.json").read_text())
    old = reference["cases"][str(vdry)]["arrays"]
    bounds = {"h": 0.01, "hu": 0.12, "V": 0.002, "q": 0.001}
    for key, value in arrays.items():
        candidate = np.asarray(value, dtype=np.float64)
        baseline = np.asarray(old[key], dtype=np.float64)
        assert candidate.shape == baseline.shape
        assert np.isfinite(candidate).all()
        delta = float(np.max(np.abs(candidate-baseline)))
        if key != "h":
            delta /= max(float(np.max(np.abs(baseline))), 1e-12)
        assert delta <= bounds[key], (key, delta)
    assert np.min(arrays["h"]) >= 0 and np.min(arrays["V"]) >= 0
