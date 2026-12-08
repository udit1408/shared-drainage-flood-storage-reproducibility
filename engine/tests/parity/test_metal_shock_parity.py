"""Native Metal shock sensor against the MLX array reference (cell_shear_weights).

Predeclared development ceiling was 2 ULP; measured result is bitwise, so the tests now require 0 ULP.
The stride-9 pack must equal the reference concatenate bit for bit, at every call inside real steps.
"""
from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if getattr(mx, "__floodastra_cupy_shim__", False):
    pytest.skip("MLX shim, no Metal", allow_module_level=True)

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.shock_sensor import cell_neighbors, cell_shear_weights
from floodastra.core.triangular_backend import (TriangularSurfaceState, build_triangular_surface_topology,
                                                triangular_topology_to_backend)
from floodastra.kernels import metal_shock

MAX_ULP = 0


def _fixture(seed=18, nx=17, ny=9, fast_flow=False):
    x, y = np.meshgrid(np.arange(nx) * 5., np.arange(ny) * 5.)
    nodes = np.column_stack([x.ravel(), y.ravel()])
    ids = np.arange(len(nodes)).reshape(ny, nx)
    a, b, c, d = [v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])]
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    rng = np.random.default_rng(seed)
    bed = rng.uniform(0, 2, len(tris)).astype(np.float32)
    active = (rng.random(len(tris)) > .05).astype(np.float32)
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, active_mask=active)
    h = rng.uniform(0, 10, len(tris)).astype(np.float32)
    h[::9] = 0.
    h[1::13] = 2e-6                                           # straddle the dry threshold
    h[2::17] = 1e-5                                           # exactly at min_depth (strict '>' test)
    vel = 8. if fast_flow else 3.                             # include supercritical cells
    hu = (h * rng.normal(0, vel, len(h))).astype(np.float32)
    hv = (h * rng.normal(0, vel, len(h))).astype(np.float32)
    return topo, h, hu, hv


def _reference(st, gt, monkeypatch):
    """MLX array reference, with the native dispatch switched off."""
    monkeypatch.setenv("FLOODASTRA_METAL_SHOCK", "0")
    out = np.asarray(cell_shear_weights(st, gt, 1e-5, mx))
    monkeypatch.delenv("FLOODASTRA_METAL_SHOCK")
    return out


def _ulp(a, b):
    ia = np.asarray(a, np.float32).view(np.int32).astype(np.int64)
    ib = np.asarray(b, np.float32).view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


def _pair(with_cell_edges, active_on, **kw):
    topo, h, hu, hv = _fixture(**kw)
    if not with_cell_edges:
        topo = replace(topo, cell_edges=None)
    if not active_on:
        topo = replace(topo, active_mask=None)
    backend = get_array_backend(BackendConfig(name="mlx"))
    gt = triangular_topology_to_backend(topo, backend)
    st = TriangularSurfaceState(*(mx.array(v) for v in (h, hu, hv)))
    return gt, st


CASES = [(ce, act, kw) for ce in (False, True) for act in (True, False)
         for kw in ({}, {"seed": 7, "nx": 41, "ny": 23, "fast_flow": True})]


@pytest.mark.parametrize("with_cell_edges,active_on,kw", CASES)
def test_native_weights_within_ulp_of_reference(with_cell_edges, active_on, kw, monkeypatch):
    gt, st = _pair(with_cell_edges, active_on, **kw)
    ref = _reference(st, gt, monkeypatch)
    nb = cell_neighbors(gt, mx)
    got = np.asarray(metal_shock.weights(st, gt, nb, 1e-5, 9.80665))
    ulp = _ulp(got, ref)
    print(f"cells={ulp.size} bitwise={int((ulp == 0).sum())} max_ulp={int(ulp.max())}")
    assert np.all(np.isfinite(got)) and got.min() >= 0. and got.max() <= 1.
    assert ulp.max() <= MAX_ULP


def test_pack_equals_reference_concatenate(monkeypatch):
    gt, st = _pair(True, True)
    n = gt.cell_count
    grad = mx.array(np.random.default_rng(3).normal(size=8 * n).astype(np.float32))
    packed = np.asarray(metal_shock.into_grad(st, gt, grad, 1e-5, 9.80665)).reshape(n, 9)
    ref = _reference(st, gt, monkeypatch)
    expect = np.concatenate([np.asarray(grad).reshape(n, 8), ref[:, None]], axis=1)
    np.testing.assert_array_equal(packed.view(np.int32), expect.view(np.int32))


@pytest.mark.parametrize("mode", ["global_cell_edges", "global_edge_grad", "lts"])
def test_every_pack_call_bitwise_inside_real_steps(mode, monkeypatch):
    """Instrument into_grad: at every call (both Heun stages, every LTS sub-step) the packed buffer
    must equal the reference concatenate bit for bit. Inputs are the actual evolving states."""
    from floodastra.core.triangular_backend import TriangularSurfaceForcing, step_triangular_surface
    from floodastra.stepping.lts import LocalTimeStepper, LtsOptions
    topo, h, hu, hv = _fixture(seed=11, nx=25, ny=13, fast_flow=True)
    topo = replace(topo, spatial_order=2)
    if mode == "global_edge_grad":
        topo = replace(topo, cell_edges=None)
    gt = triangular_topology_to_backend(topo, get_array_backend(BackendConfig(name="mlx")))
    st = TriangularSurfaceState(*(mx.array(v) for v in (h, hu, hv)))
    original = metal_shock.into_grad
    calls = {"n": 0, "mismatch": 0}

    def checked(state, topology, grad, md, g, math=None):
        out = original(state, topology, grad, md, g, math)
        monkeypatch.setenv("FLOODASTRA_METAL_SHOCK", "0")
        ref = np.asarray(cell_shear_weights(state, topology, md, mx, g))
        monkeypatch.delenv("FLOODASTRA_METAL_SHOCK")
        n = topology.cell_count
        expect = np.concatenate([np.asarray(grad).reshape(n, 8), ref[:, None]], axis=1)
        calls["n"] += 1
        calls["mismatch"] += int(not np.array_equal(np.asarray(out).reshape(n, 9).view(np.int32), expect.view(np.int32)))
        return out

    monkeypatch.setattr(metal_shock, "into_grad", checked)
    stepper = LocalTimeStepper(gt, LtsOptions(levels=2, ratio=4)) if mode == "lts" else None
    for _ in range(30):
        if stepper is None:
            st, _ = step_triangular_surface(st, gt, TriangularSurfaceForcing(), .002)
        else:
            st, _ = stepper.step(st, TriangularSurfaceForcing(), .002)
        mx.eval(st.h_m, st.hu_m2ps, st.hv_m2ps)
    print(f"{mode}: pack calls={calls['n']} mismatches={calls['mismatch']}")
    assert calls["n"] >= 30 and calls["mismatch"] == 0


def test_fast_math_variant_reported_not_asserted(monkeypatch):
    """Diagnostic: the variant without the contraction pragma (the earlier draft reached 15 ULP)."""
    gt, st = _pair(True, True, seed=7, nx=41, ny=23, fast_flow=True)
    ref = _reference(st, gt, monkeypatch)
    got = np.asarray(metal_shock.weights(st, gt, cell_neighbors(gt, mx), 1e-5, 9.80665, math="fast"))
    ulp = _ulp(got, ref)
    print(f"no-pragma variant: bitwise={int((ulp == 0).sum())}/{ulp.size} max_ulp={int(ulp.max())}")


def test_dispatch_routes_mlx_to_native_and_switch_restores_reference(monkeypatch):
    gt, st = _pair(True, True)
    native = np.asarray(cell_shear_weights(st, gt, 1e-5, mx))
    ref = _reference(st, gt, monkeypatch)
    np.testing.assert_array_equal(native.view(np.int32), ref.view(np.int32))


def test_invalid_math_mode_fails_closed():
    gt, st = _pair(True, True)
    with pytest.raises(ValueError):
        metal_shock.weights(st, gt, cell_neighbors(gt, mx), 1e-5, 9.80665, math="fsat")
