"""Local time stepping (ADR-0014): fused MLX / CUDA stage kernels against the NumPy reference,
and the global-step kernels unchanged by the LTS build of the same sources."""

from __future__ import annotations

from dataclasses import replace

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
from floodastra.core.triangular_backend import (  # noqa: E402
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    triangular_topology_to_backend,
)
from floodastra.stepping import lts as lts_mod  # noqa: E402
from floodastra.stepping.lts import LocalTimeStepper, LtsOptions  # noqa: E402

pytestmark = pytest.mark.parity


def _graded(nx: int, ny: int, length: float = 600.0, width: float = 120.0, ratio: float = 20.0):
    s = np.linspace(-1.0, 1.0, nx + 1)
    w = 1.0 + (ratio - 1.0) * np.abs(s) ** 1.5
    x = np.concatenate([[0.0], np.cumsum(0.5 * (w[:-1] + w[1:]))])
    x = x / x[-1] * length
    y = np.linspace(0.0, width, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return nodes, np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)


CASES = {
    "outflow": dict(boundary_mode="outflow"),
    "closed_rain": dict(boundary_mode="closed", rain=True),
    "stage_riemann": dict(boundary_mode="dirichlet_stage", stage="per_edge", mode="riemann"),
    "active_mask": dict(boundary_mode="closed", active=True),
    "porosity_open_fraction": dict(boundary_mode="transmissive", porosity=True),
    "barrier": dict(boundary_mode="reflective", barrier=True),
    "everything": dict(boundary_mode="dirichlet_stage", stage=0.9, active=True, porosity=True, barrier=True,
                       rain=True, probe=True),
}


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _run(name: str, host, h0, hu0, hv0, opts, lts: dict, steps: int, dt: float | None = None):
    """Levels are set once from the initial state (the same on every backend); later re-levels
    could differ at threshold cells by float round-off of the local time step."""
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    topo = triangular_topology_to_backend(host, backend)
    state = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.array(hu0), hv_m2ps=xp.array(hv0))
    stage = opts.get("stage")
    if stage == "per_edge":
        stage = xp.array(np.linspace(0.3, 1.4, host.edge_left_cell.shape[0]).astype(np.float32))
    forcing = TriangularSurfaceForcing(boundary_stage_m=stage,
                                       rainfall_rate_mps=4e-5 if opts.get("rain") else 0.0)
    probe = xp.array(np.arange(0, host.edge_left_cell.shape[0], 5).astype(np.int32)) if opts.get("probe") else None
    stepper = LocalTimeStepper(topo, LtsOptions(relevel_every=10 ** 6, guard=False, patch_shrink=1.0, **lts))
    if name != "numpy":
        assert lts_mod._fused_module(xp, state, topo) is not None
    bnd, pv = 0.0, 0.0
    dt0 = stepper.stable_dt(state)
    dt = 0.9 * dt0 if dt is None else dt
    for _ in range(steps):
        state, d = stepper.step(state, forcing, dt, **({} if probe is None else {"probe_edges": probe}))
        bnd += float(_host(d.boundary_net_flux_m3, name))
        if probe is not None:
            pv = pv + _host(d.probe_edge_volume_m3, name).astype(np.float64)
    return ([_host(a, name) for a in (state.h_m, state.hu_m2ps, state.hv_m2ps)], bnd, pv,
            _host(stepper.plan.fast, name), dt)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bed_reconstruction", ["constant", "linear"])
def test_fused_lts_matches_the_numpy_reference(name: str, case: str, order: int,
                                               bed_reconstruction: str, monkeypatch: pytest.MonkeyPatch) -> None:
    opts = CASES[case]
    if opts.get("mode"):
        from floodastra.core import triangular_backend as tb

        monkeypatch.setattr(tb, "STAGE_BOUNDARY_VELOCITY", opts["mode"])
    rng = np.random.default_rng(11)
    nodes, tris = _graded(60, 8)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.001 * cx + rng.normal(0, 0.03, n)).astype(np.float32)
    kw = dict(bed_elevation_m=bed, manning_n=rng.uniform(0.02, 0.06, n), boundary_mode=opts["boundary_mode"])
    if opts.get("active"):
        kw["active_mask"] = (rng.random(n) > 0.08).astype(np.float32)
    if opts.get("porosity"):
        kw["storage_porosity"] = rng.uniform(0.3, 1.0, n)
        kw["derive_edge_open_fraction_from_storage"] = True
    if opts.get("barrier"):
        crest = np.full(3 * n, -1.0e3, np.float32)
        host0 = build_triangular_surface_topology(nodes, tris, **kw)
        crest = np.full(host0.edge_left_cell.shape[0], -1.0e3, np.float32)
        crest[rng.random(crest.shape[0]) < 0.05] = 0.5
        kw["edge_barrier_crest_m"] = crest
    host = replace(build_triangular_surface_topology(nodes, tris, **kw), spatial_order=order,
                   bed_reconstruction=bed_reconstruction)
    h0 = (np.where(cx < 220, 1.2, 0.0) + np.where(rng.random(n) < 0.5, rng.uniform(0.15, 0.3, n), 0.0)).astype(np.float32)
    hu0 = np.where(h0 > 0.05, rng.normal(0, 0.1, n), 0.0).astype(np.float32)
    hv0 = np.where(h0 > 0.05, rng.normal(0, 0.1, n), 0.0).astype(np.float32)
    for lts in (dict(ratio=2), dict(ratio=4), dict(levels=4)):
        ref, bref, pref, fref, dt = _run("numpy", host, h0, hu0, hv0, opts, lts, 30)
        out, bout, pout, fout, _ = _run(name, host, h0, hu0, hv0, opts, lts, 30, dt=dt)
        assert 0 < fref.sum() < n
        np.testing.assert_array_equal(fref, fout)        # same levels
        for a, b in zip(ref, out, strict=True):
            scale = max(float(np.abs(a).max()), 1e-6)
            assert float(np.abs(a - b).max()) / scale <= 4e-5   # float32 round-off; the stage-ghost guard is evaluated in float32 on both paths
        assert bout == pytest.approx(bref, rel=1e-4, abs=1e-3)
        if opts.get("probe"):
            assert float(np.abs(pout - pref).max()) <= 1e-4 * max(float(np.abs(pref).max()), 1.0)


@pytest.mark.parametrize("name", BACKENDS)
def test_lts_ratio_one_matches_the_global_fused_step(name: str) -> None:
    """With ratio 1 the LTS kernels (FA_LTS build) give the global Heun step: checks that the
    LTS build of the edge sources computes the same fluxes as the R1.5 build."""
    from floodastra.core.triangular_backend import step_triangular_surface

    rng = np.random.default_rng(5)
    nodes, tris = _graded(40, 6)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    host = replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=(0.001 * cx).astype(np.float32), manning_n=0.03, boundary_mode="outflow",
        storage_porosity=rng.uniform(0.5, 1.0, n), derive_edge_open_fraction_from_storage=True), spatial_order=2)
    backend = get_array_backend(BackendConfig(name=name))
    xp = backend.xp
    topo = triangular_topology_to_backend(host, backend)
    h0 = np.where(cx < 200, 1.0, 0.01).astype(np.float32)
    s0 = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    f = TriangularSurfaceForcing()
    stepper = LocalTimeStepper(topo, LtsOptions(ratio=1, compensated=False, guard=False))
    a, b = s0, s0
    for _ in range(30):
        a, _ = step_triangular_surface(a, topo, f, 0.05)
        b, _ = stepper.step(b, f, 0.05)
    for x, y in ((a.h_m, b.h_m), (a.hu_m2ps, b.hu_m2ps), (a.hv_m2ps, b.hv_m2ps)):
        x, y = _host(x, name), _host(y, name)
        assert float(np.abs(x - y).max()) <= 2e-6 * max(float(np.abs(x).max()), 1e-3)
