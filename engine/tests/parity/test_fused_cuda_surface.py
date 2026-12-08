"""Fused GPU surface advance (CUDA and Metal) vs its reference twin, across feature combinations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

BACKENDS = []
try:
    import cupy  # noqa: F401

    BACKENDS.append(("cupy", "FLOODASTRA_CUDA_FUSED"))
except ImportError:
    pass
try:
    import mlx.core as _mx

    if not getattr(_mx, "__floodastra_cupy_shim__", False):
        BACKENDS.append(("mlx", "FLOODASTRA_METAL_FUSED"))
except ImportError:
    pass
if not BACKENDS:
    pytest.skip("no GPU backend", allow_module_level=True)

from floodastra.core.backends import get_array_backend  # noqa: E402
from floodastra.core.config import BackendConfig  # noqa: E402
from floodastra.core.triangular_backend import (  # noqa: E402
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    _advance_triangular_swe,
    build_triangular_surface_topology,
    triangular_topology_to_backend,
)

pytestmark = pytest.mark.parity


def _grid_mesh(nx: int, ny: int, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return nodes, np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)


CASES = {
    "closed": dict(boundary_mode="closed"),
    "reflective": dict(boundary_mode="reflective"),
    "transmissive": dict(boundary_mode="transmissive"),
    "outflow": dict(boundary_mode="outflow"),
    "stage_scalar": dict(boundary_mode="dirichlet_stage", stage=1.2),
    "stage_per_edge": dict(boundary_mode="dirichlet_stage", stage="per_edge"),
    "stage_riemann": dict(boundary_mode="dirichlet_stage", stage="per_edge", mode="riemann"),
    "stage_zero": dict(boundary_mode="dirichlet_stage", stage=1.2, mode="zero"),
    "active_mask": dict(boundary_mode="closed", active=True),
    "porosity_open_fraction": dict(boundary_mode="closed", porosity=True),
    "barrier": dict(boundary_mode="transmissive", barrier=True),
    "roundoff": dict(boundary_mode="outflow", roundoff=True),
    "everything": dict(boundary_mode="dirichlet_stage", stage=0.9, active=True, porosity=True,
                       barrier=True, roundoff=True),
    # topology without cell_edges: CUDA two-pass edge form and atomic gradient pass
    "no_cell_edges": dict(boundary_mode="outflow", active=True, porosity=True, no_cell_edges=True),
}


@pytest.mark.parametrize("backend_name,flag", BACKENDS)
@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("bed_reconstruction", ["constant", "linear"])
def test_fused_surface_matches_reference(
    name: str, backend_name: str, flag: str, order: int, bed_reconstruction: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    opts = CASES[name]
    if opts.get("mode"):
        from floodastra.core import triangular_backend as tb

        monkeypatch.setattr(tb, "STAGE_BOUNDARY_VELOCITY", opts["mode"])
    rng = np.random.default_rng(7)
    nodes, tris = _grid_mesh(30, 20)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.002 * cx + rng.normal(0, 0.05, n)).astype(np.float32)
    kwargs = dict(boundary_mode=opts["boundary_mode"], manning_n=rng.uniform(0.02, 0.08, n))
    if opts.get("active"):
        kwargs["active_mask"] = (rng.random(n) > 0.1).astype(np.float32)
    if opts.get("porosity"):
        kwargs["storage_porosity"] = rng.uniform(0.4, 1.0, n)
        kwargs["derive_edge_open_fraction_from_storage"] = True
    topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, **kwargs)
    if opts.get("barrier"):
        crest = np.full(topo_host.edge_left_cell.shape[0], -1.0e3, np.float32)
        pick = rng.random(crest.shape[0]) < 0.05
        crest[pick] = 0.4
        topo_host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed,
                                                      edge_barrier_crest_m=crest, **kwargs)
    topo_host = replace(topo_host, spatial_order=order, bed_reconstruction=bed_reconstruction)
    if opts.get("no_cell_edges"):
        topo_host = replace(topo_host, cell_edges=None)
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp

    def host(x):  # noqa: ANN001, ANN202
        if backend_name == "cupy":
            return xp.asnumpy(xp.asarray(x))
        return np.array(x)

    topology = triangular_topology_to_backend(topo_host, backend)
    h0 = np.where(cx < cx.max() * 0.4, 1.0, 0.0) + rng.uniform(0, 0.05, n)
    state = TriangularSurfaceState(
        h_m=xp.array(h0.astype(np.float32)),
        hu_m2ps=xp.array(rng.normal(0, 0.2, n).astype(np.float32)),
        hv_m2ps=xp.array(rng.normal(0, 0.2, n).astype(np.float32)),
    )
    stage = opts.get("stage")
    if stage == "per_edge":
        stage = xp.array(rng.uniform(0.3, 1.5, topo_host.edge_left_cell.shape[0]).astype(np.float32))
    forcing = TriangularSurfaceForcing(boundary_stage_m=stage)
    roundoff = xp.array(rng.normal(0, 1e-8, n).astype(np.float32)) if opts.get("roundoff") else None

    def run():
        ro = None if roundoff is None else roundoff * 1.0
        out = _advance_triangular_swe(state, topology, forcing, 0.2, xp, depth_roundoff_m=ro)
        return [host(x).astype(np.float64) for x in out]

    monkeypatch.setenv(flag, "1")
    fused = run()
    monkeypatch.setenv(flag, "0")
    reference = run()
    labels = ["h", "hu", "hv", "boundary_net", "boundary_in", "boundary_out", "roundoff"]
    for label, a, b in zip(labels, fused, reference, strict=False):
        scale = max(1.0, float(np.max(np.abs(b))))
        # With nvcc --fmad=false all cases agree to rtol 1e-6 (verified 2026-10-22), i.e. the
        # logic is identical; FMA contraction alone moves float32 results by ~1e-5.
        assert np.allclose(a, b, rtol=1e-4, atol=5e-5 * scale), (label, float(np.max(np.abs(a - b))))


SOURCE_CASES = {
    "scalars": dict(rain=2e-5, infil=5e-6, evap=1e-7),
    "arrays": dict(rain="array", infil="array", evap=0.0),
    "porosity_active": dict(rain=3e-5, infil="array", evap=2e-7, porosity=True, active=True),
}


@pytest.mark.parametrize("backend_name,flag", BACKENDS)
@pytest.mark.parametrize("name", list(SOURCE_CASES))
@pytest.mark.parametrize("order", [1, 2])
def test_fused_full_step_with_sources_matches_reference(
    name: str, backend_name: str, flag: str, order: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from floodastra.core.triangular_backend import step_triangular_surface

    opts = SOURCE_CASES[name]
    rng = np.random.default_rng(11)
    nodes, tris = _grid_mesh(24, 16)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    kwargs = dict(boundary_mode="outflow", manning_n=0.04)
    if opts.get("porosity"):
        kwargs["storage_porosity"] = rng.uniform(0.5, 1.0, n)
    if opts.get("active"):
        kwargs["active_mask"] = (rng.random(n) > 0.1).astype(np.float32)
    topo_host = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=0.001 * cx, **kwargs),
                        spatial_order=order)
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    topology = triangular_topology_to_backend(topo_host, backend)

    def rate(v):
        return xp.array(rng.uniform(0, 4e-5, n).astype(np.float32)) if v == "array" else v

    forcing = TriangularSurfaceForcing(rainfall_rate_mps=rate(opts["rain"]),
                                       infiltration_capacity_mps=rate(opts["infil"]),
                                       evaporation_rate_mps=opts["evap"])
    h0 = (np.where(cx < 100, 0.6, 0.0) + rng.uniform(0, 0.02, n)).astype(np.float32)
    state = TriangularSurfaceState(h_m=xp.array(h0), hu_m2ps=xp.array(rng.normal(0, .1, n).astype(np.float32)),
                                   hv_m2ps=xp.array(rng.normal(0, .1, n).astype(np.float32)))

    def host(x):  # noqa: ANN001, ANN202
        return xp.asnumpy(xp.asarray(x)) if backend_name == "cupy" else np.array(x)

    def run():
        st, d = step_triangular_surface(state, topology, forcing, timestep_s=0.3)
        return [host(v).astype(np.float64) for v in (st.h_m, st.hu_m2ps, st.hv_m2ps, d.rainfall_input_m3,
                                                     d.infiltration_loss_m3, d.evaporation_loss_m3,
                                                     d.final_surface_volume_m3)]

    monkeypatch.setenv(flag, "1")
    fused = run()
    assert np.array_equal(host(state.h_m), h0)  # the input state is never modified in place
    monkeypatch.setenv(flag, "0")
    reference = run()
    for label, a, b in zip(["h", "hu", "hv", "rain", "infil", "evap", "final"], fused, reference, strict=True):
        scale = max(1.0, float(np.max(np.abs(b))))
        assert np.allclose(a, b, rtol=1e-4, atol=5e-5 * scale), (label, float(np.max(np.abs(a - b))))


@pytest.mark.parametrize("backend_name,flag", BACKENDS)
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_fused_bank_exchange_matches_reference(backend_name: str, flag: str, scheme: str,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytic"))
    import test_channel_surface_coupling as tc

    xp, system, surface, net, area, arr = tc._system(backend_name, channel_level=3.0, floodplain_depth=0.25)
    system.exchange_scheme = scheme
    rng = np.random.default_rng(2)
    h = rng.uniform(0.0, 0.6, int(surface.h_m.shape[0])).astype(np.float32)
    surface = type(surface)(h_m=xp.array(h), hu_m2ps=surface.hu_m2ps, hv_m2ps=surface.hv_m2ps)

    def host(x):  # noqa: ANN001, ANN202
        return xp.asnumpy(x) if backend_name == "cupy" else np.array(x)

    monkeypatch.setenv(flag, "1")
    fused = host(system.exchange_volumes(surface, net, 0.5)).astype(np.float64)
    monkeypatch.setenv(flag, "0")
    reference = host(system.exchange_volumes(surface, net, 0.5)).astype(np.float64)
    assert np.abs(fused).max() > 0
    assert np.allclose(fused, reference, rtol=1e-4, atol=1e-5 * max(1.0, np.abs(reference).max()))


@pytest.mark.parametrize("backend_name,flag", BACKENDS)
@pytest.mark.parametrize("name", list(SOURCE_CASES))
def test_fused_apply_sources_matches_reference(name: str, backend_name: str, flag: str) -> None:
    """The stand-alone fused source kernel (``apply_sources``) vs ``_apply_sources``."""
    from floodastra.core.triangular_backend import _apply_sources, triangular_surface_storage_area_m2

    if backend_name == "cupy":
        from floodastra.kernels import cuda_surface as fused
    else:
        from floodastra.kernels import metal_surface as fused
    opts = SOURCE_CASES[name]
    rng = np.random.default_rng(5)
    nodes, tris = _grid_mesh(24, 16)
    n = tris.shape[0]
    cx = nodes[tris].mean(axis=1)[:, 0]
    kwargs = dict(boundary_mode="outflow", manning_n=0.04)
    if opts.get("porosity"):
        kwargs["storage_porosity"] = rng.uniform(0.5, 1.0, n)
    if opts.get("active"):
        kwargs["active_mask"] = (rng.random(n) > 0.1).astype(np.float32)
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    topology = triangular_topology_to_backend(
        build_triangular_surface_topology(nodes, tris, bed_elevation_m=0.001 * cx, **kwargs), backend)

    def rate(v):
        return xp.array(rng.uniform(0, 4e-5, n).astype(np.float32)) if v == "array" else v

    forcing = TriangularSurfaceForcing(rainfall_rate_mps=rate(opts["rain"]),
                                       infiltration_capacity_mps=rate(opts["infil"]),
                                       evaporation_rate_mps=opts["evap"])
    h = xp.array((rng.uniform(0, 0.02, n) * (rng.random(n) > 0.3)).astype(np.float32))
    hu = xp.array(rng.normal(0, .01, n).astype(np.float32))
    hv = xp.array(rng.normal(0, .01, n).astype(np.float32))

    def host(x):  # noqa: ANN001, ANN202
        return (xp.asnumpy(xp.asarray(x)) if backend_name == "cupy" else np.array(x)).astype(np.float64)

    out = fused.apply_sources(h, hu, hv, topology, forcing, 30.0)
    ref = _apply_sources(h=h, hu=hu, hv=hv, topology=topology, forcing=forcing, timestep_s=30.0, xp=xp)
    ref = (*ref, xp.sum(ref[0] * triangular_surface_storage_area_m2(topology)))
    for label, a, b in zip(["h", "hu", "hv", "rain", "infil", "evap", "final"], out, ref, strict=True):
        a, b = host(a), host(b)
        scale = max(1.0, float(np.max(np.abs(b))))
        assert np.allclose(a, b, rtol=1e-4, atol=5e-5 * scale), (label, float(np.max(np.abs(a - b))))
