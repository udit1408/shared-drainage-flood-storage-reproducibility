"""Second-order (MUSCL + Heun) 2D option: well balance, mass, and accuracy gain on a dam break."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    stable_triangular_timestep_s,
    step_triangular_surface,
    triangular_topology_to_backend,
)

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


def _host(x, name):
    if name == "cupy":
        import cupy as cp

        return cp.asnumpy(x)
    return np.array(x)


def _strip_mesh(length_m: float, width_m: float, nx: int, ny: int, jitter: float = 0.0, seed: int = 0):
    xs = np.linspace(0.0, length_m, nx + 1)
    ys = np.linspace(0.0, width_m, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    if jitter:
        rng = np.random.default_rng(seed)
        inner = (X.ravel() > 0) & (X.ravel() < length_m) & (Y.ravel() > 0) & (Y.ravel() < width_m)
        dx = length_m / nx
        nodes[inner] += rng.uniform(-jitter, jitter, (inner.sum(), 2)) * dx
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    tris = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            tris += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return nodes, np.array(tris)


def _run(backend_name, nodes, tris, bed, h0, order, t_end, cfl=0.45, manning=0.0):
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=manning,
                                             boundary_mode="closed")
    topo = triangular_topology_to_backend(replace(host, spatial_order=order), backend)
    n = len(bed)
    state = TriangularSurfaceState(h_m=xp.array(h0.astype(np.float32)), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                   hv_m2ps=xp.zeros((n,), dtype=xp.float32))
    forcing = TriangularSurfaceForcing(min_depth_m=1e-5)
    t = 0.0
    while t < t_end - 1e-9:
        dt = min(stable_triangular_timestep_s(topo, state, cfl=cfl), t_end - t)
        state, _ = step_triangular_surface(state, topo, forcing, dt)
        t += dt
    area = np.asarray(host.cell_area_m2, dtype=np.float64)
    return _host(state.h_m, backend_name), _host(state.hu_m2ps, backend_name), area


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_lake_at_rest_with_emergent_bumps(backend_name: str) -> None:
    nodes, tris = _strip_mesh(40.0, 20.0, 20, 10, jitter=0.25)
    c = nodes[tris].mean(axis=1)
    bed = (0.6 * np.exp(-((c[:, 0] - 20) ** 2 + (c[:, 1] - 10) ** 2) / 20.0)
           + 0.2 * np.sin(c[:, 0] / 3.0)).astype(np.float32)
    level = 0.5
    h0 = np.maximum(level - bed, 0.0)
    h, hu, _ = _run(backend_name, nodes, tris, bed, h0, order=2, t_end=20.0)
    wet = h0 > 0
    assert np.max(np.abs((h + bed)[wet] - level)) < 1e-4
    assert np.max(np.abs(hu)) < 1e-4


def _stoker(x, t, hl, hr, x0):
    cl, cr = np.sqrt(G * hl), np.sqrt(G * hr)

    def f(cm):  # velocity behind the rarefaction minus velocity behind the shock
        hm = cm * cm / G
        s = np.sqrt(G * hm * (hm + hr) / (2.0 * hr))
        return 2.0 * (cl - cm) - (hm - hr) * s / hm

    lo, hi = cr, cl
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    cm = 0.5 * (lo + hi)
    hm = cm * cm / G
    s = np.sqrt(G * hm * (hm + hr) / (2.0 * hr))
    xi = (x - x0) / t
    h = np.where(xi < -cl, hl, 0.0)
    fan = (xi >= -cl) & (xi < 2 * cl - 3 * cm)
    h = np.where(fan, (2 * cl - xi) ** 2 / (9 * G), h)
    h = np.where((xi >= 2 * cl - 3 * cm) & (xi < s), hm, h)
    h = np.where(xi >= s, hr, h)
    return h


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_dam_break_second_order_is_more_accurate_and_conservative(backend_name: str) -> None:
    nodes, tris = _strip_mesh(200.0, 4.0, 200, 4)
    c = nodes[tris].mean(axis=1)
    bed = np.zeros(len(tris), np.float32)
    h0 = np.where(c[:, 0] < 100.0, 1.0, 0.1)
    t_end = 10.0
    exact = _stoker(c[:, 0], t_end, 1.0, 0.1, 100.0)
    errors = {}
    for order in (1, 2):
        h, _, area = _run(backend_name, nodes, tris, bed, h0, order=order, t_end=t_end)
        assert abs(np.sum(h * area) - np.sum(h0 * area)) / np.sum(h0 * area) < 1e-5
        errors[order] = float(np.sum(np.abs(h - exact) * area) / np.sum(area))
    assert errors[2] < 0.8 * errors[1], errors


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_second_order_wetting_front_stays_positive(backend_name: str) -> None:
    nodes, tris = _strip_mesh(100.0, 4.0, 100, 4)
    c = nodes[tris].mean(axis=1)
    bed = (0.002 * c[:, 0]).astype(np.float32)  # dry, sloping bed downstream
    h0 = np.where(c[:, 0] < 30.0, 1.0, 0.0)
    h, _, area = _run(backend_name, nodes, tris, bed, h0, order=2, t_end=15.0, manning=0.03)
    assert np.all(h >= 0.0) and np.all(np.isfinite(h))
    assert abs(np.sum(h * area) - np.sum(h0 * area)) / np.sum(h0 * area) < 1e-5


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_thin_rain_sheet_drains_like_first_order(backend_name: str) -> None:
    """Rain on a gently sloping plane with an outflow edge: the second-order scheme must not pond
    the thin sheet (shallow blend), so stored volume stays close to first order."""
    from floodastra.core.triangular_backend import TriangularSurfaceForcing as F

    nodes, tris = _strip_mesh(200.0, 20.0, 40, 4, jitter=0.2, seed=4)
    c = nodes[tris].mean(axis=1)
    bed = (0.003 * (200.0 - c[:, 0])).astype(np.float32)           # 0.3 % slope towards x = 200
    backend = get_array_backend(BackendConfig(name=backend_name))
    xp = backend.xp
    stored = {}
    for order in (1, 2):
        host = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.05,
                                                 boundary_mode="outflow")
        topo = triangular_topology_to_backend(replace(host, spatial_order=order), backend)
        n = len(bed)
        state = TriangularSurfaceState(h_m=xp.zeros((n,), dtype=xp.float32), hu_m2ps=xp.zeros((n,), dtype=xp.float32),
                                       hv_m2ps=xp.zeros((n,), dtype=xp.float32))
        forcing = F(rainfall_rate_mps=30e-3 / 3600.0, min_depth_m=1e-5)   # 30 mm/h
        t = 0.0
        while t < 3600.0:
            dt = min(stable_triangular_timestep_s(topo, state, cfl=0.45), 2.0, 3600.0 - t)
            state, _ = step_triangular_surface(state, topo, forcing, dt)
            t += dt
        area = np.asarray(host.cell_area_m2, dtype=np.float64)
        stored[order] = float(np.sum(_host(state.h_m, backend_name) * area))
    assert stored[2] == pytest.approx(stored[1], rel=0.10), stored
