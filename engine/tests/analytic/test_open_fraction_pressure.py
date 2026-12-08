"""Blocked-face pressure with edge_open_fraction at spatial order 2 (R1.6.1).

The blocked-face traction subtracts each open face's share of the cell's own hydrostatic
pressure; the identity behind it (sum over a cell's faces of p n L = 0) needs one depth per
cell. R1.0-R1.6 used the second-order face states there, which cancelled the pressure gradient
in smooth water at order 2 whenever edge_open_fraction was set (even all 1.0). Checks on every
available backend: a tilted surface in a closed flat box accelerates at -g dEta/dx (open 1.0 =
no open fraction), at f times that with uniform open fraction f (the blocked-face model), the
same at order 1 and 2; a lake at rest over a bump with random open fractions stays at rest."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (TriangularSurfaceForcing, TriangularSurfaceState,
                                                build_triangular_surface_topology, step_triangular_surface,
                                                triangular_topology_to_backend)

BACKENDS = ["numpy"]
try:
    import mlx.core  # noqa: F401
    BACKENDS.append("mlx")
except Exception:  # pragma: no cover
    pass
try:
    import cupy  # noqa: F401
    BACKENDS.append("cupy")
except Exception:  # pragma: no cover
    pass

G = 9.80665


def _host(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


def _box(bumpy: bool):
    xs, ys = np.linspace(0, 400, 41), np.linspace(0, 80, 9)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    cen = nodes[tris].mean(axis=1)
    bed = (0.3 * np.exp(-((cen[:, 0] - 200) / 40) ** 2) if bumpy else np.zeros(len(cen))).astype(np.float32)
    return nodes, tris, cen, bed


def _accel(name, order, open_fraction, bumpy=False, slope=1e-3):
    be = get_array_backend(BackendConfig(name=name))
    xp = be.xp
    nodes, tris, cen, bed = _box(bumpy)
    kw = {}
    n_e = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.0).edge_count
    if open_fraction is not None:
        rng = np.random.default_rng(1)
        f = (rng.uniform(0.3, 1.0, n_e) if open_fraction == "rand" else np.full(n_e, open_fraction)).astype(np.float32)
        kw["edge_open_fraction"] = f
    topo = triangular_topology_to_backend(replace(build_triangular_surface_topology(
        nodes, tris, bed_elevation_m=bed, manning_n=0.0, boundary_mode="closed", **kw), spatial_order=order), be)
    h = np.maximum(1.0 + slope * (200.0 - cen[:, 0]) - bed, 0.0).astype(np.float32)
    z = np.zeros_like(h)
    s1, _ = step_triangular_surface(TriangularSurfaceState(xp.array(h), xp.array(z), xp.array(z)), topo,
                                    TriangularSurfaceForcing(), 0.05)
    u = _host(s1.hu_m2ps) / np.maximum(_host(s1.h_m), 1e-6)
    mid = (np.abs(cen[:, 0] - 200) > 60) & (np.abs(cen[:, 0] - 200) < 150)
    return float(np.median(u[mid] / 0.05)), float(np.abs(u).max())


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_open_fraction_keeps_the_pressure_gradient(name: str, order: int) -> None:
    theory = G * 1e-3
    a_none, _ = _accel(name, order, None)
    a_one, _ = _accel(name, order, 1.0)
    a_half, _ = _accel(name, order, 0.5)
    assert a_none == pytest.approx(theory, rel=1e-3)
    assert a_one == pytest.approx(a_none, rel=1e-4)            # open fraction 1 = no open fraction
    assert a_half == pytest.approx(0.5 * a_none, rel=1e-3)     # blocked-face model: force scales with f


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("order", [1, 2])
def test_lake_at_rest_with_random_open_fractions_over_a_bump(name: str, order: int) -> None:
    _, umax = _accel(name, order, "rand", bumpy=True, slope=0.0)
    assert umax < 1e-6
