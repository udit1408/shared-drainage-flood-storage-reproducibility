"""Renumbering cells must not change the physics."""

from __future__ import annotations

import numpy as np

from floodastra.core.backends import get_array_backend
from floodastra.core.config import BackendConfig
from floodastra.core.triangular_backend import (
    TriangularSurfaceForcing,
    TriangularSurfaceState,
    build_triangular_surface_topology,
    step_triangular_surface,
    triangular_topology_to_backend,
)
from floodastra.mesh.reorder import morton_cell_order


def _grid(nx: int, ny: int, dx: float = 10.0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    nodes = np.column_stack([xs.ravel(), ys.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return nodes, np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])


def _run(nodes, tris, bed, h0, steps=40):
    backend = get_array_backend(BackendConfig(name="numpy"))
    topo = triangular_topology_to_backend(
        build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=0.03), backend)
    st = TriangularSurfaceState(h_m=h0.astype(np.float32), hu_m2ps=np.zeros(h0.shape, np.float32),
                                hv_m2ps=np.zeros(h0.shape, np.float32))
    for _ in range(steps):
        st, _ = step_triangular_surface(st, topo, TriangularSurfaceForcing(), timestep_s=0.05)
    return np.asarray(st.h_m, dtype=np.float64)


def test_morton_order_is_a_permutation_and_preserves_results() -> None:
    nodes, tris = _grid(30, 20)
    cx = nodes[tris].mean(axis=1)[:, 0]
    bed = (0.001 * cx).astype(np.float32)
    h0 = np.where(cx < 90.0, 1.0, 0.0)
    order = morton_cell_order(nodes, tris)
    assert np.array_equal(np.sort(order), np.arange(tris.shape[0]))
    base = _run(nodes, tris, bed, h0)
    permuted = _run(nodes, tris[order], bed[order], h0[order])
    back = np.empty_like(permuted)
    back[order] = permuted
    assert np.allclose(back, base, rtol=1e-5, atol=1e-6)
