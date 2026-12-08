"""Vectorised edge builder must reproduce the legacy builder exactly."""

from __future__ import annotations

import numpy as np

from floodastra.core.triangular_backend import _build_edges, _orient_triangles_ccw
from floodastra.mesh.edges import build_edges


def _random_mesh(seed: int):
    rng = np.random.default_rng(seed)
    nx, ny = 17, 11
    xs, ys = np.meshgrid(np.arange(nx + 1) * 3.0, np.arange(ny + 1) * 2.0)
    nodes = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 0.2, ((nx + 1) * (ny + 1), 2))
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, d, b]), np.column_stack([a, c, d])])  # mixed orientation
    tris = tris[rng.permutation(tris.shape[0])]
    return nodes, tris


def test_vectorised_edges_match_legacy() -> None:
    for seed in range(3):
        nodes, tris = _random_mesh(seed)
        oriented, _ = _orient_triangles_ccw(nodes, tris)
        legacy = _build_edges(nodes, oriented)
        new = build_edges(nodes, oriented)
        for a, b in zip(legacy, new[:6], strict=True):
            assert a.shape == b.shape
            assert np.allclose(a, b, rtol=0, atol=1e-6)
        assert new[6].shape == (legacy[0].shape[0], 2)


def test_cell_edges_list_each_triangles_three_edges() -> None:
    from floodastra.core.triangular_backend import build_triangular_surface_topology

    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.arange(6.0), np.arange(5.0))
    nodes = np.column_stack([xs.ravel(), ys.ravel()]) + rng.uniform(-0.1, 0.1, (30, 2))
    idx = np.arange(30).reshape(5, 6)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=np.zeros(len(tris)))
    ce = np.asarray(topo.cell_edges)
    assert ce.shape == (len(tris), 3)
    left, right = np.asarray(topo.edge_left_cell), np.asarray(topo.edge_right_cell)
    for cell in range(len(tris)):
        assert len(set(ce[cell])) == 3
        assert all(left[e] == cell or right[e] == cell for e in ce[cell])
