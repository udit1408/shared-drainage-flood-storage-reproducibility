"""Vectorised edge construction for triangular meshes.

Produces exactly the same edge numbering, cells, normals and lengths as the legacy
Python loop ``floodastra.core.triangular_backend._build_edges`` (edges ordered by
first occurrence while visiting each oriented triangle's sides (a,b), (b,c), (c,a)),
plus the edge's node pair, in O(n log n) NumPy instead of a per-edge Python loop.
"""

from __future__ import annotations

import numpy as np


def build_edges(nodes: np.ndarray, triangles: np.ndarray):
    """Return (left, right, normal_x, normal_y, length, perimeter, edge_nodes).

    ``triangles`` must already be oriented counter-clockwise.
    """

    nodes = np.asarray(nodes, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)
    n_cells = tri.shape[0]
    start = tri[:, [0, 1, 2]].reshape(-1)
    end = tri[:, [1, 2, 0]].reshape(-1)
    cell = np.repeat(np.arange(n_cells, dtype=np.int64), 3)
    vec = nodes[end] - nodes[start]
    length = np.sqrt(np.einsum("ij,ij->i", vec, vec))
    if np.any(length <= 1.0e-12):
        raise ValueError("triangles contain a zero-length edge.")
    perimeter = np.bincount(cell, weights=length, minlength=n_cells)

    lo = np.minimum(start, end)
    hi = np.maximum(start, end)
    key = lo * (int(nodes.shape[0]) + 1) + hi
    order = np.argsort(key, kind="stable")  # stable: first occurrence comes first within a key
    sorted_key = key[order]
    new_group = np.empty(sorted_key.shape[0], dtype=bool)
    new_group[0] = True
    new_group[1:] = sorted_key[1:] != sorted_key[:-1]
    group_id = np.cumsum(new_group) - 1
    group_start = np.flatnonzero(new_group)
    group_size = np.diff(np.append(group_start, sorted_key.shape[0]))
    if np.any(group_size > 2):
        raise ValueError("triangular topology contains a non-manifold edge shared by more than two cells.")
    first = order[group_start]  # half-edge index of first occurrence (defines left cell / normal)
    second = np.full(first.shape, -1, dtype=np.int64)
    has_second = group_size == 2
    second[has_second] = order[group_start[has_second] + 1]

    # Edge numbering = order of first occurrence in traversal
    edge_order = np.argsort(first, kind="stable")
    first = first[edge_order]
    second = second[edge_order]
    _ = group_id

    left = cell[first].astype(np.int32)
    right = np.where(second >= 0, cell[np.maximum(second, 0)], -1).astype(np.int32)
    v = vec[first]
    ln = length[first]
    normal_x = (v[:, 1] / ln).astype(np.float32)
    normal_y = (-v[:, 0] / ln).astype(np.float32)
    edge_nodes = np.column_stack([start[first], end[first]]).astype(np.int64)
    return left, right, normal_x, normal_y, ln.astype(np.float32), perimeter, edge_nodes
