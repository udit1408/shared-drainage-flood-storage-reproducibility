"""Mesh cleanup: remove sliver triangles that would limit the explicit time step.

The global explicit time step scales with the smallest cell's characteristic length
(2 * area / perimeter). A handful of slivers can cut it by an order of magnitude.
``collapse_slivers`` repeatedly collapses the shortest edge of every triangle whose
characteristic length is below a threshold (the two end nodes merge at the edge
midpoint, elevation averaged), then drops triangles that became degenerate.

Returns the new mesh and, for every original triangle, the index of the new triangle
that represents it (removed slivers map to the surviving triangle that contains their
centroid's nearest neighbour), so results can still be compared per original element.
"""

from __future__ import annotations

import numpy as np


def characteristic_length(nodes_xy: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = nodes_xy[triangles]
    a = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                     - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    per = (np.hypot(*(p[:, 1] - p[:, 0]).T) + np.hypot(*(p[:, 2] - p[:, 1]).T) + np.hypot(*(p[:, 0] - p[:, 2]).T))
    return 2.0 * a / np.maximum(per, 1e-12)


def collapse_slivers(nodes_xy: np.ndarray, node_z: np.ndarray, triangles: np.ndarray, min_length_m: float,
                     node_code: np.ndarray | None = None, max_iterations: int = 20):
    nodes = np.asarray(nodes_xy, dtype=np.float64).copy()
    z = np.asarray(node_z, dtype=np.float64).copy()
    code = np.zeros(nodes.shape[0], dtype=np.int64) if node_code is None else np.asarray(node_code).copy()
    tri = np.asarray(triangles, dtype=np.int64).copy()
    owner = np.arange(tri.shape[0])          # current triangle index of each original triangle
    alive = np.ones(tri.shape[0], dtype=bool)
    for _ in range(max_iterations):
        L = characteristic_length(nodes, tri)
        bad = np.flatnonzero(alive & (L < min_length_m))
        if bad.size == 0:
            break
        parent = np.arange(nodes.shape[0])
        used = np.zeros(nodes.shape[0], dtype=bool)
        for t in bad:
            a, b, c = tri[t]
            pairs = ((a, b), (b, c), (c, a))
            lens = [np.hypot(*(nodes[i] - nodes[j])) for i, j in pairs]
            i, j = pairs[int(np.argmin(lens))]
            if used[i] or used[j]:
                continue  # one collapse per node per pass keeps the operation local
            keep_boundary = code[i] != 0 or code[j] != 0
            if code[i] != 0 and code[j] == 0:
                new_xy = nodes[i]  # keep boundary nodes on the boundary
            elif code[j] != 0 and code[i] == 0:
                new_xy = nodes[j]
            else:
                new_xy = 0.5 * (nodes[i] + nodes[j])
            nodes[i] = new_xy
            z[i] = 0.5 * (z[i] + z[j])
            code[i] = max(code[i], code[j]) if keep_boundary else 0
            parent[j] = i
            used[i] = used[j] = True
        tri = parent[tri]
        degenerate = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])
        alive &= ~degenerate
    # compact: keep live triangles, drop unused nodes
    live = np.flatnonzero(alive)
    new_index = np.full(tri.shape[0], -1)
    new_index[live] = np.arange(live.size)
    tri_new = tri[live]
    used_nodes, inv = np.unique(tri_new.ravel(), return_inverse=True)
    tri_new = inv.reshape(tri_new.shape)
    nodes_new, z_new, code_new = nodes[used_nodes], z[used_nodes], code[used_nodes]
    # map removed original triangles to the nearest surviving triangle (by centroid)
    orig_cent = np.asarray(nodes_xy)[np.asarray(triangles)].mean(axis=1)
    mapping = new_index[owner]
    missing = np.flatnonzero(mapping < 0)
    if missing.size:
        cent_new = nodes_new[tri_new].mean(axis=1)
        for k in missing:
            mapping[k] = int(np.argmin(np.sum((cent_new - orig_cent[k]) ** 2, axis=1)))
    return nodes_new, z_new, code_new, tri_new, mapping
