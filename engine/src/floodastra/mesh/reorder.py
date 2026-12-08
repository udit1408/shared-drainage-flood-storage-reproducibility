"""Cell renumbering for memory locality.

Explicit finite-volume steps are memory-bandwidth bound; when neighbouring cells sit
far apart in memory, edge gathers and scatters miss the caches. Ordering triangles
along a space-filling curve (Morton / Z-order of centroids) keeps neighbours close.

Usage::

    order = morton_cell_order(nodes_xy, triangles)
    triangles = triangles[order]; per_cell_field = per_cell_field[order]
    ... run ...
    result_in_original_order = np.empty_like(result); result_in_original_order[order] = result

The physics is unchanged; only the numbering differs (tested in tests/unit).
"""

from __future__ import annotations

import numpy as np


def _part1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64) & np.uint64(0x00000000FFFFFFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x | (x << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x | (x << np.uint64(2))) & np.uint64(0x3333333333333333)
    x = (x | (x << np.uint64(1))) & np.uint64(0x5555555555555555)
    return x


def morton_cell_order(nodes_xy: np.ndarray, triangles: np.ndarray, bits: int = 20) -> np.ndarray:
    """Return a permutation of triangle indices along the Morton curve of centroids."""

    centroids = np.asarray(nodes_xy, dtype=np.float64)[np.asarray(triangles)].mean(axis=1)
    lo = centroids.min(axis=0)
    span = np.maximum(centroids.max(axis=0) - lo, 1e-12)
    scale = (1 << bits) - 1
    q = np.clip(((centroids - lo) / span * scale).round(), 0, scale).astype(np.uint64)
    code = _part1by1(q[:, 0]) | (_part1by1(q[:, 1]) << np.uint64(1))
    return np.argsort(code, kind="stable")
