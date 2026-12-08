"""Triangular mesh from the 30 m grid (numpy only).

Rule: every domain pixel becomes two right triangles (nodes at pixel corners), the diagonal alternating in a
checkerboard so the mesh has no preferred direction. Each triangle carries its pixel's values (bed, class, Manning).
Cell area = 450 m2 at 30 m; IRS uses the true triangle areas.
"""

from __future__ import annotations

import numpy as np


def grid_mesh(domain: np.ndarray, x0: float, y1: float, cell: float):
    """Return (nodes_xy, triangles, pixel_of_triangle (flat index))."""
    ny, nx = domain.shape
    rr, cc = np.nonzero(domain)
    # node ids at the four corners of each pixel: corner (r, c) indexes the node grid of shape (ny+1, nx+1)
    corners = np.stack([rr * (nx + 1) + cc, rr * (nx + 1) + cc + 1,
                        (rr + 1) * (nx + 1) + cc + 1, (rr + 1) * (nx + 1) + cc], axis=1)   # tl, tr, br, bl
    used, inv = np.unique(corners.ravel(), return_inverse=True)
    corners = inv.reshape(-1, 4)
    nr, nc = np.divmod(used, nx + 1)
    nodes = np.column_stack([x0 + nc * cell, y1 - nr * cell]).astype(np.float64)
    tl, tr, br, bl = corners.T
    even = ((rr + cc) % 2) == 0
    # even: diagonal tl-br ; odd: diagonal tr-bl (counter-clockwise in x-east, y-north coordinates)
    t1 = np.where(even[:, None], np.column_stack([tl, bl, br]), np.column_stack([tl, bl, tr]))
    t2 = np.where(even[:, None], np.column_stack([tl, br, tr]), np.column_stack([tr, bl, br]))
    tris = np.empty((2 * rr.size, 3), np.int64)
    tris[0::2], tris[1::2] = t1, t2
    pix = np.repeat(rr * nx + cc, 2)
    return nodes, tris, pix
