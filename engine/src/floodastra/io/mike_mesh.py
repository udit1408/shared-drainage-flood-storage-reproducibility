"""Reader for DHI MIKE ``.mesh`` files (ASCII flexible mesh).

Layout:
  line 1:  <item type> <unit> <n_nodes> <projection WKT>
  n_nodes lines:  <id> <x> <y> <z> <boundary code>
  1 line:  <n_elements> <max nodes per element (3 or 4)> <element type code>
  n_elements lines:  <id> <n1> <n2> <n3> [<n4>]   (1-based; n4 = 0 for triangles in mixed meshes)

Quadrilaterals are split into two triangles along the shorter diagonal. Node z values
(bathymetry) are returned per node; per-cell bed is the mean of the vertex values,
matching the usual cell-centred interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MikeMesh:
    nodes_xy: np.ndarray        # (n_nodes, 2) float64
    node_z: np.ndarray          # (n_nodes,) float64
    node_code: np.ndarray       # (n_nodes,) int (0 = interior, 1 = land, >1 = open boundary codes)
    triangles: np.ndarray       # (n_cells, 3) int64, 0-based
    source_element: np.ndarray  # (n_cells,) original element index (0-based)
    projection_wkt: str

    @property
    def cell_bed_m(self) -> np.ndarray:
        return self.node_z[self.triangles].mean(axis=1)

    @property
    def cell_centroids_xy(self) -> np.ndarray:
        return self.nodes_xy[self.triangles].mean(axis=1)


def read_mike_mesh(path: str | Path) -> MikeMesh:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    first_nl = text.index("\n")
    header = text[:first_nl].split(maxsplit=3)
    n_nodes = int(header[2])
    projection = header[3].strip() if len(header) > 3 else ""
    lines_after = text[first_nl + 1:]
    # node block
    node_end = 0
    for _ in range(n_nodes):
        node_end = lines_after.index("\n", node_end) + 1
    nodes = np.array(lines_after[:node_end].split(), dtype=np.float64).reshape(n_nodes, 5)
    rest = lines_after[node_end:]
    elem_header_end = rest.index("\n")
    n_elem, max_nodes, _ = (int(v) for v in rest[:elem_header_end].split()[:3])
    elems = np.array(rest[elem_header_end + 1:].split(), dtype=np.int64).reshape(n_elem, max_nodes + 1)
    conn = elems[:, 1:] - 1
    if max_nodes == 3:
        tris = conn
        src = np.arange(n_elem)
    elif max_nodes == 4:
        is_tri = conn[:, 3] < 0
        tri_part = conn[is_tri, :3]
        quads = conn[~is_tri]
        xy = nodes[:, 1:3]
        d02 = np.hypot(*(xy[quads[:, 0]] - xy[quads[:, 2]]).T)
        d13 = np.hypot(*(xy[quads[:, 1]] - xy[quads[:, 3]]).T)
        use02 = d02 <= d13
        q_a = np.where(use02[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
        q_b = np.where(use02[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])
        tris = np.concatenate([tri_part, q_a, q_b])
        idx = np.arange(n_elem)
        src = np.concatenate([idx[is_tri], idx[~is_tri], idx[~is_tri]])
    else:
        raise ValueError(f"unsupported max nodes per element: {max_nodes}")
    return MikeMesh(
        nodes_xy=nodes[:, 1:3].copy(), node_z=nodes[:, 3].copy(), node_code=nodes[:, 4].astype(np.int64),
        triangles=tris.astype(np.int64), source_element=src.astype(np.int64), projection_wkt=projection,
    )
