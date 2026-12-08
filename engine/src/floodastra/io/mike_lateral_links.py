"""Reader for MIKE+ ``LateralLinkConnections.txt`` (1D-2D lateral link definition export).

Each data row links a MIKE 1D h-point (branch, chainage, x, y) to one mesh face
("link segment", given by its end coordinates) with a crest level and a Q-weight
(share of that face's exchange assigned to this h-point). Faces are matched to
topology edges through their end nodes, so the result can feed a bank coupling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HEADER = re.compile(r"Link number (\d+), river branch (.+?) from chainage ([\d.]+) to ([\d.]+), (left|right) side")


@dataclass(frozen=True)
class LateralLinks:
    link_no: np.ndarray        # (n,) link number
    branch: np.ndarray         # (n,) branch name (object)
    side: np.ndarray           # (n,) "left"/"right"
    chainage: np.ndarray       # (n,) h-point chainage
    hpoint_xy: np.ndarray      # (n, 2)
    crest_m: np.ndarray        # (n,) link level
    weight: np.ndarray         # (n,) Q-weight fraction 0..1
    seg_start_xy: np.ndarray   # (n, 2)
    seg_end_xy: np.ndarray     # (n, 2)

    @property
    def seg_length_m(self) -> np.ndarray:
        return np.hypot(*(self.seg_end_xy - self.seg_start_xy).T)


def read_lateral_links(path: str | Path) -> LateralLinks:
    link_no, branch, side, rows = [], [], [], []
    current = None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _HEADER.search(line)
        if m:
            current = (int(m.group(1)), m.group(2).strip(), m.group(5))
            continue
        if current is None or ";" not in line:
            continue
        parts = [p.strip() for p in line.split(";")]
        try:
            vals = [float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]),
                    float(parts[5].rstrip("%")) / 100.0, float(parts[6]), float(parts[7]), float(parts[8]),
                    float(parts[9])]
        except (ValueError, IndexError):
            continue
        link_no.append(current[0])
        branch.append(current[1])
        side.append(current[2])
        rows.append(vals)
    a = np.asarray(rows, dtype=np.float64)
    return LateralLinks(
        link_no=np.asarray(link_no), branch=np.asarray(branch, dtype=object), side=np.asarray(side, dtype=object),
        chainage=a[:, 0], hpoint_xy=a[:, 1:3], crest_m=a[:, 4], weight=a[:, 5],
        seg_start_xy=a[:, 6:8], seg_end_xy=a[:, 8:10],
    )


def match_segments_to_edges(links: LateralLinks, nodes_xy: np.ndarray, edge_nodes: np.ndarray,
                            tolerance_m: float = 0.05) -> np.ndarray:
    """Topology edge index for each link segment (-1 if no edge has both end nodes)."""
    nodes = np.asarray(nodes_xy, dtype=np.float64)
    scale = 1.0 / tolerance_m
    key = {tuple(k): i for i, k in enumerate(np.round(nodes * scale).astype(np.int64))}

    def node_of(xy: np.ndarray) -> np.ndarray:
        q = np.round(xy * scale).astype(np.int64)
        return np.array([key.get(tuple(k), -1) for k in q])

    a = node_of(links.seg_start_xy)
    b = node_of(links.seg_end_xy)
    lo, hi = np.minimum(edge_nodes[:, 0], edge_nodes[:, 1]), np.maximum(edge_nodes[:, 0], edge_nodes[:, 1])
    n = int(nodes.shape[0]) + 1
    edge_key = {int(k): i for i, k in enumerate(lo * n + hi)}
    out = np.full(a.shape, -1, dtype=np.int64)
    ok = (a >= 0) & (b >= 0)
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    out[ok] = [edge_key.get(int(k), -1) for k in keys[ok]]
    return out
