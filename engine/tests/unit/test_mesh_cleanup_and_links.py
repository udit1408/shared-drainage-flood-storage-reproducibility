"""Sliver collapse and MIKE lateral-link reader."""

from __future__ import annotations

import numpy as np

from floodastra.io.mike_lateral_links import match_segments_to_edges, read_lateral_links
from floodastra.mesh.cleanup import characteristic_length, collapse_slivers
from floodastra.mesh.edges import build_edges


def _mesh_with_sliver():
    xs, ys = np.meshgrid(np.arange(6) * 10.0, np.arange(6) * 10.0)
    nodes = np.column_stack([xs.ravel(), ys.ravel()])
    nodes[14] += [4.6, 0.0]  # pushes a node almost onto a neighbour -> slivers
    idx = np.arange(36).reshape(6, 6)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return nodes, np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])


def test_collapse_slivers_raises_min_length_and_keeps_area() -> None:
    nodes, tris = _mesh_with_sliver()
    z = np.arange(nodes.shape[0], dtype=float)
    before = characteristic_length(nodes, tris).min()
    n2, z2, code2, t2, mapping = collapse_slivers(nodes, z, tris, min_length_m=2.0)
    assert characteristic_length(n2, t2).min() >= 2.0 > before

    def area(n, t):
        p = n[t]
        return 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])).sum()
    assert area(n2, t2) == np.float64(area(nodes, tris)) or abs(area(n2, t2) - area(nodes, tris)) < 1e-6
    assert mapping.shape == (tris.shape[0],) and mapping.min() >= 0 and mapping.max() < t2.shape[0]


def test_lateral_link_reader_and_edge_matching(tmp_path) -> None:
    text = (
        "header\n****** Link number 1, river branch Creek9 from chainage 0 to 100, left side ******\n"
        "0 ; 5 ; -5 ; 1 ; 2.5 ; 100% ; 0 ; 0 ; 10 ; 0\n"
        "100 ; 15 ; -5 ; 2 ; 2.5 ; 40% ; 10 ; 0 ; 20 ; 0\n"
    )
    p = tmp_path / "LateralLinkConnections.txt"
    p.write_text(text)
    links = read_lateral_links(p)
    assert links.branch.tolist() == ["Creek9", "Creek9"] and links.side.tolist() == ["left", "left"]
    assert np.allclose(links.weight, [1.0, 0.4]) and np.allclose(links.seg_length_m, [10.0, 10.0])
    nodes = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [10.0, 10.0]])
    tris = np.array([[0, 1, 3], [1, 2, 3]])
    *_, edge_nodes = build_edges(nodes, tris)
    e = match_segments_to_edges(links, nodes, edge_nodes)
    assert (e >= 0).all() and set(map(tuple, np.sort(edge_nodes[e], axis=1))) == {(0, 1), (1, 2)}
