"""MIKE .mesh reader on a tiny synthetic file (triangles and a mixed tri/quad file)."""

from __future__ import annotations

import numpy as np

from floodastra.io.mike_mesh import read_mike_mesh

WKT = 'PROJCS["WGS_1984_UTM_Zone_43N"]'


def test_triangle_mesh(tmp_path) -> None:
    p = tmp_path / "t.mesh"
    p.write_text(
        f"100079 1000 4 {WKT}\n"
        "1 0 0 1.0 1\n2 10 0 2.0 1\n3 10 10 3.0 0\n4 0 10 4.0 2\n"
        "2 3 21\n1 1 2 3\n2 1 3 4\n"
    )
    m = read_mike_mesh(p)
    assert m.nodes_xy.shape == (4, 2) and m.triangles.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert np.allclose(m.cell_bed_m, [2.0, 8.0 / 3.0])
    assert m.node_code.tolist() == [1, 1, 0, 2] and m.projection_wkt == WKT


def test_mixed_mesh_splits_quads(tmp_path) -> None:
    p = tmp_path / "q.mesh"
    p.write_text(
        f"100079 1000 5 {WKT}\n"
        "1 0 0 0 1\n2 10 0 0 1\n3 10 10 0 1\n4 0 10 0 1\n5 20 0 0 1\n"
        "2 4 25\n1 1 2 3 4\n2 2 5 3 0\n"
    )
    m = read_mike_mesh(p)
    assert m.triangles.shape == (3, 3)
    assert sorted(m.source_element.tolist()) == [0, 0, 1]
