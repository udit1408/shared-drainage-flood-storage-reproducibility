"""Node-link contract importer (ADR-0015): sections, storage, structures, merges, owners, errors."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from floodastra.io.nodelink import (
    ContractError,
    attach_bank_interfaces,
    build_nodelink,
    section_geometry,
    section_type,
)
from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

pytestmark = pytest.mark.unit

NODE_FIELDS = ["node_id", "easting", "northing", "invert_m", "terrain_m", "bank_level_m", "manhole_area_m2",
               "boundary_port", "plot_id", "open_rainfall_footprint_m2"]


def _link(i, a, b, length, kind="roadside", bud="", covered=False, w=1.0, h=1.0, bed=None, culvert="",
          system="Engineered drainage", km=0.0):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [length, 0]]},
            "properties": {"link_id": i, "from_node": a, "to_node": b, "length_m": length, "width_m": w,
                           "height_m": h, "manning_n": 0.015, "from_invert_m": 1.0, "to_invert_m": 0.9,
                           "covered": covered, "bud_type": bud, "bud_bed_width_m": bed, "kind": kind,
                           "minor_loss_coefficient": km, "culvert_inlet_configuration": culvert,
                           "system_type": system}}


def _contract(tmp_path, links, nodes):
    lp, np_ = tmp_path / "links.geojson", tmp_path / "nodes.csv"
    lp.write_text(json.dumps({"type": "FeatureCollection", "features": links}))
    with open(np_, "w", newline="") as fh:
        w = csv.DictWriter(fh, NODE_FIELDS)
        w.writeheader()
        for r in nodes:
            w.writerow(r)
    return lp, np_


def _node(i, x, inv=0.8, port=False, plot=""):
    return {"node_id": i, "easting": x, "northing": 0.0, "invert_m": inv, "terrain_m": inv + 2.0,
            "bank_level_m": inv + 1.8, "manhole_area_m2": 0.5, "boundary_port": port, "plot_id": plot,
            "open_rainfall_footprint_m2": 10.0}


def _standard(tmp_path):
    nodes = [_node(i, 10.0 * i) for i in range(7)]
    nodes[6]["boundary_port"] = True
    nodes[2]["plot_id"] = "P1"
    links = [_link("L0", 0, 1, 20.0, bud="PU", w=1.0, h=0.8),
             _link("L1", 1, 2, 20.0, bud="TR", w=3.0, h=1.0, bed=1.0),
             _link("L2", 2, 3, 0.4, covered=True, w=0.6, h=0.6),            # stub
             _link("L3", 3, 4, 20.0, covered=True, w=0.6, h=0.6, culvert="square_30_75"),
             _link("L4", 4, 5, 30.0, kind="receiving_channel", w=6.0, h=2.0, system="Receiving water"),
             _link("L5", 5, 6, 15.0, kind="outlet_connection", w=2.0, h=1.5)]
    return _contract(tmp_path, links, nodes)


def test_section_types_and_geometry() -> None:
    assert section_type({"covered": "True"}) == "box"
    assert section_type({"bud_type": "BX"}) == "box"
    assert section_type({"bud_type": "TR"}) == "trapezoid"
    assert section_type({"bud_type": "PU"}) == "u"
    assert section_type({"kind": "receiving_channel"}) == "creek"
    assert section_type({"kind": "outlet_connection"}) == "rect"
    d = np.array([0.0, 0.5, 1.0, 2.0])
    a, top, r = section_geometry("trapezoid", 3.0, 1.0, 1.0, d)
    np.testing.assert_allclose(a, [0.0, 0.5 * (1.0 + 2.0) * 0.5, 2.0, 5.0])     # walls above the top
    np.testing.assert_allclose(top, [1.0, 2.0, 3.0, 3.0])
    a, top, r = section_geometry("box", 0.6, 0.6, np.nan, d)
    slot = 9.80665 * 0.6 * 0.6 / 900.0
    np.testing.assert_allclose(a, [0.0, 0.3, 0.36 + 0.4 * slot, 0.36 + 1.4 * slot])
    np.testing.assert_allclose(top[-1], slot)
    np.testing.assert_allclose(r[2], 0.36 / 2.4)
    np.testing.assert_allclose(np.diff(section_geometry("u", 1.0, 0.8, np.nan, np.linspace(0, 3, 31))[0]), 0.1)


def test_build_counts_storage_structures_and_owners(tmp_path) -> None:
    lp, np_ = _standard(tmp_path)
    m = build_nodelink(lp, np_, levels=40, flap_links=("L5",), outlets={"sea": ("L5",)}, trapezoid="top_width")
    rep = m.report
    assert rep["sections_by_type"] == {"box": 2, "trapezoid": 1, "u": 1, "creek": 1, "rect": 1}
    assert rep["structures"] == {"flap": 1, "culvert": 1}
    assert list(m.fixed_nodes) == [6]
    kinds = dict(zip(m.structures.link.tolist(), m.structures.kind.tolist(), strict=True))
    assert kinds == {5: st.FLAP_WEIR, 3: st.CULVERT}
    assert m.outlets["sea"].tolist() == [5]
    # one owner per node: port > creek > plot entry > drain
    assert m.node_owner.tolist() == [3, 3, 2, 3, 1, 1, 0]
    # storage: half of each incident link's area x length + manhole area, exact at the levels
    arr = m.to_arrays(np)
    t1 = m.network.link_tables[1]
    lev = m.network.node_tables[2].invert_m + 0.5
    expect = 0.5 * 20.0 * t1.at(np.array([lev]), "area_m2")[0] + 0.5 * 0.4 * m.network.link_tables[2].at(
        np.array([lev]), "area_m2")[0] + 0.5 * 0.5
    got = float(n1.volume_from_level(arr, np.array([0, 0, lev, 0, 0, 0, 0], np.float32))[2])
    assert got == pytest.approx(expect, rel=1e-2)    # V linear between table levels
    # conveyance embeds Manning (no minor loss here): K = A R^(2/3) / n
    t = m.network.link_tables[0]
    k = t.area_m2 * t.radius_m ** (2.0 / 3.0) / 0.015
    np.testing.assert_allclose(t.conveyance[5:], k[5:], rtol=1e-9)


def test_short_links_merge_nodes_and_keep_structures(tmp_path) -> None:
    lp, np_ = _standard(tmp_path)
    m = build_nodelink(lp, np_, min_link_length_m=1.0, flap_links=("L5",))
    assert m.removed_links == ["L2"]
    assert m.report["nodes_merged"] == 1 and m.report["links_kept"] == 5
    assert m.node_merge_map[2] == m.node_merge_map[3]
    assert m.report["shortest_link_m"] == pytest.approx(15.0)
    assert m.node_rain_area_m2.sum() == pytest.approx(70.0)            # rain areas add up
    # merged network runs: still water stays still
    arr = m.to_arrays(np)
    lvl = np.full(arr.n_nodes, 1.3, np.float32)
    s = n1.NetworkState(n1.volume_from_level(arr, lvl), np.zeros(arr.n_links, np.float32))
    sa = st.to_arrays(m.structures, np)
    for _ in range(50):
        s, _ = n1.step(arr, s, 0.2, structures=sa)
    np.testing.assert_allclose(n1.level_from_volume(arr, s.volume_m3), 1.3, atol=1e-5)


def test_bank_interfaces_on_cell_groups_keep_length_and_owner(tmp_path) -> None:
    lp, np_ = _standard(tmp_path)
    m = build_nodelink(lp, np_, min_link_length_m=1.0)
    groups = np.array([0, 0, 1, 1, 1, 2])
    area = np.array([1.0, 3.0, 1.0, 1.0, 2.0, 5.0])
    attach_bank_interfaces(m, np.array([2, 3, 4, 6]), np.array([0, 1, 2, 1]), np.array([1.5, 1.6, 1.7, 1.8]),
                           np.array([10.0, 8.0, 0.0, 4.0]), cell_groups=groups, triangle_area_m2=area)
    c = m.coupling
    assert c.length_m.sum() == pytest.approx(22.0)                     # zero-perimeter interface dropped
    assert sorted(c.cell.tolist()) == [0, 1, 2, 2, 3, 3, 4, 4]
    np.testing.assert_allclose(c.length_m[c.cell == 1], [7.5])
    assert c.node[0] == c.node[2] == m.node_merge_map[2]               # merged node followed
    groups_ = m.exchange_groups()
    allp = np.concatenate(list(groups_.values()))
    assert np.array_equal(np.sort(allp), np.arange(c.node.size))        # disjoint, complete
    assert groups_["port"].size == 3


@pytest.mark.parametrize("mutate,match", [
    (lambda L, N: L[0]["properties"].update(to_node=99), "unknown from_node/to_node"),
    (lambda L, N: L[1]["properties"].update(length_m=-1), "invalid length_m"),
    (lambda L, N: L[1]["properties"].update(width_m=0), "invalid width_m"),
    (lambda L, N: L[2]["properties"].update(from_node=3), "from_node == to_node"),
    (lambda L, N: L[3]["properties"].update(link_id="L0"), "duplicate link_id"),
    (lambda L, N: N[1].update(node_id=0), "duplicate node_id"),
    (lambda L, N: [p["properties"].pop("manning_n") for p in L], "missing field"),
])
def test_contract_errors_name_the_problem(tmp_path, mutate, match) -> None:
    nodes = [_node(i, 10.0 * i) for i in range(5)]
    links = [_link(f"L{i}", i, i + 1, 10.0) for i in range(4)]
    mutate(links, nodes)
    lp, np_ = _contract(tmp_path, links, nodes)
    with pytest.raises(ContractError, match=match):
        build_nodelink(lp, np_)
    if "unknown" in match:
        with pytest.raises(ContractError, match="flap link"):
            lp2, np2 = _contract(tmp_path, [_link("L0", 0, 1, 5.0)], nodes)
            build_nodelink(lp2, np2, flap_links=("X",))
