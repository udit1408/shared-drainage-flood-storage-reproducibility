"""Node-link 1D network importer for drain / channel contracts (ADR-0015).

Reads a contract of

* ``<links>.geojson``: one LineString feature per link, with properties
  ``link_id, from_node, to_node, length_m, width_m, height_m, manning_n, from_invert_m, to_invert_m``
  and the section descriptors ``covered`` (bool), ``bud_type`` (``TR`` trapezoid, ``PU`` U drain,
  ``BX`` box), ``bud_bed_width_m`` (trapezoid bed width), ``kind`` (``receiving_channel`` = creek),
  ``minor_loss_coefficient`` and ``culvert_inlet_configuration`` (non-empty = culvert);
* ``<nodes>.csv``: one row per node, ``node_id, easting, northing, invert_m, terrain_m, bank_level_m``
  and optionally ``manhole_area_m2, junction_clear_area_m2, chamber_extra_closed_area_m2,
  chamber_crown_depth_m, boundary_port, plot_id, surface_triangle_0, open_rainfall_footprint_m2,
  roof_area_m2``;
* optional bank-exchange interfaces (``node_index, cell_index, crest_m, perimeter_m``) on surface
  cells, or on cell groups with a ``triangle -> group`` map and the mesh (``mesh.npz``:
  ``nodes, triangles``) to spread each group interface over its triangles by area.

and builds the engine objects: ``ChannelNetwork`` (``SectionTable`` per link, storage per node),
``Structures`` (one-way outlets, culverts), the fixed-level (boundary port) nodes, a
``BankCoupling`` and the exchange groups with exactly one owner class per node (a junction node
is never counted in two groups).

Section types (``section_type``):

=========== ===================================================== ===========================
type        rule                                                  geometry
=========== ===================================================== ===========================
box         ``covered`` or ``bud_type == "BX"``                    W x H closed, Preissmann slot
trapezoid   ``bud_type == "TR"``                                  bed b, top W at H, walls above
u           ``bud_type == "PU"``                                  W x H open, walls above
creek       ``kind == "receiving_channel"`` (open)                W x H open, walls above
rect        any other open link                                   W x H open, walls above
=========== ===================================================== ===========================

``trapezoid="equivalent_rect"`` (default) runs trapezoids as the W x H open rectangle of the contract
(the BTr2 variant states "open lined trapezoids as equivalent rectangles"); ``"top_width"`` uses
bed ``bud_bed_width_m`` and top width ``width_m`` at ``height_m`` (a bed missing or wider than the
top, e.g. a withdrawn resize, falls back to the rectangle and is counted in the report).

Open sections continue with vertical walls above their top (``SectionTable`` convention
``above_top="walls"``), so dA/dh equals the top width at every level. Link conveyance embeds
Manning friction and the link's minor loss: 1/K^2 = n^2 / (A^2 R^(4/3)) + K_m / (2 g L A^2).

Node storage V(d) = half of each incident link's flow area x length (the link store split
between its ends) + the node's own plan areas (manhole, junction clear area: open; chamber
extra area: closed to its crown, slot above).

Short links (``min_link_length_m``): a link shorter than this, with no structure, is removed and
its two nodes are merged into one (union-find; storage, rain areas and bank pairs add; the merged
node takes the lower invert). This removes the stub links that set a millimetre-scale 1D time step.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from floodastra.physics import network1d as n1
from floodastra.physics import structures as st

G = 9.80665
SLOT_CELERITY_MPS = 30.0
SECTION_TYPES = ("box", "trapezoid", "u", "creek", "rect")
OWNER_CLASSES = ("port", "creek", "plot_entry", "drain")


class ContractError(ValueError):
    """An invalid node-link contract (the message names the field and the offending ids)."""


@dataclass
class NodeLinkModel:
    network: n1.ChannelNetwork
    structures: st.Structures
    node_ids: np.ndarray
    link_ids: np.ndarray
    section_type: np.ndarray            # per (kept) link
    node_xy: np.ndarray
    node_bank_level_m: np.ndarray
    fixed_nodes: np.ndarray              # boundary-port node indices (hold at a level, e.g. the tide)
    node_owner: np.ndarray               # owner class index per node (OWNER_CLASSES)
    node_rain_area_m2: np.ndarray
    outlets: dict[str, np.ndarray]       # name -> link indices
    coupling: Any = None                 # coupling.channel_surface.BankCoupling or None
    pair_group: np.ndarray | None = None  # owner class of each bank pair
    node_merge_map: np.ndarray | None = None   # original node index -> merged node index
    removed_links: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    node_volume_m3: np.ndarray | None = None    # (n_nodes, K) exact V at the node table levels

    def to_arrays(self, xp: Any) -> n1.NetworkArrays:
        """Device arrays; the node storage is the exact V(level) table (``n1.to_arrays`` would
        re-integrate the width column with the trapezoid rule)."""
        from dataclasses import replace

        arr = n1.to_arrays(self.network, xp)
        return replace(arr, node_vol=xp.array(np.ascontiguousarray(self.node_volume_m3, dtype=np.float32)))

    def exchange_groups(self) -> dict[str, np.ndarray]:
        """Pair indices per owner class (``ControlSections(exchange_groups=...)``); disjoint by construction."""
        if self.pair_group is None:
            return {}
        return {name: np.flatnonzero(self.pair_group == k) for k, name in enumerate(OWNER_CLASSES)}


def _bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False


def _num(v: Any, default: float = math.nan) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def section_type(props: dict[str, Any]) -> str:
    """Section type of one link from its contract properties (see the module table)."""
    bud = str(props.get("bud_type") or "").strip().upper()
    if _bool(props.get("covered")) or bud == "BX":
        return "box"
    if bud == "TR":
        return "trapezoid"
    if bud == "PU":
        return "u"
    if str(props.get("kind") or "") == "receiving_channel":
        return "creek"
    return "rect"


def section_geometry(kind: str, width: float, height: float, bed_width: float, depth: np.ndarray):
    """Flow area, top width and hydraulic radius at depths ``depth`` (m) for one section type."""
    d = np.maximum(np.asarray(depth, dtype=np.float64), 0.0)
    if kind == "box":
        slot = G * width * height / SLOT_CELERITY_MPS ** 2
        dc = np.minimum(d, height)
        area = width * dc + slot * np.maximum(d - height, 0.0)
        perim = np.where(d >= height, 2.0 * (width + height), width + 2.0 * dc)
        top = np.where(d >= height, slot, width)
        radius = width * dc / np.maximum(perim, 1e-12)
        return area, top, radius
    if kind == "trapezoid":
        b = bed_width if math.isfinite(bed_width) and 0.0 < bed_width <= width else width
        z = 0.5 * (width - b) / max(height, 1e-9)               # side slope (h : v)
        dc = np.minimum(d, height)
        area = (b + z * dc) * dc + width * np.maximum(d - height, 0.0)
        top = np.where(d >= height, width, b + 2.0 * z * dc)
        perim = b + 2.0 * dc * math.sqrt(1.0 + z * z) + 2.0 * np.maximum(d - height, 0.0)
        return area, top, area / np.maximum(perim, 1e-12)
    area = width * d                                            # u, creek, rect: walls above the top
    return area, np.full_like(d, width), area / np.maximum(width + 2.0 * d, 1e-12)


def _require(rows: list[dict[str, Any]], keys: tuple[str, ...], what: str) -> None:
    missing = [k for k in keys if any(k not in r for r in rows)]
    if missing:
        raise ContractError(f"{what}: missing field(s) {missing}")


def read_contract(links_geojson: str | Path, nodes_csv: str | Path) -> tuple[list[dict], list[dict], list]:
    """Raw link properties (+ geometry) and node rows."""
    import csv

    gj = json.loads(Path(links_geojson).read_text())
    if gj.get("type") != "FeatureCollection":
        raise ContractError(f"{links_geojson}: not a GeoJSON FeatureCollection")
    feats = gj["features"]
    links = [dict(f.get("properties") or {}) for f in feats]
    geoms = [(f.get("geometry") or {}).get("coordinates") for f in feats]
    with open(nodes_csv, newline="") as fh:
        nodes = list(csv.DictReader(fh))
    return links, nodes, geoms


def build_nodelink(
    links_geojson: str | Path,
    nodes_csv: str | Path,
    *,
    levels: int = 64,
    extra_height_m: float = 3.0,
    min_link_length_m: float = 0.0,
    flap_links: tuple[str, ...] = (),
    flap_kind: int = st.FLAP_WEIR,
    culverts: bool = True,
    outlets: dict[str, tuple[str, ...]] | None = None,
    chamber_csv: str | Path | None = None,
    trapezoid: str = "equivalent_rect",
) -> NodeLinkModel:
    """Build the 1D network and structures from a node-link contract (see the module docstring)."""
    links, nodes, _ = read_contract(links_geojson, nodes_csv)
    if not links:
        raise ContractError("no links in the contract")
    if not nodes:
        raise ContractError("no nodes in the contract")
    _require(links, ("link_id", "from_node", "to_node", "length_m", "width_m", "height_m", "manning_n",
                     "from_invert_m", "to_invert_m"), "links")
    _require(nodes, ("node_id", "easting", "northing", "invert_m"), "nodes")
    nid = np.array([str(r["node_id"]) for r in nodes])
    if len(set(nid)) != len(nid):
        dup = sorted({x for x in nid if (nid == x).sum() > 1})[:10]
        raise ContractError(f"nodes: duplicate node_id {dup}")
    index = {k: i for i, k in enumerate(nid)}
    lid = np.array([str(r["link_id"]) for r in links])
    if len(set(lid)) != len(lid):
        dup = sorted({x for x in lid if (lid == x).sum() > 1})[:10]
        raise ContractError(f"links: duplicate link_id {dup}")

    def node_ref(v: Any) -> int:
        k = str(int(float(v))) if isinstance(v, (int, float)) or str(v).replace(".", "", 1).isdigit() else str(v)
        return index.get(k, -1)

    a = np.array([node_ref(r["from_node"]) for r in links])
    b = np.array([node_ref(r["to_node"]) for r in links])
    bad = np.flatnonzero((a < 0) | (b < 0))
    if bad.size:
        raise ContractError(f"links: unknown from_node/to_node on {lid[bad[:10]].tolist()}")
    loops = np.flatnonzero(a == b)
    if loops.size:
        raise ContractError(f"links: from_node == to_node on {lid[loops[:10]].tolist()}")
    num = lambda key: np.array([_num(r.get(key)) for r in links])  # noqa: E731
    L, W, H, nman = num("length_m"), num("width_m"), num("height_m"), num("manning_n")
    fi, ti = num("from_invert_m"), num("to_invert_m")
    km = np.nan_to_num(num("minor_loss_coefficient"), nan=0.0)
    bedw = num("bud_bed_width_m")
    for name, v, ok in (("length_m", L, L > 0), ("width_m", W, W > 0), ("height_m", H, H > 0),
                        ("manning_n", nman, nman > 0), ("from_invert_m", fi, np.isfinite(fi)),
                        ("to_invert_m", ti, np.isfinite(ti)), ("minor_loss_coefficient", km, km >= 0)):
        wrong = np.flatnonzero(~ok | ~np.isfinite(v))
        if wrong.size:
            raise ContractError(f"links: invalid {name} on {lid[wrong[:10]].tolist()} ({v[wrong[:3]].tolist()})")
    kinds = np.array([section_type(r) for r in links])
    if trapezoid not in ("equivalent_rect", "top_width"):
        raise ContractError("trapezoid must be 'equivalent_rect' or 'top_width'")
    tr_bad = (kinds == "trapezoid") & ~((bedw > 0) & (bedw <= W))
    if trapezoid == "equivalent_rect":
        geom_kind = np.where(kinds == "trapezoid", "rect", kinds)
    else:                                       # bed width missing or wider than the top: rectangle
        geom_kind = np.where(tr_bad, "rect", kinds)
    nnum = lambda key, d=0.0: np.array([_num(r.get(key), d) for r in nodes])  # noqa: E731
    inv = nnum("invert_m", math.nan)
    if not np.all(np.isfinite(inv)):
        raise ContractError(f"nodes: invalid invert_m on {nid[~np.isfinite(inv)][:10].tolist()}")
    xy = np.column_stack([nnum("easting", math.nan), nnum("northing", math.nan)])
    if not np.all(np.isfinite(xy)):
        raise ContractError("nodes: invalid easting/northing")
    bank = nnum("bank_level_m", math.nan)
    terrain = nnum("terrain_m", math.nan)
    bank = np.where(np.isfinite(bank) & (bank > inv), bank, np.where(np.isfinite(terrain), terrain, inv + 2.0))
    port = np.array([_bool(r.get("boundary_port")) for r in nodes])
    plot = np.array([str(r.get("plot_id") or "").strip() not in ("", "nan", "None") for r in nodes])
    rain_area = nnum("open_rainfall_footprint_m2") + nnum("roof_area_m2")
    open_area = nnum("manhole_area_m2") + nnum("junction_clear_area_m2")
    closed_area, crown = nnum("chamber_extra_closed_area_m2"), nnum("chamber_crown_depth_m")
    degree = np.bincount(np.r_[a, b], minlength=len(nid))
    isolated = np.flatnonzero(degree == 0)

    # structures (on original links)
    flap_idx = []
    for k in flap_links:
        hit = np.flatnonzero(lid == k)
        if hit.size != 1:
            raise ContractError(f"flap link {k!r} not in the contract")
        flap_idx.append(int(hit[0]))
    culv = np.array([str(r.get("culvert_inlet_configuration") or "").strip() not in ("", "None", "nan")
                     for r in links]) if culverts else np.zeros(len(links), bool)
    is_struct = culv.copy()
    is_struct[flap_idx] = True
    if set(flap_idx) & set(np.flatnonzero(culv).tolist()):
        raise ContractError("a flap link is also a culvert")

    # short-link merge (union-find over links shorter than the threshold, structures excluded)
    parent = np.arange(len(nid))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    drop = np.zeros(len(links), bool)
    if min_link_length_m > 0:
        for j in np.flatnonzero((L < min_link_length_m) & ~is_struct):
            ra, rb = find(int(a[j])), find(int(b[j]))
            if ra != rb:
                lo, hi = (ra, rb) if inv[ra] <= inv[rb] else (rb, ra)
                parent[hi] = lo
            drop[j] = True
    root = np.array([find(i) for i in range(len(nid))])
    keep_nodes = np.unique(root)
    new_of_root = np.full(len(nid), -1)
    new_of_root[keep_nodes] = np.arange(keep_nodes.size)
    merge_map = new_of_root[root]
    a2, b2 = merge_map[a], merge_map[b]
    drop |= a2 == b2                           # links that became loops after merging
    kl = np.flatnonzero(~drop)
    nn = keep_nodes.size
    ninv = np.full(nn, np.inf)
    np.minimum.at(ninv, merge_map, inv)
    nbank = np.full(nn, -np.inf)
    np.maximum.at(nbank, merge_map, bank)
    agg = lambda v: np.bincount(merge_map, weights=v, minlength=nn)  # noqa: E731
    n_open, n_closed, n_rain = agg(open_area), agg(closed_area), agg(rain_area)
    n_crown = np.zeros(nn)
    np.maximum.at(n_crown, merge_map, crown)
    n_port = np.zeros(nn, bool)
    n_port[merge_map[port]] = True
    n_plot = np.zeros(nn, bool)
    n_plot[merge_map[plot]] = True
    nxy = np.column_stack([agg(xy[:, 0]), agg(xy[:, 1])]) / np.maximum(agg(np.ones(len(nid))), 1)[:, None]
    chamber_parts = None
    if chamber_csv is not None:
        import csv

        with open(chamber_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        cn = np.array([index.get(str(r["node_id"]), -1) for r in rows])
        if np.any(cn < 0):
            raise ContractError("chamber storage: unknown node_id")
        chamber_parts = (merge_map[cn], np.array([_num(r["plan_area_m2"], 0.0) for r in rows]),
                         np.array([_num(r["crown_depth_m"], 0.0) for r in rows]))

    # link tables (above the highest possible node level + extra height)
    la, lb = a2[kl], b2[kl]
    lz0 = 0.5 * (fi[kl] + ti[kl])
    top_level = np.maximum(nbank[la], nbank[lb])
    depth_max = np.maximum(top_level - lz0, H[kl]) + extra_height_m
    link_tables = []
    for j, k in enumerate(kl):
        d = np.linspace(0.0, depth_max[j], levels)
        area, top, radius = section_geometry(geom_kind[k], W[k], H[k], bedw[k], d)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_k2 = (nman[k] ** 2 / np.maximum(area, 1e-12) ** 2 / np.maximum(radius, 1e-12) ** (4.0 / 3.0)
                      + km[k] / (2.0 * G * L[k] * np.maximum(area, 1e-12) ** 2))
            conv = np.where(area > 0, 1.0 / np.sqrt(inv_k2), 0.0)
        link_tables.append(n1.SectionTable(float(lz0[j]), float(depth_max[j] / (levels - 1)), area, top, radius, conv))
    # node storage tables: V(d) = sum over incident links of L/2 * A(level) + node plan areas
    node_top = np.maximum(np.maximum(nbank, ninv + n_crown), ninv + 0.5) + extra_height_m
    nd = (node_top - ninv) / (levels - 1)
    vol = np.zeros((nn, levels))
    lev = ninv[:, None] + nd[:, None] * np.arange(levels)[None, :]
    for j, k in enumerate(kl):
        t = link_tables[j]
        for end in (la[j], lb[j]):
            vol[end] += 0.5 * L[k] * t.at(lev[end], "area_m2")
    dep = lev - ninv[:, None]
    vol += n_open[:, None] * dep
    vol += n_closed[:, None] * np.minimum(dep, n_crown[:, None])
    if chamber_parts is not None:
        cnode, carea, ccrown = chamber_parts
        for i, ar, cr in zip(cnode, carea, ccrown, strict=True):
            slot = G * ar * cr / SLOT_CELERITY_MPS ** 2          # plan area above the crown (slot)
            vol[i] += ar * np.minimum(dep[i], cr) + slot * np.maximum(dep[i] - cr, 0.0)
    vol = np.maximum.accumulate(vol, axis=1)
    width = np.zeros_like(vol)
    width[:, 1:] = np.diff(vol, axis=1) / nd[:, None]
    width[:, 0] = width[:, 1]
    width = np.maximum(width, 1e-6)
    node_tables = [n1.SectionTable(float(ninv[i]), float(nd[i]), np.zeros(levels), width[i], np.zeros(levels))
                   for i in range(nn)]
    net = n1.ChannelNetwork(node_invert_m=ninv, node_plan_length_m=np.ones(nn), node_tables=node_tables,
                            link_up=la, link_dn=lb, link_length_m=L[kl], link_manning_n=nman[kl],
                            link_tables=link_tables)
    # structures on kept links
    new_link = np.full(len(links), -1)
    new_link[kl] = np.arange(kl.size)
    s_links, s_kind, s_crest, s_width, s_coef, s_open = [], [], [], [], [], []
    for k in flap_idx:
        s_links.append(new_link[k]); s_kind.append(flap_kind); s_crest.append(max(fi[k], ti[k]))
        s_width.append(W[k]); s_coef.append(0.385 if flap_kind == st.FLAP_WEIR else 0.6)
        s_open.append(H[k] if flap_kind == st.FLAP_GATE else 0.0)
    for k in np.flatnonzero(culv):
        r_full = W[k] * H[k] / (2.0 * (W[k] + H[k]))
        s_links.append(new_link[k]); s_kind.append(st.CULVERT); s_crest.append(max(fi[k], ti[k]))
        s_width.append(W[k]); s_coef.append(max(1.0, km[k] + 2.0 * G * nman[k] ** 2 * L[k] / r_full ** (4.0 / 3.0)))
        s_open.append(H[k])
    structures = st.Structures(np.asarray(s_links, np.int64), np.asarray(s_kind, np.int64), np.asarray(s_crest, float),
                               np.asarray(s_width, float), np.asarray(s_coef, float), np.asarray(s_open, float),
                               np.zeros(len(s_links)))
    # owners: port > creek > plot entry > drain (exactly one per node)
    eng = np.array([str(r.get("system_type") or "Engineered").startswith("Engineered") for r in links])
    creek = np.zeros(nn, bool)
    natural = kl[~eng[kl]]
    creek[new_link_nodes(a2, natural)] = True
    creek[new_link_nodes(b2, natural)] = True
    owner = np.where(n_port, 0, np.where(creek, 1, np.where(n_plot, 2, 3)))
    out_links = {}
    for name, ids in (outlets or {}).items():
        idx = [int(new_link[np.flatnonzero(lid == k)[0]]) if (lid == k).any() else -1 for k in ids]
        if min(idx, default=0) < 0:
            raise ContractError(f"outlet {name!r}: unknown or removed link in {list(ids)}")
        out_links[name] = np.asarray(idx, np.int64)
    report = {
        "links": int(len(links)), "nodes": int(len(nid)),
        "links_kept": int(kl.size), "nodes_kept": int(nn),
        "links_removed_short": int(drop.sum()), "nodes_merged": int(len(nid) - nn),
        "sections_by_type": {t: int((kinds == t).sum()) for t in SECTION_TYPES},
        "sections_by_type_kept": {t: int((kinds[kl] == t).sum()) for t in SECTION_TYPES},
        "trapezoid_geometry": trapezoid,
        "trapezoids_as_rectangles": int(((kinds == "trapezoid") & (geom_kind == "rect")).sum()),
        "trapezoids_bed_missing_or_wider_than_top": int(tr_bad.sum()),
        "structures": {"flap": len(flap_idx), "culvert": int(culv.sum())},
        "fixed_nodes": int(n_port.sum()), "isolated_nodes": int(isolated.size),
        "owners": {c: int((owner == k).sum()) for k, c in enumerate(OWNER_CLASSES)},
        "shortest_link_m": float(L[kl].min()), "links_shorter_than_2m": int((L[kl] < 2.0).sum()),
        "courant_dt_1d_s_at_3m": float((0.7 * L[kl] / math.sqrt(G * 3.0)).min()),
    }
    return NodeLinkModel(network=net, structures=structures, node_ids=nid[keep_nodes], link_ids=lid[kl],
                         section_type=kinds[kl], node_xy=nxy, node_bank_level_m=nbank, fixed_nodes=np.flatnonzero(n_port),
                         node_owner=owner, node_rain_area_m2=n_rain, outlets=out_links, node_merge_map=merge_map,
                         removed_links=lid[drop].tolist(), report=report, node_volume_m3=vol)


def new_link_nodes(ends: np.ndarray, links_idx: np.ndarray) -> np.ndarray:
    return ends[links_idx]


def attach_bank_interfaces(model: NodeLinkModel, node_index: np.ndarray, cell_index: np.ndarray, crest_m: np.ndarray,
                           perimeter_m: np.ndarray, *, cell_groups: np.ndarray | None = None,
                           triangle_area_m2: np.ndarray | None = None, triangle_map: np.ndarray | None = None,
                           bed_m: np.ndarray | None = None, coefficient: float = 0.385) -> NodeLinkModel:
    """Bank-exchange pairs from contract interfaces (node, surface cell or cell group, crest, length).

    With ``cell_groups`` (triangle -> group), each interface on group g becomes one pair per triangle
    of g with length = perimeter x the triangle's area share (the total bank length is kept exactly).
    ``triangle_map`` (original triangle -> solver triangle, e.g. after sliver collapse) moves each
    share to the triangle that absorbed it. The crest is max(crest, bed of the cell) when ``bed_m``
    is given. Interfaces with zero perimeter are dropped. Node indices are contract node indices;
    merged nodes are followed. Pairs get the owner class of their node (``exchange_groups``)."""
    from floodastra.coupling.channel_surface import BankCoupling

    node_index = np.asarray(node_index, np.int64)
    if node_index.size and (node_index.min() < 0 or node_index.max() >= model.node_merge_map.size):
        raise ContractError("bank interfaces: node_index outside the contract nodes")
    keep = np.asarray(perimeter_m, float) > 0
    ni, ci = model.node_merge_map[node_index[keep]], np.asarray(cell_index, np.int64)[keep]
    cr, per = np.asarray(crest_m, float)[keep], np.asarray(perimeter_m, float)[keep]
    if cell_groups is not None:
        if triangle_area_m2 is None:
            raise ContractError("bank interfaces on cell groups need triangle_area_m2")
        g = np.asarray(cell_groups, np.int64)
        tmap = np.arange(g.size) if triangle_map is None else np.asarray(triangle_map, np.int64)
        n_tri = int(tmap.max()) + 1
        key = g * (n_tri + 1) + tmap
        uk, inv_k = np.unique(key, return_inverse=True)
        w = np.bincount(inv_k, weights=np.asarray(triangle_area_m2, float))
        gg, tt = uk // (n_tri + 1), uk % (n_tri + 1)
        w = w / np.bincount(gg, weights=w, minlength=g.max() + 1)[gg]
        starts = np.searchsorted(gg, np.arange(g.max() + 2))
        if ci.size and (ci.min() < 0 or ci.max() > g.max()):
            raise ContractError("bank interfaces: cell_index outside the cell groups")
        cnt = starts[ci + 1] - starts[ci]
        rep = np.repeat(np.arange(ci.size), cnt)
        idx = starts[ci[rep]] + np.concatenate([np.arange(c) for c in cnt]) if cnt.sum() else np.zeros(0, np.int64)
        ni, cells, cr, per = ni[rep], tt[idx], cr[rep], per[rep] * w[idx]
    else:
        cells = ci
    if bed_m is not None:
        cr = np.maximum(cr, np.asarray(bed_m, float)[cells])
    model.coupling = BankCoupling(ni, cells, cr, per, coefficient=coefficient)
    model.pair_group = model.node_owner[ni]
    model.report["bank_pairs"] = int(ni.size)
    model.report["bank_length_m"] = float(per.sum())
    return model
