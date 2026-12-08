"""Vehicular underpasses from OSM: way selection, chains, surrounding road level (25 Oct 2026).

SUPERSEDED for the case bed: the burn is now made on the 1 m DTM by case/terrain_burn.py ("v73 + burn v1"), which
uses select_ways(), _lines(), _end_level() and GRADIENT from here. burn() / fixed_bed() below are the first,
cell-level version (whole mesh cells lowered); they were never used for a flood run and are kept only for the record.

    python case/underpass.py [--depth 5.5]     # -> derived/underpass/underpass_burn_<key>.npz, chains.geojson, summary json

Source: inputs/osm/gurugram_underpasses_osm.json (OSM Overpass, 271 ways tagged tunnel / negative layer / covered;
see inputs/PROVENANCE.md). Way selection (fixed before any model run with the burn):
  keep a way if
    - highway is vehicular: trunk, primary, secondary, tertiary, their *_link, residential, unclassified; and
    - tunnel=yes, or the name contains "underpass" (case-insensitive; covers two named underpass ways tagged only
      covered=yes);
  drop
    - tunnel=building_passage and tunnel=no; covered=yes or layer<0 without tunnel=yes and without "underpass" in the
      name (roads under flyovers, metro viaducts or roofs: at grade, not depressed);
    - highway=construction (not built at the time of the storms; includes the Dwarka Expressway-Vasant Kunj tunnel);
    - footway, steps, pedestrian, cycleway, corridor, track, service (no service way is named as a road underpass).
Profile (rule): ways sharing end nodes are merged into chains (shapely line_merge). Along a chain of length L, the
carriageway depth below the surrounding road level is d(s) = D * min(1, min(s, L - s) / Lr), Lr = min(L / 2, D / G),
D = --depth (5.5 m), G = 0.04 (1 in 25 approach gradient): a flat deepest section with linear ramps inside the tagged
way length; chains shorter than 2 D / G = 275 m get a triangular profile reaching D at mid-length (steeper ramps).
Surrounding road level z_ref(s): linear between the two chain ends; each end = median v73 DTM of road-presence pixels
within 100 m of the end point and more than 30 m from the chain (at-grade crossing, parallel and approach roads; all
pixels there if fewer than 25 are road). The DTM itself often shows a hump over the tagged tunnel (the crossing road or
deck, up to +8 m) and partly depressed portals, so the chain's own pixels are not used as the reference.
Cells: every mesh triangle that the chain centreline intersects, plus triangles whose centroid lies within the
carriageway buffer (lanes x 3.5 m / 2, at least 3.5 m). Mesh cells are 10-20 m across on roads, wider than most
underpass carriageways, so whole cells are lowered (burned area > carriageway area; reported). Each cell gets
target = z_ref(s_c) - d(s_c), s_c = projection of its centroid on the chain; the case bed becomes min(bed, target).
Underpass sumps and pumps exist in reality; none are represented (no pump, no extra sink). A crossing road on a deck
above the underpass cannot be represented in 2D: cells shared with the crossing road become part of the underpass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OSM = REPO / "inputs/osm/gurugram_underpasses_osm.json"
OUT = REPO / "derived/underpass"
VEHICULAR = {"trunk", "primary", "secondary", "tertiary", "trunk_link", "primary_link", "secondary_link",
             "tertiary_link", "residential", "unclassified"}
GRADIENT = 0.04
LANE_M = 3.5
END_RADIUS_M = 100.0
EXCLUDE_M = 30.0
RULE_VERSION = 2


def select_ways(elements: list) -> tuple[list, dict]:
    keep, reasons = [], {}
    for e in elements:
        t = e.get("tags", {})
        hw, tun, name = t.get("highway", ""), t.get("tunnel"), (t.get("name") or "").lower()
        if hw == "construction":
            why = "construction (not built)"
        elif hw not in VEHICULAR:
            why = f"non-vehicular or service highway={hw}"
        elif tun in ("building_passage", "no"):
            why = f"tunnel={tun}"
        elif tun == "yes" or "underpass" in name:
            why = "kept"
        else:
            why = "covered / negative layer only (at grade under a structure)"
        reasons[why] = reasons.get(why, 0) + 1
        if why == "kept":
            keep.append(e)
    return keep, reasons


def _lines(ways):
    import shapely
    from pyproj import Transformer

    T = Transformer.from_crs(4326, 32643, always_xy=True)
    out = []
    for e in ways:
        x, y = T.transform([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]])
        out.append(shapely.LineString(list(zip(x, y))))
    return out


def _end_level(src, road_src, x, y, chain) -> float:
    """Surrounding road level at a chain end: median v73 DTM of road-presence pixels within END_RADIUS_M of the end
    and farther than EXCLUDE_M from the chain itself (all such pixels if fewer than 25 are road)."""
    import rasterio.features
    from rasterio.windows import from_bounds

    r = END_RADIUS_M
    w = from_bounds(x - r, y - r, x + r, y + r, src.transform)
    z = src.read(1, window=w, masked=True).astype(float)
    rd = road_src.read(1, window=w, boundless=True, fill_value=0)[: z.shape[0], : z.shape[1]] == 1
    t = src.window_transform(w)
    rows, cols = np.indices(z.shape)
    xs, ys = t * (cols + 0.5, rows + 0.5)
    off_chain = rasterio.features.geometry_mask([chain.buffer(EXCLUDE_M)], z.shape, t)   # True = outside the buffer
    near = (np.hypot(xs - x, ys - y) <= r) & ~np.ma.getmaskarray(z) & off_chain
    sel = near & rd
    v = z.data[sel] if sel.sum() >= 25 else z.data[near]
    return float(np.median(v)) if v.size else float("nan")


def key(depth: float) -> str:
    h = hashlib.sha256(OSM.read_bytes()).hexdigest()[:16]
    return hashlib.sha1(json.dumps([h, depth, GRADIENT, LANE_M, END_RADIUS_M, EXCLUDE_M, RULE_VERSION]).encode()).hexdigest()[:10]


def burn(depth: float = 5.5) -> dict:
    """Per original mesh triangle: burn target bed (NaN = not burned). Cached in derived/underpass/."""
    path = OUT / f"underpass_burn_{key(depth)}.npz"
    if path.exists():
        d = dict(np.load(path, allow_pickle=False))
        d["meta"] = json.loads(str(d["meta"]))
        return d
    import rasterio
    import shapely

    els = json.loads(OSM.read_text())["elements"]
    ways, reasons = select_ways(els)
    lines = _lines(ways)
    lanes = {}
    for e, ln in zip(ways, lines):
        try:
            nl = float(e.get("tags", {}).get("lanes", "2"))
        except ValueError:
            nl = 2.0
        lanes[ln.wkb] = nl
    merged = shapely.line_merge(shapely.MultiLineString(lines))
    chains = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    # lanes per chain: maximum over member ways (a member way is covered by the chain)
    chain_lanes = []
    for c in chains:
        nl = [lanes[ln.wkb] for ln in lines if c.buffer(0.5).covers(ln)]
        chain_lanes.append(max(nl) if nl else 2.0)

    m = np.load(REPO / "inputs/mesh/citywide_anuga_mesh_arrays.npz")
    xy, tri = m["nodes_world"], m["triangles"].astype(np.int64)
    cent = m["centroids_world"]
    tpolys = shapely.polygons(xy[tri])
    tree = shapely.STRtree(tpolys)
    ctree = shapely.STRtree(shapely.points(cent))
    n = tri.shape[0]
    target = np.full(n, np.inf)
    chain_id = np.full(n, -1, np.int32)
    T73 = REPO / "inputs/terrain_v73"
    feats, rows = [], []
    with rasterio.open(T73 / "dtm_1m.tif") as src, rasterio.open(T73 / "road_presence_1m.tif") as rsrc:
        b = src.bounds
        for i, (c, nl) in enumerate(zip(chains, chain_lanes)):
            L = c.length
            (x0, y0), (x1, y1) = c.coords[0], c.coords[-1]
            inside = all(b.left < x < b.right and b.bottom < y < b.top for x, y in ((x0, y0), (x1, y1)))
            z0 = _end_level(src, rsrc, x0, y0, c) if inside else float("nan")
            z1 = _end_level(src, rsrc, x1, y1, c) if inside else float("nan")
            hw = max(nl * LANE_M / 2.0, LANE_M)
            cells = np.union1d(tree.query(c, predicate="intersects"), ctree.query(c.buffer(hw), predicate="contains"))
            lr = min(L / 2.0, depth / GRADIENT)
            ok = np.isfinite(z0) and np.isfinite(z1) and cells.size > 0
            if ok:
                s = shapely.line_locate_point(c, shapely.points(cent[cells]))
                d = depth * np.minimum(1.0, np.minimum(s, L - s) / lr)
                zt = z0 + (z1 - z0) * s / L - d
                better = zt < target[cells]
                target[cells[better]] = zt[better]
                chain_id[cells[better]] = i
            rows.append({"chain": i, "length_m": L, "lanes": nl, "half_width_m": hw, "ramp_length_m": lr,
                         "z_end0_m": z0, "z_end1_m": z1, "cells": int(cells.size), "burned": bool(ok)})
            feats.append({"type": "Feature", "geometry": shapely.geometry.mapping(c),
                          "properties": rows[-1]})
    target[~np.isfinite(target)] = np.nan
    names = sorted({e["tags"].get("name", "") for e in ways if e["tags"].get("name")})
    meta = {"osm_sha256": hashlib.sha256(OSM.read_bytes()).hexdigest(), "depth_m": depth, "gradient": GRADIENT,
            "ways_in_file": len(els), "ways_kept": len(ways), "selection": reasons,
            "kept_by_highway": {h: sum(1 for e in ways if e["tags"]["highway"] == h) for h in sorted(VEHICULAR)},
            "kept_way_length_km": float(sum(ln.length for ln in lines) / 1e3), "chains": len(chains),
            "chains_burned": int(sum(r["burned"] for r in rows)), "named_underpasses": names,
            "cells_targeted": int(np.isfinite(target).sum()), "chain_table": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"underpass_chains_{key(depth)}.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:32643"}}, "features": feats}))
    np.savez_compressed(path, target_bed_m=target, chain_id=chain_id, meta=json.dumps(meta, default=float))
    return burn(depth)


def fixed_bed(bed: np.ndarray, cls: np.ndarray, depth: float, road_lower: float) -> tuple[np.ndarray, np.ndarray]:
    """Terrain fixes on a bed array (any cell subset given matching cls and, for the burn, original-index order):
    road-class cells (class 6) lowered by road_lower, then bed = min(bed, underpass target). Returns (bed, lowered
    by the burn mask). Used by gurugram_case.build() and the low-point test."""
    bed = bed.astype(np.float64).copy()
    if road_lower:
        bed[cls == 6] -= road_lower
    low = np.zeros(bed.shape, bool)
    if depth > 0:
        tb = burn(depth)["target_bed_m"]
        low = np.isfinite(tb) & (tb < bed)
        bed[low] = tb[low]
    return bed, low


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=float, default=5.5)
    a = ap.parse_args()
    d = burn(a.depth)
    meta = {k: v for k, v in d["meta"].items() if k != "chain_table"}
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
